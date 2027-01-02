use super::*;
use crate::VulkanBackend;
use crate::caps::I8cmLayout;
use crate::tuning::ladder::Schedule;

/// Every tile name the dense warp GEMM family can pick for `dtype`: the plain, narrow,
/// A_GLOBAL, split-K and A_DIRECT tiles of each row-tile height.
fn warp_tile_names(dtype: infr_core::DType) -> Vec<&'static str> {
    [
        native_gemm_warp_kernel_name(dtype),
        native_gemm_warp_n128_kernel_name(dtype),
        native_gemm_warp_ag_kernel_name(dtype),
        native_gemm_warp_n128_ag_kernel_name(dtype),
        native_gemm_warp_sk_ag_kernel_name(dtype),
        native_gemm_warp_sk_kernel_name(dtype),
        native_gemm_warp_n128_ag_bm32_kernel_name(dtype),
        native_gemm_warp_n128_ag_bm16_kernel_name(dtype),
        native_gemm_warp_n128_direct_kernel_name(dtype),
        native_gemm_warp_n128_direct_bm32_kernel_name(dtype),
        native_gemm_warp_n128_direct_bm16_kernel_name(dtype),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The generated list of fresh-accumulator builds is every `_fa` stem the build emits (so
/// `every_fresh_acc_twin_builds` cannot skip one), and each is the twin of a built plain
/// stem, the dense-GEMM ones by the name map `native_gemm_routed_name` reads.
#[test]
fn the_fresh_acc_stem_list_is_every_built_twin() {
    let built: Vec<&str> = crate::precision_table::BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| s.ends_with("_fa"))
        .collect();
    assert!(!built.is_empty());
    assert_eq!(FRESH_ACC_STEMS, built.as_slice());
    for stem in FRESH_ACC_STEMS {
        let plain = stem.strip_suffix("_fa").expect("an `_fa` stem");
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&plain),
            "{stem}"
        );
        if stem.starts_with("native_gemm") {
            // The f16 projection GEMMs have getters of their own and are not in the name map.
            let mapped = !matches!(plain, "native_gemm_f16" | "native_gemm_warp_f16");
            assert_eq!(native_gemm_fresh_acc_name(plain), mapped.then_some(*stem));
        }
    }
}

/// `gemm.coopmat_fresh_acc` routes each dense warp tile of an F16, BF16, K-quant, Q2_0 or PQ2_0
/// weight to its built `_fa` twin and every other format's tile to itself, and off routes every
/// tile to itself.
#[test]
fn fresh_acc_routes_the_warp_tiles_to_their_twins() {
    use infr_core::DType::*;
    let mut twinned = 0;
    for dtype in [
        F16, Bf16, Q2K, Q3K, Q4K, Q5K, Q6K, Q2_0, Pq2_0, Q1_0, Pq1_0, Tq1_0, Ptq1_0,
    ] {
        for name in warp_tile_names(dtype) {
            assert_eq!(native_gemm_routed_name(name, false), name);
            let twin = native_gemm_routed_name(name, true);
            assert_eq!(twin, format!("{name}_fa"), "{dtype:?}");
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&twin),
                "`{twin}` is not built"
            );
            twinned += 1;
        }
    }
    assert!(twinned > 0, "no tile was routed");
    for dtype in [Q4_0, Q5_0, Q5_1, Q8_0, Iq4Nl, Iq4Xs] {
        let names = warp_tile_names(dtype);
        assert!(!names.is_empty(), "{dtype:?} has no warp tile");
        for name in names {
            assert_eq!(native_gemm_routed_name(name, true), name, "{dtype:?}");
        }
    }
    // The 64x64 tile of a format has no twin either.
    for dtype in [Q2_0, Pq2_0] {
        let plain = crate::linear::native_gemm_kernel_name(dtype);
        assert_eq!(native_gemm_routed_name(plain, true), plain, "{dtype:?}");
    }
    assert_eq!(
        native_gemm_routed_name(crate::linear::native_gemm_kernel_name(Q4K), true),
        crate::linear::native_gemm_kernel_name(Q4K)
    );
}

/// With `gemm.q2_warp` off, `Q2_0` and `PQ2_0` take no warp tile; on for one format, that one
/// alone does. Every other format takes them either way.
#[test]
fn the_q2_warp_tiles_are_gated_per_format() {
    use infr_core::DType::{Pq2_0, Q2_0, Q4K};
    let off = crate::tuning::Tuning::default();
    let on_q2_0 = crate::tuning::Tuning {
        gemm_q2_warp: [true, false],
        ..Default::default()
    };
    let taken = |t: &crate::tuning::Tuning| [Q2_0, Pq2_0, Q4K].map(|d| native_gemm_warp_on(t, d));
    assert_eq!(taken(&off), [false, false, true]);
    assert_eq!(taken(&on_q2_0), [true, false, true]);
}

/// `attn_nc_fa.gqa_heads` narrows to a head count dividing the heads per kv head, so a GQA
/// tile never spans two kv heads, and every count it can return has a build at every head
/// dim, with the same row tile as the one-head build.
#[test]
fn attn_gqa_heads_divides_the_kv_group() {
    // (want, nh, nkv, taken)
    for (want, nh, nkv, g) in [
        (1, 32, 8, 1),
        (2, 32, 8, 2),
        (4, 32, 8, 4),
        (4, 16, 8, 2),
        (2, 16, 8, 2),
        (4, 16, 16, 1),
        (2, 40, 8, 1),
        (4, 48, 8, 2),
        (4, 16, 1, 4),
        (4, 4, 8, 1),
        (4, 4, 0, 1),
    ] {
        assert_eq!(
            attn_gqa_heads(want, nh, nkv),
            g,
            "want {want}, nh {nh}, nkv {nkv}"
        );
    }
    for hd in [64, 128, 256, 512] {
        for pv in [true, false] {
            let one = attn_nc_fa_spv(hd, pv, 1, 32).expect("one-head build").2;
            for g in [2, 4] {
                let (name, _, bm) = attn_nc_fa_spv(hd, pv, g, 32).expect("GQA build");
                assert!(name.ends_with(&format!("_g{g}")), "{name}");
                assert_eq!(bm, one, "{name}: row tile");
            }
        }
        assert!(attn_nc_fa_spv(hd, true, 3, 32).is_none());
    }
}

/// `attn_nc_fa.rows = 64` takes the `_r64` build only for a GQA tile of hd <= 256 on a device
/// whose shared memory holds it, and that build's tile is 64 rows; every other layer keeps
/// the 32-row (or hd=512 16-row) build, and no 64-row build exists for a shape `attn_nc_fa_rows`
/// would not take.
#[test]
fn attn_nc_fa_rows_takes_64_only_where_built_and_fitting() {
    let fits = NC_FA_ROWS64_SHARED_BYTES;
    for (want, gqa, hd, shared, rows) in [
        (32, 2, 128, fits, 32),
        (64, 2, 128, fits, 64),
        (64, 4, 256, fits, 64),
        (64, 2, 128, 65536, 64),
        (64, 2, 128, fits - 1, 32),
        (64, 2, 128, 32768, 32),
        (64, 1, 128, fits, 32),
        (64, 2, 257, fits, 32),
        (64, 4, 512, fits, 32),
    ] {
        assert_eq!(
            attn_nc_fa_rows(want, gqa, hd, shared),
            rows,
            "want {want}, gqa {gqa}, hd {hd}, shared {shared}"
        );
    }
    for hd in [64, 128, 192, 256] {
        for pv in [true, false] {
            for g in [2, 4] {
                let pvs = if pv { "" } else { "_pvfull" };
                let ceil = if hd <= 128 { 128 } else { 256 };
                let (name, _, bm) = attn_nc_fa_spv(hd, pv, g, 64).expect("64-row build");
                assert_eq!(name, format!("attn_nc_fa_hd{ceil}{pvs}_g{g}_r64"));
                assert_eq!(bm, 64, "{name}: row tile");
            }
            assert!(attn_nc_fa_spv(hd, pv, 1, 64).is_none());
        }
    }
    for pv in [true, false] {
        for g in [1, 2, 4] {
            assert!(attn_nc_fa_spv(512, pv, g, 64).is_none());
        }
    }
}

/// The shared memory each `attn_nc_fa` module declares, read back from its SPIR-V, is what
/// [`nc_fa_shared_bytes`] computes, so the formula behind [`NC_FA_ROWS64_SHARED_BYTES`] and
/// [`attn_nc_fa_bidir_spv`]'s tiled tile cannot drift from the shader. Every build but the
/// gated 64-row causal `_r64` builds stays within the 32 KB every Vulkan device guarantees.
#[test]
fn nc_fa_builds_fit_their_shared_memory_budget() {
    const GUARANTEED: usize = 32768; // `maxComputeSharedMemorySize` floor in the Vulkan spec
    let mut seen = 0;
    for hd in [128, 256, 512] {
        for pv in [true, false] {
            for g in [1, 2, 4] {
                for rows in [32, 64] {
                    let Some((name, words, bm)) = attn_nc_fa_spv(hd, pv, g, rows) else {
                        continue;
                    };
                    let bytes = spirv_workgroup_bytes(words);
                    // `Q_ONCE` is on for the hd=128 and hd=512 builds of this family; the hd=256
                    // ceiling and the `_r64` builds above 128 stage a KC-dim query chunk per block.
                    assert_eq!(
                        bytes,
                        nc_fa_shared_bytes(bm, hd.next_power_of_two().max(128), hd != 256),
                        "{name}: the module's shared memory is not the formula's"
                    );
                    // The `_r64` builds are gated by `NC_FA_ROWS64_SHARED_BYTES`, the formula's
                    // largest value for them, which the equality above ties to the module.
                    if !name.ends_with("_r64") {
                        assert!(bytes <= GUARANTEED, "{name} needs {bytes} bytes");
                    }
                    seen += 1;
                }
            }
        }
    }
    // The loop ran over the builds there are: 6 one-head and GQA shapes per ceiling, and the
    // `_r64` ones.
    assert_eq!(seen, 6 * 3 + 8, "the build matrix changed");
    for (hd, tiled) in [
        (64, false),
        (128, false),
        (256, true),
        (512, false),
        (512, true),
    ] {
        let (name, words, bm) = attn_nc_fa_bidir_spv(hd, tiled).expect("bidir build");
        let ceil = hd.next_power_of_two().max(128);
        let bytes = spirv_workgroup_bytes(words);
        // The base bidirectional builds keep `Q_ONCE`'s rule (hd <= 128 and hd = 512 stage the
        // whole query tile); the tiled `_r32` build stages a chunk per block. The hd=256 request
        // resolves to its base tile, whose `Q_ONCE` is off either way.
        let q_once = name != "attn_nc_fa_bidir_hd512_r32" && (ceil == 128 || ceil == 512);
        assert_eq!(
            bytes,
            nc_fa_shared_bytes(bm, ceil, q_once),
            "{name}: the module's shared memory is not the formula's"
        );
        if name == "attn_nc_fa_bidir_hd512_r32" {
            assert_eq!(bytes, NC_FA_BIDIR_R32_SHARED_BYTES as usize, "{name}");
        }
        assert!(bytes <= GUARANTEED, "{name} needs {bytes} bytes");
        seen += 1;
    }
    assert_eq!(seen, 6 * 3 + 8 + 5, "the build matrix changed");
}

/// The `attn_nc_fa` modules read f16 K/V/Q as raw `uvec2` words, so they need neither the
/// `Float16` capability (`shaderFloat16`) nor `StorageBuffer16BitAccess`, which the gate
/// `nc_fa_admits` never checks.
#[test]
fn nc_fa_builds_declare_no_f16_capability() {
    // SPIR-V `Capability` enumerants (spirv.h).
    const SHADER: u32 = 1;
    const FLOAT16: u32 = 9;
    const STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
    let mut seen = 0;
    for hd in [128, 256, 512] {
        for pv in [true, false] {
            for g in [1, 2, 4] {
                for rows in [32, 64] {
                    let Some((name, words, _)) = attn_nc_fa_spv(hd, pv, g, rows) else {
                        continue;
                    };
                    let caps = spirv_capabilities(words);
                    // The scan sees the module's capabilities at all.
                    assert!(caps.contains(&SHADER), "{name}: {caps:?}");
                    assert!(!caps.contains(&FLOAT16), "{name} declares Float16");
                    assert!(
                        !caps.contains(&STORAGE_BUFFER_16BIT_ACCESS),
                        "{name} declares StorageBuffer16BitAccess"
                    );
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(seen, 6 * 3 + 8, "the build matrix changed");
    for (hd, tiled) in [
        (64, false),
        (128, false),
        (256, true),
        (512, false),
        (512, true),
    ] {
        let (name, words, _) = attn_nc_fa_bidir_spv(hd, tiled).expect("bidir build");
        let caps = spirv_capabilities(words);
        assert!(caps.contains(&SHADER), "{name}: {caps:?}");
        assert!(!caps.contains(&FLOAT16), "{name} declares Float16");
        assert!(
            !caps.contains(&STORAGE_BUFFER_16BIT_ACCESS),
            "{name} declares StorageBuffer16BitAccess"
        );
        seen += 1;
    }
    assert_eq!(seen, 6 * 3 + 8 + 5, "the build matrix changed");
}

/// [`NC_FA_ROWS64_SHARED_BYTES`] is what decides whether a device can take the 64-row
/// `attn_nc_fa` builds; the shader declares the arrays. Its declarations (and no others) must
/// be the ones the Rust side counts, and each `_r64` build must pass `-DROWS64`.
#[test]
fn nc_fa_rows64_shared_matches_shader() {
    let src = include_str!("../../shaders/attn_nc_fa.comp");
    for want in [
        "const uint THREADS = 256u;",
        "const uint BN = 64u;",
        "const uint KC = 32u;",
        "const uint VC = 64u;",
        "const uint QP4 = KC / 4u + 1u;",
        "const uint QS_PITCH = uint(HD_K_MAX) / 4u;",
        "const uint QS_PITCH = QP4;",
        "#if (HD_K_MAX == 128 || HD_K_MAX == 512) && !defined(UNEQUAL_KV) && !defined(ROWS32)",
        "#define Q_ONCE",
        "const uint VP4 = VC / 4u;",
        "const uint SP = BN + 4u;",
        "const uint SP4 = SP / 4u;",
        "const uint SM_T = THREADS / BM_ONE;",
        "#define BM_ONE 32u",
        "#define BM 64u",
        "shared uvec2 Qs[BM * QS_PITCH];",
        "shared uvec2 KVs[BN * VP4];",
        "shared vec4 Ss[BM * SP4];",
        "shared float redm[BM * SM_T];",
        "shared float reds[BM * SM_T];",
        "shared float mrow[BM];",
        "shared float lrow[BM];",
        "shared float corr[BM];",
    ] {
        assert!(src.contains(want), "attn_nc_fa.comp lacks `{want}`");
    }
    let shared = src
        .lines()
        .filter(|l| l.trim_start().starts_with("shared "))
        .count();
    assert_eq!(shared, 8, "attn_nc_fa.comp declares other shared memory");
    let build = include_str!("../../build/shaders/attn.rs");
    for hd in [128, 256] {
        for pv in [true, false] {
            for g in [2, 4] {
                let (name, _, _) = attn_nc_fa_spv(hd, pv, g, 64).expect("64-row build");
                let at = build
                    .find(&format!("\"{name}\""))
                    .unwrap_or_else(|| panic!("{name} not in build/shaders/attn.rs"));
                let entry = &build[at..at + build[at..].find(')').expect("entry end")];
                for want in ["\"-DROWS64\"".to_string(), format!("\"-DGQA_G={g}u\"")] {
                    assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
                }
            }
        }
    }
    for (hd, flags) in [(512, ["\"-DHD_MAX=512\"", "\"-DBIDIR\"", "\"-DROWS32\""])] {
        let (name, _, _) = attn_nc_fa_bidir_spv(hd, true).expect("tiled bidir build");
        let at = build
            .find(&format!("\"{name}\""))
            .unwrap_or_else(|| panic!("{name} not in build/shaders/attn.rs"));
        let entry = &build[at..at + build[at..].find(')').expect("entry end")];
        for want in flags {
            assert!(entry.contains(want), "{name}: {entry} lacks {want}");
        }
    }
}

/// The wider Canvas tile is gated on the tuning switch, the Canvas mask, hd 257..=512, a whole
/// tiled tile's rows and the device's shared memory, and selects the `_r32` build; a head dim
/// without a tiled build and every other bidirectional mask keeps the base tile.
#[test]
fn attn_nc_fa_bidir_tiled_is_gated_on_the_canvas_tile_and_rows() {
    let r32 = NC_FA_BIDIR_R32_SHARED_BYTES;
    assert!(r32 <= 32768, "{r32}");
    for (want, canvas, hd, rows, shared, tiled) in [
        (true, true, 512, 256, 65536, true),
        (true, true, 512, 32, r32, true),
        // Not asked for, not Canvas, or a head dim with no tiled build.
        (false, true, 512, 256, 65536, false),
        (true, false, 512, 256, 65536, false),
        (true, true, 128, 256, 65536, false),
        (true, true, 256, 256, 65536, false),
        (true, true, 576, 256, 65536, false),
        // Fewer rows than a tiled tile, or shared memory below the tile.
        (true, true, 512, 31, 65536, false),
        (true, true, 512, 256, r32 - 1, false),
    ] {
        assert_eq!(
            attn_nc_fa_bidir_tiled(want, canvas, hd, rows, shared),
            tiled,
            "want {want} canvas {canvas} hd {hd} rows {rows} shared {shared}"
        );
    }
    for (hd, tiled, name, bm) in [
        (64, false, "attn_nc_fa_bidir_hd128", 32),
        (128, true, "attn_nc_fa_bidir_hd128", 32),
        (256, false, "attn_nc_fa_bidir_hd256", 32),
        (256, true, "attn_nc_fa_bidir_hd256", 32),
        (512, false, "attn_nc_fa_bidir_hd512", 16),
        (512, true, "attn_nc_fa_bidir_hd512_r32", 32),
    ] {
        let (got, _, bm_got) = attn_nc_fa_bidir_spv(hd, tiled).expect("bidir build");
        assert_eq!((got, bm_got), (name, bm), "hd {hd} tiled {tiled}");
    }
    assert!(attn_nc_fa_bidir_spv(513, false).is_none());
    assert!(attn_nc_fa_bidir_spv(513, true).is_none());
}

/// The shared-memory bytes the host counts for the rows-batched builds are the ones the shader
/// declares, at both subgroup widths: its declarations (and no others) are the ones counted
/// (the 32-lane `vsh` and the 16-lane one sit in an `#if SG == 16` pair), and each build passes
/// the `-DSC_MAX`, `-DGQA_G`, `-DKV_BDA` and `-DSG` it is named for. Every 32-lane build fits
/// the 32 KB shared memory most devices report; the 16-lane four-head one does not, and
/// `attn_mrows_gqa_heads` narrows it on a device that has less (see its test).
#[test]
fn attn_mrows_shared_matches_shader() {
    let src = include_str!("../../shaders/attn_partial_mrows.comp");
    for want in [
        "const uint RB = 4u;",
        "const uint NS = GQA_G * RB;",
        "const uint SC = SC_MAX;",
        "const uint HD4_MAX = uint(HD_MAX) / 4u;",
        "const uint NSG = 64u / uint(SG);",
        "const uint WG_X = P_SG * P_WARPS;",
        "const uint VSH_WARPS = (P_WARPS > 1u) ? (P_WARPS - 1u) : 1u;",
        "shared float sc[NS * SC];",
        "shared float red[NS * WG_X];",
        "shared vec4 vsh[VSH_WARPS * NS * 32u];",
        "shared vec4 vsh[VSH_WARPS * NS * HD4_MAX];",
    ] {
        assert!(src.contains(want), "attn_partial_mrows.comp lacks `{want}`");
    }
    let shared = src
        .lines()
        .filter(|l| l.trim_start().starts_with("shared "))
        .count();
    assert_eq!(
        shared, 4,
        "attn_partial_mrows.comp declares other shared memory"
    );
    let build = include_str!("../../build/shaders/attn.rs");
    // (hd, subgroup, gqa_heads, bytes): 4 rows of (256 scores + 64 lanes) floats and the V
    // partials of every subgroup but the first, one vec4 per dimension vec4 (32 or 64).
    for (hd, sg, g, want) in [
        (128, 32, 1, 7168),
        (128, 32, 2, 14336),
        (128, 32, 4, 28672),
        (128, 16, 1, 11264),
        (128, 16, 2, 22528),
        (128, 16, 4, 45056),
        (256, 32, 1, 9216),
        (256, 32, 2, 18432),
        (256, 32, 4, 36864),
        (256, 16, 1, 17408),
        (256, 16, 2, 34816),
        (256, 16, 4, 69632),
    ] {
        assert_eq!(
            attn_mrows_shared_bytes(g, sg, hd),
            want,
            "hd {hd} gqa_heads {g} subgroup {sg}"
        );
        if sg == 32 && hd == 128 {
            assert!(want <= 32 * 1024, "gqa_heads {g} outgrew 32 KB");
        }
        for bda in [false, true] {
            let (name, _) = attn_mrows_kernel(g, bda, sg, hd).expect("a build");
            assert_eq!(name.ends_with("_sg16"), sg == 16, "{name}");
            assert_eq!(name.contains("_hd256"), hd == 256, "{name}");
            let at = build
                .find(&format!("\"{name}\""))
                .unwrap_or_else(|| panic!("{name} not in build/shaders/attn.rs"));
            let entry = &build[at..at + build[at..].find(')').expect("entry end")];
            let mut flags = vec!["\"-DSC_MAX=ATTN_MROWS_CHUNK\"".to_string()];
            if hd == 256 {
                flags.push("\"-DHD_MAX=256\"".to_string());
            }
            if g > 1 {
                flags.push(format!("\"-DGQA_G={g}\""));
            }
            if bda {
                flags.push("\"-DKV_BDA\"".to_string());
            }
            if sg == 16 {
                flags.push("\"-DSG=16\"".to_string());
            }
            for flag in flags {
                assert!(entry.contains(&flag), "{name}: {entry} lacks {flag}");
            }
            assert_eq!(entry.contains("HD_MAX=256"), hd == 256, "{name}: {entry}");
            assert_eq!(entry.contains("GQA_G"), g > 1, "{name}: {entry}");
            assert_eq!(entry.contains("KV_BDA"), bda, "{name}: {entry}");
            assert_eq!(entry.contains("-DSG=16"), sg == 16, "{name}: {entry}");
        }
    }
    assert!(attn_mrows_kernel(3, false, 32, 128).is_none());
    assert!(attn_mrows_kernel(1, false, 8, 128).is_none());
    assert!(attn_mrows_kernel(1, false, 32, 512).is_none());
}

/// `attn_mrows.gqa_heads` narrows like `attn_nc_fa.gqa_heads`, then to a build whose shared
/// memory the device has at the subgroup width and head dim in use, and every count it returns
/// has a build in both form factors at both widths.
#[test]
fn attn_mrows_gqa_heads_narrows_to_a_built_shape() {
    // (want, nh, nkv, max_shared, subgroup, hd, taken)
    for (want, nh, nkv, max_shared, sg, hd, g) in [
        (1, 32, 8, 65536, 32, 128, 1),
        (2, 32, 8, 65536, 32, 128, 2),
        (4, 32, 8, 65536, 32, 128, 4),
        (4, 32, 8, 32768, 32, 128, 4),
        (4, 32, 8, 28671, 32, 128, 2),
        (4, 32, 8, 16384, 32, 128, 2),
        (4, 32, 8, 14335, 32, 128, 1),
        (4, 16, 8, 65536, 32, 128, 2),
        (2, 16, 8, 65536, 32, 128, 2),
        (4, 8, 8, 65536, 32, 128, 1),
        (4, 24, 8, 65536, 32, 128, 1),
        (0, 32, 8, 65536, 32, 128, 1),
        (4, 32, 8, 65536, 16, 128, 4),
        (4, 32, 8, 45055, 16, 128, 2),
        (4, 32, 8, 32768, 16, 128, 2),
        (4, 32, 8, 22527, 16, 128, 1),
        (2, 32, 8, 22528, 16, 128, 2),
        // hd=256: 32-lane g4 is 36,864 B (fits 64 KB, narrows to g2=18,432 B on 32 KB);
        // 16-lane g4 is 69,632 B (narrows to g2=34,816 B on 64 KB and g1=17,408 B on 32 KB).
        (4, 32, 8, 65536, 32, 256, 4),
        (4, 32, 8, 32768, 32, 256, 2),
        (4, 32, 8, 18431, 32, 256, 1),
        (4, 32, 8, 65536, 16, 256, 2),
        (4, 32, 8, 32768, 16, 256, 1),
    ] {
        let taken = attn_mrows_gqa_heads(want, nh, nkv, max_shared, sg, hd);
        assert_eq!(
            taken, g,
            "want {want}, nh {nh}, nkv {nkv}, shared {max_shared}, subgroup {sg}, hd {hd}"
        );
        for bda in [false, true] {
            let (name, _) = attn_mrows_kernel(taken, bda, sg, hd).expect("a build for every count");
            assert_eq!(name.contains(&format!("_g{taken}")), taken > 1, "{name}");
            assert_eq!(name.contains("_hd256"), hd == 256, "{name}");
            assert_eq!(name.ends_with("_sg16"), sg == 16, "{name}");
            let stem = name.strip_suffix("_sg16").unwrap_or(name);
            assert_eq!(stem.ends_with("_bda"), bda, "{name}");
        }
    }
}

/// `attn_split.decode_gqa_heads` narrows like `attn_nc_fa.gqa_heads`, only where the
/// `-DGQA_G` decode builds exist (hd 64 up to 8 and hd 128 up to 4, without a window), and every
/// count it returns there has a build in both form factors.
#[test]
fn attn_decode_gqa_heads_takes_only_built_shapes() {
    // (want, nh, nkv, hd, window, taken)
    for (want, nh, nkv, hd, window, g) in [
        (4, 32, 8, 128, 0, 4),
        (8, 64, 8, 128, 0, 4),
        (2, 32, 8, 128, 0, 2),
        (1, 32, 8, 128, 0, 1),
        (4, 16, 8, 128, 0, 2),
        (4, 8, 8, 128, 0, 1),
        (4, 32, 8, 128, 512, 1),
        (4, 32, 8, 256, 0, 1),
        (8, 64, 8, 64, 0, 8),
        (4, 64, 8, 64, 0, 4),
        (2, 64, 8, 64, 0, 2),
        (1, 64, 8, 64, 0, 1),
        (8, 32, 8, 64, 0, 4),
        (4, 32, 8, 64, 512, 1),
        (4, 32, 8, 96, 0, 1),
    ] {
        let taken =
            attn_decode_gqa_heads(&Schedule::Fixed(want), nh, nkv, hd, window, 10, 0, false);
        assert_eq!(
            taken, g,
            "want {want}, nh {nh}, nkv {nkv}, hd {hd}, window {window}"
        );
        for dynac in [false, true] {
            if [64, 128, 256, 512].contains(&hd) {
                let (name, _) = attn_decode_kernel(hd, window > 0, dynac, taken, false, false)
                    .expect("a build for every narrowed count");
                assert_eq!(name.contains(&format!("_g{taken}")), taken > 1, "{name}");
            }
        }
    }
    for short in [false, true] {
        for rowsplit in [false, true] {
            assert!(attn_decode_kernel(64, true, false, 2, short, rowsplit).is_none());
            assert!(attn_decode_kernel(128, true, false, 2, short, rowsplit).is_none());
            assert!(attn_decode_kernel(128, false, false, 8, short, rowsplit).is_none());
            assert!(attn_decode_kernel(256, false, true, 4, short, rowsplit).is_none());
        }
    }
    // Built-in auto ladder for hd == 64 starts at G=2 while KV fits LLC and steps to G=4 past 4x.
    let llc = 96 * 1024 * 1024;
    assert_eq!(
        attn_decode_gqa_heads(&Schedule::Auto, 64, 8, 64, 0, 32 * 1024 * 1024, llc, false),
        2
    );
    assert_eq!(
        attn_decode_gqa_heads(&Schedule::Auto, 64, 8, 64, 0, 4 * llc, llc, false),
        4
    );
}

/// `attn_decode.short_pipeline` takes the `_short` twin of exactly the builds that have one, and
/// leaves every other shape on the build it had.
#[test]
fn the_short_pipeline_changes_only_the_builds_that_have_a_twin() {
    let mut twins = 0;
    for hd in [128usize, 256, 512] {
        for swa in [false, true] {
            for dynac in [false, true] {
                for gqa in [1, 2, 4] {
                    let full = attn_decode_kernel(hd, swa, dynac, gqa, false, false);
                    let short = attn_decode_kernel(hd, swa, dynac, gqa, true, false);
                    let shape = format!("hd {hd}, swa {swa}, dynac {dynac}, gqa {gqa}");
                    let Some((full, full_spv)) = full else {
                        assert!(short.is_none(), "{shape}: a twin of no build");
                        continue;
                    };
                    let (short, short_spv) = short.expect("a build for every served shape");
                    if hd == 256 || gqa == 2 {
                        assert_eq!(short, format!("{full}_short"), "{shape}");
                        assert_ne!(short_spv, full_spv, "{shape}: the define changed nothing");
                        twins += 1;
                    } else {
                        assert_eq!(short, full, "{shape}");
                    }
                }
            }
        }
    }
    assert_eq!(twins, 6);
}

/// `attn_decode.g4_rowsplit` takes `attn_decode_g4_rowsplit{,_dynac}` for `(128, false, _, 4)`
/// alone (whatever `short_pipeline` is set to), and leaves every other shape — including head dim
/// 64, head dim 256, head dim 512, sliding-window layers, and 1/2/8-head groups — on its existing
/// build.
#[test]
fn g4_rowsplit_changes_only_the_four_head_hd128_builds() {
    let mut changed = 0;
    for hd in [64usize, 128, 256, 512] {
        for swa in [false, true] {
            for dynac in [false, true] {
                for gqa in [1, 2, 4, 8] {
                    for short in [false, true] {
                        let off = attn_decode_kernel(hd, swa, dynac, gqa, short, false);
                        let on = attn_decode_kernel(hd, swa, dynac, gqa, short, true);
                        let shape =
                            format!("hd {hd}, swa {swa}, dynac {dynac}, gqa {gqa}, short {short}");
                        let Some((off_name, off_spv)) = off else {
                            assert!(on.is_none(), "{shape}: rowsplit matched an unbuilt shape");
                            continue;
                        };
                        let (on_name, on_spv) = on.expect("a build for every served shape");
                        if hd == 128 && !swa && gqa == 4 {
                            let want = if dynac {
                                "attn_decode_g4_rowsplit_dynac"
                            } else {
                                "attn_decode_g4_rowsplit"
                            };
                            assert_eq!(on_name, want, "{shape}");
                            assert_ne!(on_spv, off_spv, "{shape}: the define changed nothing");
                            changed += 1;
                        } else {
                            assert_eq!((on_name, on_spv), (off_name, off_spv), "{shape}");
                        }
                    }
                }
            }
        }
    }
    assert_eq!(changed, 4);
}

/// Both `-DG4_ROWSPLIT` builds specialize to 4 pinned 32-lane subgroups (`P_WG_X = 128`)
/// regardless of the caller's default subgroup width, while every other `attn_decode` build keeps
/// the caller's `(default_sg, default_warps)`.
#[test]
fn g4_rowsplit_dispatches_with_four_32_lane_subgroups() {
    for dynac in [false, true] {
        let (name, spv) =
            attn_decode_kernel(128, false, dynac, 4, false, true).expect("rowsplit build");
        for (default_sg, default_warps) in [(16u32, 4u32), (32, 2), (64, 1)] {
            let params = attn_decode_kernel_params(name, default_sg, default_warps);
            assert_eq!(
                params,
                crate::spec::KernelParams::multi(32, 4),
                "{name} at default ({default_sg}, {default_warps})"
            );
            let constants = crate::spec::Shape::Params(params).constants(spv);
            crate::spec::check_constants_supplied(spv, &constants).unwrap();
            assert_eq!(
                crate::spirv::local_size_with(spv, &constants),
                Some([128, 1, 1]),
                "{name} specialized local_size"
            );
        }
        let (std_name, _) =
            attn_decode_kernel(128, false, dynac, 4, false, false).expect("standard g4 build");
        assert_eq!(
            attn_decode_kernel_params(std_name, 32, 2),
            crate::spec::KernelParams::multi(32, 2),
            "{std_name}"
        );
        assert_eq!(
            attn_decode_kernel_params(std_name, 16, 4),
            crate::spec::KernelParams::multi(16, 4),
            "{std_name} at sg 16"
        );
    }
}

/// `attn_decode.g4_rowsplit` raises grouped (`>= 2`) steps at head dim 128 without a sliding
/// window to 4 query heads per workgroup where `nh / nkv` is a multiple of 4, while leaving
/// explicit 1-head steps, 2:1 layers, windowed layers, unknown-cache ladders, and head dim 64
/// untouched.
#[test]
fn g4_rowsplit_raises_grouped_hd128_to_four_and_leaves_hd64_alone() {
    let llc = 1_000_000u64;
    // (want, nh, nkv, hd, window, rowsplit_off, rowsplit_on)
    for (want, nh, nkv, hd, window, off, on) in [
        (2, 32, 8, 128, 0, 2, 4),
        (2, 16, 8, 128, 0, 2, 2),
        (2, 64, 8, 128, 0, 2, 4),
        (1, 32, 8, 128, 0, 1, 1),
        (2, 32, 8, 128, 512, 1, 1),
        (2, 32, 8, 64, 0, 2, 2),
        (2, 64, 8, 64, 0, 2, 2),
        (8, 64, 8, 64, 0, 8, 8),
    ] {
        let sched = Schedule::Fixed(want);
        assert_eq!(
            attn_decode_gqa_heads(&sched, nh, nkv, hd, window, 0, 0, false),
            off,
            "off: want {want}, nh {nh}, nkv {nkv}, hd {hd}, window {window}"
        );
        assert_eq!(
            attn_decode_gqa_heads(&sched, nh, nkv, hd, window, 0, 0, true),
            on,
            "on: want {want}, nh {nh}, nkv {nkv}, hd {hd}, window {window}"
        );
    }
    // Ladder at hd 128: the 1-head band stays 1, the 2-head band rises to 4 on 4:1 layers,
    // and an unknown cache never groups.
    let ladder = Schedule::parse("1@0;2@1;4@4").unwrap();
    for (bytes, llc_in, want) in [
        (0, llc, 1),
        (llc - 1, llc, 1),
        (llc, llc, 4),
        (4 * llc - 1, llc, 4),
        (4 * llc, llc, 4),
        (100 * llc, 0, 1),
    ] {
        assert_eq!(
            attn_decode_gqa_heads(&ladder, 32, 8, 128, 0, bytes, llc_in, true),
            want,
            "hd 128 ladder: bytes {bytes}, llc {llc_in}"
        );
    }
    // Built-in auto ladder at hd 64 is unaffected by g4_rowsplit.
    assert_eq!(
        attn_decode_gqa_heads(&Schedule::Auto, 64, 8, 64, 0, llc, llc, true),
        2
    );
    assert_eq!(
        attn_decode_gqa_heads(&Schedule::Auto, 64, 8, 64, 0, 4 * llc, llc, true),
        4
    );
}

/// The built-in ladder groups a layer by how far its K and V together have outgrown the
/// device's last-level cache, and never past one step of the heads per kv head.
#[test]
fn the_auto_ladder_groups_by_how_far_the_kv_outgrows_the_cache() {
    let llc = 1_000_000u64;
    assert_eq!(
        DECODE_GQA_G4_AT_LLC, 4,
        "the documented G=4 threshold (4x the cache)"
    );
    let gqa = |schedule: &Schedule, nh, nkv, hd, window, bytes| {
        attn_decode_gqa_heads(schedule, nh, nkv, hd, window, bytes, llc, false)
    };
    // Four query heads a kv head (Qwen3-8B's 32 over 8): one head while the K/V fits, then
    // two from one cache's worth and four from four.
    for (bytes, want) in [
        (0, 1),
        (llc - 1, 1),
        (llc, 2),
        (4 * llc - 1, 2),
        (4 * llc, 4),
        (100 * llc, 4),
    ] {
        assert_eq!(
            gqa(&Schedule::Auto, 32, 8, 128, 0, bytes),
            want,
            "K/V {bytes} against {llc}: heads"
        );
    }
    // Two query heads a kv head (Qwen3-1.7B's 16 over 8): the G=4 step is clamped to 2.
    assert_eq!(gqa(&Schedule::Auto, 16, 8, 128, 0, llc - 1), 1);
    assert_eq!(gqa(&Schedule::Auto, 16, 8, 128, 0, llc), 2);
    assert_eq!(gqa(&Schedule::Auto, 16, 8, 128, 0, 100 * llc), 2);
    // One head a kv head, and a ratio no step divides: one.
    assert_eq!(gqa(&Schedule::Auto, 8, 8, 128, 0, 100 * llc), 1);
    assert_eq!(gqa(&Schedule::Auto, 9, 3, 128, 0, 100 * llc), 1);
    // The gate: only hd 128 without a window has the grouped builds.
    assert_eq!(gqa(&Schedule::Auto, 32, 8, 256, 0, 100 * llc), 1);
    assert_eq!(gqa(&Schedule::Auto, 32, 8, 128, 512, 100 * llc), 1);
}

/// A fixed value forces at every depth, with no cache figure at all; a ladder needs the figure,
/// so an unknown cache keeps one head. A row's own ladder replaces the built-in one.
#[test]
fn a_schedule_overrides_the_auto_ladder() {
    let llc = 1_000_000u64;
    for want in [1usize, 2, 4] {
        let fixed = Schedule::Fixed(want as u64);
        assert_eq!(
            attn_decode_gqa_heads(&fixed, 32, 8, 128, 0, 0, 0, false),
            want,
            "a fixed {want} at an unknown cache"
        );
        assert_eq!(
            attn_decode_gqa_heads(&fixed, 32, 8, 128, 0, 0, 1, false),
            want,
            "a fixed {want} at a shallow depth"
        );
        assert_eq!(
            attn_decode_gqa_heads(&fixed, 32, 8, 128, 0, 100 * llc, llc, false),
            want,
            "a fixed {want} at depth"
        );
    }
    assert_eq!(
        attn_decode_gqa_heads(&Schedule::Auto, 32, 8, 128, 0, 1 << 30, 0, false),
        1,
        "auto grouped against an unknown cache"
    );
    assert_eq!(
        attn_decode_gqa_heads(
            &Schedule::parse("1@0;4@2").unwrap(),
            32,
            8,
            128,
            0,
            100 * llc,
            0,
            false,
        ),
        1,
        "a user ladder at an unknown cache"
    );
    let row = Schedule::parse("1@0;2@2").unwrap();
    assert_eq!(
        attn_decode_gqa_heads(&row, 32, 8, 128, 0, 1, 1_000_000, false),
        1,
        "the row's ladder, not the built-in one"
    );
    assert_eq!(
        attn_decode_gqa_heads(&row, 32, 8, 128, 0, 2_000_000, 1_000_000, false),
        2,
    );
}

/// Every name the `gemv.variant` tuning parameter accepts has a build, and no build is
/// missing from the list (a name probed over every dtype the family covers).
#[test]
fn gemv_variants_all_have_a_build() {
    use infr_core::DType::{Q4K, Q6K};
    for v in GEMV_RM_V2_VARIANTS {
        assert!(
            [Q4K, Q6K]
                .iter()
                .any(|&dt| native_rm_v2_streamed_build_spv(v, dt, false).is_some()),
            "gemv variant `{v}` has no build"
        );
    }
    for bogus in ["", " ", "none", "o4", "REG"] {
        assert!(native_rm_v2_streamed_build_spv(bogus, Q4K, false).is_none());
    }
}

/// [`I8cmTile`]'s extents are what the recorder sizes the grid and the adapter gates shapes
/// by; the shader only knows the `-DTILE_*` defines `build/shaders/gemm.rs` hands each build. A
/// drift would dispatch the wrong grid (rows never written) or admit shapes the tile cannot
/// stage.
#[test]
fn i8cm_kq_tiles_match_build() {
    let build = include_str!("../../build/shaders/gemm.rs");
    for (dtype, fmt) in [
        (infr_core::DType::Q4K, "Q4K"),
        (infr_core::DType::Q5K, "Q5K"),
        (infr_core::DType::Q6K, "Q6K"),
        (infr_core::DType::Q3K, "Q3K"),
        (infr_core::DType::Q2K, "Q2K"),
        (infr_core::DType::Q2_0, "Q2_0"),
        (infr_core::DType::Pq2_0, "Q2_0"),
        (infr_core::DType::Q8_0, "Q8_0"),
        (infr_core::DType::Q4_0, "Q4_0"),
        (infr_core::DType::Q4_1, "Q4_1"),
        (infr_core::DType::Q5_0, "Q5_0"),
        (infr_core::DType::Q5_1, "Q5_1"),
        (infr_core::DType::Iq4Nl, "IQ4_NL"),
        (infr_core::DType::Iq4Xs, "IQ4_XS"),
    ] {
        for tile in [I8cmTile::L, I8cmTile::M] {
            let (name, _) = native_gemm_i8cm_kq_spv(dtype, tile, I8cmLayout::Rdna3Interleaved)
                .expect("i8cm build");
            // The gfx12 build is the same entry with `-DI8CM_GFX12` added (build/main.rs's twin
            // expansion), so it shares these defines.
            let (gfx12, _) = native_gemm_i8cm_kq_spv(dtype, tile, I8cmLayout::Gfx12Blocked)
                .expect("i8cm gfx12 build");
            assert_eq!(gfx12, format!("{name}_gfx12"));
            let at = build
                .find(&format!("\"{name}\""))
                .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
            let entry = &build[at..at + build[at..].find(')').expect("entry end")];
            for want in [
                format!("\"-DFMT_{fmt}\""),
                format!("\"-DTILE_BT={}u\"", tile.tokens()),
                format!("\"-DTILE_BW={}u\"", tile.rows()),
                format!("\"-DTILE_BKS={}u\"", tile.k_blocks()),
            ] {
                assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
            }
        }
    }
}

/// Each int8 coopmat GEMM has a distinct build per accumulator layout, under its own kernel
/// name: a gfx12 lookup that fell back to the RDNA3 SPIR-V (a define that never reached the
/// shader, a twin wired to the wrong file) would read the wrong rows on RDNA4.
#[test]
fn i8cm_layout_builds_are_distinct() {
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K,
        Q6K, Q8_0, Tq1_0,
    };
    let (r, g) = (I8cmLayout::Rdna3Interleaved, I8cmLayout::Gfx12Blocked);
    let mut pairs = vec![
        (native_gemm_i8cm_q8_0_spv(r), native_gemm_i8cm_q8_0_spv(g)),
        (
            native_gemm_i8cm_q8_0_streamed_spv(r),
            native_gemm_i8cm_q8_0_streamed_spv(g),
        ),
        (
            native_gemm_i8cm_q8_0_rowscale_spv(r),
            native_gemm_i8cm_q8_0_rowscale_spv(g),
        ),
    ];
    for dt in [
        Q4K, Q5K, Q6K, Q3K, Q2K, Q2_0, Pq2_0, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Iq4Nl, Iq4Xs, Q1_0,
        Pq1_0, Tq1_0, Ptq1_0,
    ] {
        for tile in [I8cmTile::L, I8cmTile::M] {
            pairs.push((
                native_gemm_i8cm_kq_spv(dt, tile, r).expect("build"),
                native_gemm_i8cm_kq_spv(dt, tile, g).expect("build"),
            ));
        }
    }
    for ((rn, rs), (gn, gs)) in pairs {
        assert_ne!(rn, gn, "one kernel cache name for both layouts");
        assert!(gn.contains("_gfx12"), "{gn}");
        assert_ne!(rs, gs, "{rn} and {gn} are the same SPIR-V");
    }
}

/// [`dp4a_kq_lo_shared_bytes`] is what decides whether a device can take a two-code dp4a
/// K-quant GEMM; kq_stage.glsl declares the arrays. Its row pitch, its shared declarations
/// (and the GEMM's own: none), and the `-DACT_LO` builds' tile must be the ones the Rust side
/// counts.
#[test]
fn dp4a_kq_lo_shared_matches_shader() {
    let stage = include_str!("../../shaders/kq_stage.glsl");
    let decls = [
        "const uint QP = BK_STEP * 8u + 4u;",
        "shared uint As[BT * QP];",
        "shared uint Bs[BW * QP];",
        "shared float Ad[BK_STEP * BT];",
        "shared float Bd[BK_STEP * KSCALES * BW];",
        "shared float Asum[BK_STEP * KSCALES * BT];",
        "shared float Bmin[BK_STEP * KSCALES * BW];",
        "shared uint As2[BT * QP];",
        "shared float Asum2[BK_STEP * BT];",
    ];
    for want in decls {
        assert!(stage.contains(want), "kq_stage.glsl lacks `{want}`");
    }
    let shared = |src: &str| {
        src.lines()
            .filter(|l| l.trim_start().starts_with("shared "))
            .count()
    };
    assert_eq!(
        shared(stage),
        decls.len() - 1,
        "kq_stage.glsl declares other shared memory"
    );
    assert_eq!(
        shared(include_str!("../../shaders/native_gemm_dp4a_kq.comp")),
        0,
        "native_gemm_dp4a_kq.comp declares shared memory of its own"
    );
    // The Rust count, word by word, at the tile every build uses: Q6_K has two weight scales
    // per block and no sums or mins.
    let t = DP4A_KQ_TILE;
    let qp = t.k_blocks * 8 + 4;
    let common = 2 * t.tokens * qp + t.rows * qp + t.k_blocks * t.tokens;
    assert_eq!(
        dp4a_kq_lo_shared_bytes(infr_core::DType::Q6K),
        4 * (common + 2 * t.k_blocks * t.rows)
    );
    for dt in [infr_core::DType::Q4K, infr_core::DType::Q5K] {
        assert_eq!(
            dp4a_kq_lo_shared_bytes(dt),
            4 * (common + t.k_blocks * t.rows + 2 * t.k_blocks * t.tokens + t.k_blocks * t.rows)
        );
    }
}

/// [`mmq_wide_shared_bytes`] is what decides whether a device can take `native_gemm_mmq_wide`;
/// verify its array list, sizes, and that every build stays strictly under 32 KB (the common
/// desktop/mobile floor; `mmq_wide_ok` gates smaller devices against
/// `maxComputeSharedMemorySize` at runtime).
#[test]
fn mmq_wide_shared_matches_shader() {
    let src = include_str!("../../shaders/native_gemm_mmq_wide.comp");
    let decls = [
        "shared uvec4 As4[BM * (BK_BLKS * 2u)];",
        "shared uvec4 As2_4[BM * (BK_BLKS * 2u)];",
        "shared uint Bs[(BK_BLKS * WPB) * BN];",
        "shared float Ad[BK_BLKS * BM];",
        "shared float Asum[BK_BLKS * BM];",
        "shared float Alo[BK_BLKS * BM];",
        "shared float Bdl[BK_BLKS * BN];",
        "shared float Bmm[BK_BLKS * BN];",
        "shared float Bdl[BK_BLKS * 2u * BN];",
        "shared uint pair_lut[256];",
    ];
    for want in decls {
        assert!(
            src.contains(want),
            "native_gemm_mmq_wide.comp lacks `{want}`"
        );
    }
    // `Bdl[BK_BLKS * BN]` appears in both FMT_Q4K and the Q5_0/Q8_0/Q2_0 `#else` arm.
    let shared_lines = src
        .lines()
        .filter(|l| l.trim_start().starts_with("shared "))
        .count();
    assert_eq!(
        shared_lines,
        decls.len() + 1,
        "native_gemm_mmq_wide.comp declares unexpected shared memory"
    );
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Mxfp4, Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Q4_0, Q4K, Q5_0, Q5_1, Q5K, Q6K,
        Q8_0, Tq1_0,
    };
    for dt in [
        Q4K, Q5K, Q6K, Q5_0, Q5_1, Q8_0, Q4_0, Iq4Nl, Iq4Xs, Mxfp4, Q2_0, Pq2_0, Q1_0, Pq1_0,
        Tq1_0, Ptq1_0,
    ] {
        assert_eq!(mmq_wide_shared_bytes(dt, MmqWideTile::Off, None), 0);
        for tile in [MmqWideTile::Tile128x64, MmqWideTile::Tile128x128] {
            for lo in [None, Some(LoForm::Split)] {
                assert!(native_gemm_mmq_wide_spv(dt, tile, lo).is_some());
                let bytes = mmq_wide_shared_bytes(dt, tile, lo);
                assert!(
                    bytes > 0 && bytes < 32 * 1024,
                    "{dt:?} {tile:?} lo={lo:?}: {bytes} B exceeds 32 KB"
                );
            }
        }
    }
    for dt in [Q4K, Q5K, Q5_1] {
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, None),
            15_360
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, Some(LoForm::Split)),
            24_576
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, None),
            20_480
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, Some(LoForm::Split)),
            29_696
        );
    }
    assert_eq!(
        mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x64, None),
        14_336
    );
    assert_eq!(
        mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x64, Some(LoForm::Split)),
        22_528
    );
    assert_eq!(
        mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x128, None),
        19_456
    );
    assert_eq!(
        mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x128, Some(LoForm::Split)),
        27_648
    );
    for dt in [Q5_0, Q8_0, Q4_0, Q2_0, Pq2_0, Q1_0, Pq1_0, Tq1_0, Ptq1_0] {
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, None),
            13_824
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, Some(LoForm::Split)),
            22_016
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, None),
            18_432
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, Some(LoForm::Split)),
            26_624
        );
    }
    for dt in [Iq4Nl, Iq4Xs, Mxfp4] {
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, None),
            14_848
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, Some(LoForm::Split)),
            23_040
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, None),
            19_456
        );
        assert_eq!(
            mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, Some(LoForm::Split)),
            27_648
        );
    }
    assert_eq!(
        mmq_wide_shared_bytes(infr_core::DType::Iq2S, MmqWideTile::Tile128x64, None),
        22_528
    );
    assert_eq!(
        mmq_wide_shared_bytes(
            infr_core::DType::Iq2S,
            MmqWideTile::Tile128x64,
            Some(LoForm::Split)
        ),
        30_720
    );
    assert_eq!(
        mmq_wide_shared_bytes(infr_core::DType::Iq2S, MmqWideTile::Tile128x128, None),
        27_648
    );
    assert_eq!(
        mmq_wide_shared_bytes(
            infr_core::DType::Iq2S,
            MmqWideTile::Tile128x128,
            Some(LoForm::Split)
        ),
        35_840
    );
    assert_eq!(
        mmq_wide_shared_bytes(infr_core::DType::Iq3S, MmqWideTile::Tile128x64, None),
        15_872
    );
    assert_eq!(
        mmq_wide_shared_bytes(
            infr_core::DType::Iq3S,
            MmqWideTile::Tile128x64,
            Some(LoForm::Split)
        ),
        24_064
    );
    assert_eq!(
        mmq_wide_shared_bytes(infr_core::DType::Iq3S, MmqWideTile::Tile128x128, None),
        20_480
    );
    assert_eq!(
        mmq_wide_shared_bytes(
            infr_core::DType::Iq3S,
            MmqWideTile::Tile128x128,
            Some(LoForm::Split)
        ),
        28_672
    );
    // The joint builds stage one block, `BK_BLKS = 1`, in half the memory.
    for want in ["const uint BK_BLKS = 1u;", "const uint BK_BLKS = 2u;"] {
        assert_eq!(src.matches(want).count(), 1, "{want}");
    }
    for (dt, bytes) in [
        (Q4K, 11_776),
        (Q5_1, 11_776),
        (Q6K, 11_264),
        (Q5_0, 11_008),
        (Q8_0, 11_008),
    ] {
        let (tile, lo) = (MmqWideTile::Tile128x64, Some(LoForm::Joint));
        assert!(native_gemm_mmq_wide_spv(dt, tile, lo).is_some(), "{dt:?}");
        assert_eq!(mmq_wide_shared_bytes(dt, tile, lo), bytes, "{dt:?}");
    }
}

/// [`DP4A_KQ_TILE`] is what the recorder sizes the grid and the adapter gates shapes by; the
/// shader only knows the `-DTILE_*` defines `build/shaders/gemm.rs` hands each build. Also
/// holds the staging's exact-division requirement (kq_stage.glsl: every thread moves the same
/// number of activation halves and weight quarters per step).
#[test]
fn dp4a_kq_tile_matches_build() {
    let build = include_str!("../../build/shaders/gemm.rs");
    let t = DP4A_KQ_TILE;
    let threads = (t.tokens / t.thread_tokens) * (t.rows / t.thread_rows);
    assert_eq!(threads * t.thread_tokens * t.thread_rows, t.tokens * t.rows);
    assert_eq!((t.tokens * t.k_blocks * 2) % threads, 0);
    assert_eq!((t.rows * t.k_blocks * 4) % threads, 0);
    for (dtype, fmt) in [
        (infr_core::DType::Q4K, "Q4K"),
        (infr_core::DType::Q5K, "Q5K"),
        (infr_core::DType::Q6K, "Q6K"),
    ] {
        let (plain, _) = native_gemm_dp4a_kq_spv(dtype).expect("dp4a build");
        let (lo, _) = native_gemm_dp4a_kq_lo_spv(dtype).expect("dp4a two-code build");
        for name in [plain, lo] {
            let at = build
                .find(&format!("\"{name}\""))
                .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
            let entry = &build[at..at + build[at..].find(')').expect("entry end")];
            if name == lo {
                assert!(
                    entry.contains("\"-DACT_LO\""),
                    "{name}: {entry} lacks -DACT_LO"
                );
            }
            for want in [
                format!("\"-DFMT_{fmt}\""),
                format!("\"-DTILE_BT={}u\"", t.tokens),
                format!("\"-DTILE_BW={}u\"", t.rows),
                format!("\"-DTILE_BKS={}u\"", t.k_blocks),
                format!("\"-DTILE_TT={}u\"", t.thread_tokens),
                format!("\"-DTILE_TW={}u\"", t.thread_rows),
            ] {
                assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
            }
        }
    }
}

/// [`native_gemm_kq_fma_shared_bytes`] is what decides whether a device can take the fp32
/// K-quant prefill GEMM at a tile width; the shader declares the arrays. Its tile constants,
/// its shared declarations (and no others), and the `-DBN` of each build must be the ones the
/// Rust side counts, and each build listed for a dtype must be compiled with its `-DFMT_*`.
#[test]
fn kq_fma_shared_matches_shader() {
    let src = include_str!("../../shaders/native_gemm_kq_fma.comp");
    for want in [
        format!("const uint BM = {KQ_FMA_BM}u;"),
        format!("const uint BK = {KQ_FMA_BK}u;"),
        "shared vec4 As[BK][BM / 4u];".to_string(),
        "shared vec4 Ws[BK][uint(BN) / 4u];".to_string(),
    ] {
        assert!(
            src.contains(&want),
            "native_gemm_kq_fma.comp lacks `{want}`"
        );
    }
    let shared = src
        .lines()
        .filter(|l| l.trim_start().starts_with("shared "))
        .count();
    assert_eq!(
        shared, 2,
        "native_gemm_kq_fma.comp declares other shared memory"
    );
    // The order model sums the kernel's K tiles in runs of this many elements.
    assert_eq!(KQ_FMA_BK, infr_core::emulate::BLOCK);
    let build = include_str!("../../build/shaders/gemm.rs");
    let moe_build = include_str!("../../build/shaders/moe.rs");
    use infr_core::DType::*;
    for (dtype, fmt) in [
        (Q4_0, "Q4_0"),
        (Q4K, "Q4K"),
        (Q5K, "Q5K"),
        (Q6K, "Q6K"),
        (Q3K, "Q3K"),
        (Q2K, "Q2K"),
        (Iq4Xs, "IQ4XS"),
        (Q5_0, "Q5_0"),
        (Q8_0, "Q8_0"),
        (Q4_1, "Q4_1"),
        (Q5_1, "Q5_1"),
        (Iq4Nl, "IQ4NL"),
        (Q2_0, "Q2_0"),
        (Pq2_0, "Q2_0"),
    ] {
        // PQ2_0 is the Q2_0 arm at a 128-element block.
        let group = (dtype == Pq2_0).then_some("\"-DQ2_0_QK=128u\"");
        assert!(native_gemm_kq_fma_block(dtype).is_some(), "{dtype:?}");
        assert!(
            native_gemm_kq_fma_block(dtype)
                .unwrap()
                .is_multiple_of(KQ_FMA_BK),
            "{dtype:?}: a split slice would cut the staging depth"
        );
        for bn in KQ_FMA_BN {
            let (name, _) = native_gemm_kq_fma_spv(dtype, bn).expect("kq_fma build");
            let at = build
                .find(&format!("\"{name}\""))
                .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
            let entry = &build[at..at + build[at..].find(')').expect("entry end")];
            for want in [format!("\"-DFMT_{fmt}\""), format!("\"-DBN={bn}\"")] {
                assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
            }
            assert_eq!(
                entry.contains("-DQ2_0_QK"),
                group.is_some(),
                "{name}: {entry}"
            );
            assert!(group.is_none_or(|g| entry.contains(g)), "{name}: {entry}");
        }
        for (bm, bn, paged) in [
            (KQ_FMA_EXPERT_BM, 64, false),
            (KQ_FMA_EXPERT_BM_SMALL, 64, false),
            (KQ_FMA_EXPERT_BM, 64, true),
            (KQ_FMA_EXPERT_BM_SMALL, 64, true),
        ] {
            let (name, _) =
                native_gemm_kq_fma_expert_spv(dtype, bm, bn, paged).expect("kq_fma expert build");
            let at = moe_build
                .find(&format!("\"{name}\""))
                .unwrap_or_else(|| panic!("{name} not in build/shaders/moe.rs"));
            let entry = &moe_build[at..at + moe_build[at..].find(')').expect("entry end")];
            for want in [
                format!("\"-DFMT_{fmt}\""),
                "\"-DEXPERT_GRID\"".to_string(),
                format!("\"-DBM_TILE={bm}\""),
                format!("\"-DBN={bn}\""),
            ] {
                assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
            }
            assert_eq!(entry.contains("\"-DPAGED\""), paged, "{name}: {entry}");
            assert_eq!(
                entry.contains("-DQ2_0_QK"),
                group.is_some(),
                "{name}: {entry}"
            );
            assert!(group.is_none_or(|g| entry.contains(g)), "{name}: {entry}");
        }
        if matches!(dtype, Q4K | Q6K) {
            for bm in [KQ_FMA_EXPERT_BM, KQ_FMA_EXPERT_BM_SMALL] {
                let (name, _) = native_gemm_kq_fma_expert_spv(dtype, bm, 128, false)
                    .expect("kq_fma wide expert build");
                let at = moe_build
                    .find(&format!("\"{name}\""))
                    .unwrap_or_else(|| panic!("{name} not in build/shaders/moe.rs"));
                let entry = &moe_build[at..at + moe_build[at..].find(')').expect("entry end")];
                for want in [
                    format!("\"-DFMT_{fmt}\""),
                    "\"-DEXPERT_GRID\"".to_string(),
                    format!("\"-DBM_TILE={bm}\""),
                    "\"-DBN=128\"".to_string(),
                ] {
                    assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
                }
            }
        }
    }
}

/// [`native_gemm_fma_wide_shared_bytes`] is what decides whether a device can take the wide float
/// FMA prefill GEMM (`native_gemm_fma.comp` `-DWIDE`) at a tile width; the shader declares the
/// arrays. Its tile constants, its shared declarations, and the `-DWIDE` / `-DBN` of each build
/// must be the ones the Rust side counts.
#[test]
fn fma_wide_shared_matches_shader() {
    let src = include_str!("../../shaders/native_gemm_fma.comp");
    let wide = src
        .split("#else // WIDE")
        .nth(1)
        .expect("native_gemm_fma.comp lacks `#else // WIDE`");
    for want in [
        format!("const uint BM = {FMA_WIDE_BM}u;"),
        format!("const uint BK = {FMA_WIDE_BK}u;"),
        "shared vec4 As[BK][BM / 4u];".to_string(),
        "shared vec4 Ws[BK][uint(BN) / 4u];".to_string(),
    ] {
        assert!(
            wide.contains(&want),
            "native_gemm_fma.comp WIDE path lacks `{want}`"
        );
    }
    let shared = wide
        .lines()
        .filter(|l| l.trim_start().starts_with("shared "))
        .count();
    assert_eq!(
        shared, 2,
        "native_gemm_fma.comp WIDE path declares other shared memory"
    );
    let build = include_str!("../../build/shaders/gemm.rs");
    for dtype in [
        infr_core::DType::F16,
        infr_core::DType::Bf16,
        infr_core::DType::F32,
    ] {
        for bn in FMA_WIDE_BN {
            let (name, _) = native_gemm_fma_wide_spv(dtype, bn, false).expect("fma_wide build");
            let at = build
                .find(&format!("\"{name}\""))
                .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
            let entry = &build[at..at + build[at..].find(')').expect("entry end")];
            for want in ["\"-DWIDE\"".to_string(), format!("\"-DBN={bn}\"")] {
                assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
            }
        }
    }
}

/// The decode specialization's reduction must be a PLAIN subgroup reduce, never
/// a clustered one. `attn_partial_dsplit.comp` (the width probe) spells the same width-32
/// reduction as `subgroupClusteredAdd(., 32)`, and glslang emits `ClusteredReduce` for it;
/// ACO then builds a different reduction tree and the output drifts ~1e-6 from
/// `attn_partial`'s — enough to need every `gpu_seam_matches_cpu*` golden re-blessed.
/// `attn_decode.comp` must stay on `subgroupAdd` so the bits match exactly.
///
/// Checked in the SPIR-V rather than trusted from the source, because the two spellings are a
/// one-word edit apart and nothing else would notice: `OpGroupNonUniformFAdd` (opcode 350)
/// carries its Operation right after the scope <id> — 0 = Reduce, 3 = ClusteredReduce.
#[test]
fn attn_decode_reduction_is_not_clustered() {
    const OP_GROUP_NON_UNIFORM_FADD: u16 = 350;
    const REDUCE: u32 = 0;
    // A SPIR-V module is a 5-word header then a stream of instructions; word 0 of each is
    // (wordcount << 16) | opcode.
    fn reduce_ops(spv: &[u32]) -> Vec<u32> {
        let mut ops = Vec::new();
        let mut i = 5usize;
        while i < spv.len() {
            let wc = (spv[i] >> 16) as usize;
            assert!(
                wc > 0 && i + wc <= spv.len(),
                "malformed SPIR-V at word {i}"
            );
            if (spv[i] & 0xffff) as u16 == OP_GROUP_NON_UNIFORM_FADD {
                // [0] opcode, [1] result type, [2] result id, [3] scope, [4] Operation
                ops.push(spv[i + 4]);
            }
            i += wc;
        }
        ops
    }
    let mut family: Vec<(&'static str, &'static [u32])> = Vec::new();
    for hd in [128usize, 256, 512] {
        for swa in [false, true] {
            for dynac in [false, true] {
                family.push(
                    attn_decode_kernel(hd, swa, dynac, 1, false, false).expect("family member"),
                );
            }
        }
    }
    for gqa in [2, 4] {
        for dynac in [false, true] {
            family.push(
                attn_decode_kernel(128, false, dynac, gqa, false, false).expect("GQA member"),
            );
        }
    }
    for dynac in [false, true] {
        family.push(
            attn_decode_kernel(128, false, dynac, 4, false, true).expect("rowsplit GQA member"),
        );
        family
            .push(attn_decode_kernel(128, false, dynac, 2, true, false).expect("short GQA member"));
        for swa in [false, true] {
            family.push(
                attn_decode_kernel(256, swa, dynac, 1, true, false).expect("short hd-256 member"),
            );
        }
    }
    assert_eq!(family.len(), 24, "the attn_decode family lost a member");
    // The kernels being matched, so the invariant is pinned to a real reference rather
    // than to a remembered fact about them.
    family.push(("attn_partial_bda", attn_partial_bda_spv()));
    family.push(("attn_partial_dynac_bda", attn_partial_dynac_bda_spv()));
    for (name, spv) in family {
        let ops = reduce_ops(spv);
        assert!(
            !ops.is_empty(),
            "{name}: found no OpGroupNonUniformFAdd at all — this check matched nothing"
        );
        assert!(
            ops.iter().all(|&o| o == REDUCE),
            "{name}: subgroup float add is not a plain Reduce (operations {ops:?}); \
             3 = ClusteredReduce, which changes the reduction tree and breaks bit-identity"
        );
    }
}

#[test]
fn bf16_gemv_variant_respects_caps_and_precedence() {
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();

    // Off by default even when all caps are present.
    caps.f16 = true;
    caps.bf16 = true;
    caps.bf16_dot = true;
    caps.subgroup_rotate = true;
    assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

    // gemv.subgroup_rotate alone.
    tuning.gemv_subgroup_rotate = true;
    assert_eq!(
        bf16_gemv_variant(&caps, &tuning),
        Bf16GemvVariant::SubgroupRotate
    );

    // gemv.bf16_dot takes precedence over gemv.subgroup_rotate when both are enabled.
    tuning.gemv_bf16_dot = true;
    assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Bf16Dot);

    // Missing caps.bf16 falls back to SubgroupRotate (since sgrot is also enabled).
    caps.bf16 = false;
    assert_eq!(
        bf16_gemv_variant(&caps, &tuning),
        Bf16GemvVariant::SubgroupRotate
    );

    // Missing caps.subgroup_rotate as well falls back to Default.
    caps.subgroup_rotate = false;
    assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

    // Missing caps.f16 also gates bf16_dot off.
    caps.bf16 = true;
    caps.f16 = false;
    assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

    // Missing caps.bf16_dot itself gates bf16_dot off even when f16 and bf16 are present.
    caps.f16 = true;
    caps.bf16_dot = false;
    assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

    // Verify SPIR-V getters resolve each variant's compiled module name.
    assert_eq!(
        native_bf16_build_spv(Bf16GemvVariant::Default, false).0,
        "native_bf16"
    );
    assert_eq!(
        native_bf16_build_spv(Bf16GemvVariant::Default, true).0,
        "native_bf16_res"
    );
    assert_eq!(
        native_bf16_build_spv(Bf16GemvVariant::Bf16Dot, false).0,
        "native_bf16_dot"
    );
    assert_eq!(
        native_bf16_build_spv(Bf16GemvVariant::Bf16Dot, true).0,
        "native_bf16_dot_res"
    );
    assert_eq!(
        native_bf16_build_spv(Bf16GemvVariant::SubgroupRotate, false).0,
        "native_bf16_sgrot"
    );
    assert_eq!(
        native_bf16_build_spv(Bf16GemvVariant::SubgroupRotate, true).0,
        "native_bf16_sgrot_res"
    );
    assert_eq!(
        native_mrow_bf16_spv(Bf16GemvVariant::Default).0,
        "native_mrow_bf16"
    );
    assert_eq!(
        native_mrow_bf16_spv(Bf16GemvVariant::Bf16Dot).0,
        "native_mrow_bf16_dot"
    );
    assert_eq!(
        native_mrow_bf16_spv(Bf16GemvVariant::SubgroupRotate).0,
        "native_mrow_bf16_sgrot"
    );
}

#[test]
fn f8cm_coopmat2_gate_requires_caps_and_both_tuning_flags() {
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();

    // Off by default even when hardware reports both f8_coopmat and coopmat2.
    caps.coopmat_f8 = Some(infr_core::backend::COOPMAT_TILE_16);
    caps.coopmat2 = true;
    assert!(!f8cm_coopmat2_ok(&caps, &tuning));

    // gemm_f8cm.enabled alone does not turn on coopmat2.
    tuning.gemm_f8cm_enabled = true;
    assert!(!f8cm_coopmat2_ok(&caps, &tuning));

    // Both tuning flags and both capabilities enable coopmat2.
    tuning.gemm_f8cm_coopmat2 = true;
    assert!(f8cm_coopmat2_ok(&caps, &tuning));

    // Disabling gemm_f8cm.enabled disables coopmat2 even if gemm_f8cm.coopmat2 is true.
    tuning.gemm_f8cm_enabled = false;
    assert!(!f8cm_coopmat2_ok(&caps, &tuning));
    tuning.gemm_f8cm_enabled = true;

    // Missing caps.coopmat2 gates off.
    caps.coopmat2 = false;
    assert!(!f8cm_coopmat2_ok(&caps, &tuning));
    caps.coopmat2 = true;

    // Missing caps.f8_coopmat() gates off.
    caps.coopmat_f8 = None;
    assert!(!f8cm_coopmat2_ok(&caps, &tuning));

    // Verify both SPIR-V modules are embedded and non-empty.
    assert!(!native_gemm_f8cm_cm2_q8_0_spv().is_empty());
    assert!(!native_gemm_f8cm_cm2_q8_0_n128_spv().is_empty());
}

#[test]
fn moe_f16_coopvec_gate_checks_caps_tuning_dtype_shape_and_alignment() {
    use infr_core::DType;
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();
    let ok = |c: &infr_core::backend::Capabilities,
              t: &crate::tuning::Tuning,
              dt: DType,
              in_f: usize,
              out_f: usize,
              addr: u64,
              stride: u32| moe_f16_coopvec_ok(c, t, dt, in_f, out_f, addr, stride);

    // Off by default even when the device has both capabilities.
    caps.f16 = true;
    caps.coopvec = true;
    caps.coopvec_f16_f32 = true;
    assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));

    tuning.moe_coopvec = true;
    assert!(ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));
    assert!(ok(&caps, &tuning, DType::F16, 32, 16, 64, 1024));

    // A device with the coopvec feature but without the F16-in / F32-result combination (or
    // without f16) never selects it.
    caps.coopvec_f16_f32 = false;
    assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));
    caps.coopvec = true;
    caps.coopvec_f16_f32 = true;
    caps.f16 = false;
    assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));
    caps.f16 = true;

    // F16 banks only.
    assert!(!ok(&caps, &tuning, DType::Bf16, 64, 64, 0x1000, 8192));
    assert!(!ok(&caps, &tuning, DType::Q8_0, 64, 64, 0x1000, 8192));

    // Shape and alignment.
    assert!(!ok(&caps, &tuning, DType::F16, 0, 64, 0x1000, 8192));
    assert!(!ok(&caps, &tuning, DType::F16, 64, 0, 0x1000, 8192));
    assert!(!ok(&caps, &tuning, DType::F16, 48, 64, 0x1000, 8192));
    assert!(!ok(&caps, &tuning, DType::F16, 64, 24, 0x1000, 8192));
    assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1020, 8192));
    assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8160));

    let (name, spv) = native_idm_f16_coopvec_spv();
    assert_eq!(name, "native_idm_f16_coopvec");
    assert!(!spv.is_empty());
}

#[test]
fn flash_coopmat2_gate_requires_coopmat2_f16_coopmat_and_the_parameter() {
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();

    // Off by default even on a device with both capabilities.
    caps.coopmat2 = true;
    caps.coopmat_f16 = Some(infr_core::backend::COOPMAT_TILE_16);
    assert!(!flash_coopmat2_ok(&caps, &tuning));

    tuning.flash_coopmat2 = true;
    assert!(flash_coopmat2_ok(&caps, &tuning));

    // A device without coopmat2 never selects it, whatever the parameter says.
    caps.coopmat2 = false;
    assert!(!flash_coopmat2_ok(&caps, &tuning));
    caps.coopmat2 = true;

    // Nor one without the 16x16x16 f16 tier.
    caps.coopmat_f16 = None;
    assert!(!flash_coopmat2_ok(&caps, &tuning));

    assert!(!attn_flash_cm2_spv().is_empty());
}

/// The capabilities an `OpCapability` instruction declares in a SPIR-V module: its opcode is 17
/// and it is two words long (SPIR-V specification, "OpCapability").
fn spirv_capabilities(words: &[u32]) -> Vec<u32> {
    const OP_CAPABILITY: u32 = (2 << 16) | 17;
    // Skip the five-word header; walk instruction by instruction by each word count.
    let mut caps = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if words[i] == OP_CAPABILITY {
            caps.push(words[i + 1]);
        }
        i += len.max(1);
    }
    caps
}

/// Bytes of Workgroup (shared) storage a SPIR-V module declares at the defaults of any
/// specialization constants: [`spirv_workgroup_bytes_with`] with no constants.
fn spirv_workgroup_bytes(words: &[u32]) -> usize {
    spirv_workgroup_bytes_with(words, &[])
}

/// Bytes of Workgroup (shared) storage a SPIR-V module declares when specialized with
/// `constants` (`(constant_id, value)`): every `OpVariable` of storage class Workgroup, sized as
/// its array length (an `OpConstant` or `OpSpecConstant`, overridden when `constants` names its
/// `SpecId`) times its element's size, the element being a scalar int/float or a vector of them.
/// Any other type is a panic, so a shader that starts declaring one fails loudly here instead of
/// being undercounted.
fn spirv_workgroup_bytes_with(words: &[u32], constants: &[(u32, u32)]) -> usize {
    use std::collections::HashMap;
    // SPIR-V opcodes and the Workgroup storage class (spirv.h).
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const DECORATION_SPEC_ID: u32 = 1;
    const WORKGROUP: u32 = 4;
    // Type id -> size in bytes (scalars and vectors), and the pointer / array / constant
    // tables.
    let mut size: HashMap<u32, usize> = HashMap::new();
    let mut pointee: HashMap<u32, u32> = HashMap::new();
    let mut array: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut constant: HashMap<u32, u32> = HashMap::new();
    let mut spec_ids: HashMap<u32, u32> = HashMap::new();
    let mut vars = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (op, len) = (words[i] & 0xffff, (words[i] >> 16) as usize);
        let w = &words[i..i + len.max(1)];
        match op {
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                size.insert(w[1], w[2] as usize / 8);
            }
            OP_TYPE_VECTOR => {
                size.insert(w[1], size[&w[2]] * w[3] as usize);
            }
            OP_TYPE_ARRAY => {
                array.insert(w[1], (w[2], w[3]));
            }
            OP_TYPE_POINTER if w[2] == WORKGROUP => {
                pointee.insert(w[1], w[3]);
            }
            OP_CONSTANT | OP_SPEC_CONSTANT => {
                constant.insert(w[2], w[3]);
            }
            OP_DECORATE if w.get(2) == Some(&DECORATION_SPEC_ID) => {
                spec_ids.insert(w[1], w[3]);
            }
            // A variable's result type is its pointer type, which `pointee` resolves.
            OP_VARIABLE if w[3] == WORKGROUP => vars.push(w[1]),
            _ => {}
        }
        i += len.max(1);
    }
    vars.iter()
        .map(|ptr| {
            let ty = pointee[ptr];
            let (elem, len) = array[&ty];
            let count = spec_ids
                .get(&len)
                .and_then(|spec| {
                    constants
                        .iter()
                        .find_map(|&(c, v)| (c == *spec).then_some(v))
                })
                .unwrap_or_else(|| constant[&len]);
            size[&elem] * count as usize
        })
        .sum()
}

/// The `reg` build of `native_gemv_rm_v2.comp` sizes its shared `reg_part` array by `params.glsl`'s
/// `P_WARPS` (`WARPS_SPEC_ID`), and the host specializes it via `wg64_params` for the device's
/// subgroup width (down to 8 lanes on Intel). Read off the SPIR-V at each width and at defaults:
/// every subgroup must have a slot, since a write past the array can still give right results on a
/// GPU.
#[test]
fn the_reg_gemv_has_a_shared_slot_for_every_eight_lane_subgroup() {
    for res in [false, true] {
        let (name, words) = native_rm_v2_streamed_build_spv("reg", infr_core::DType::Q4K, res)
            .expect("reg Q4_K build");
        let ids = crate::spirv::spec_ids(words);
        assert!(
            ids.contains(&crate::spec::WARPS_SPEC_ID) && ids.contains(&crate::spec::WG_X_SPEC_ID),
            "{name}: missing params.glsl specialization constants ({ids:?})"
        );
        // Unspecialized defaults (`P_SG_DEFAULT = 32`, `P_WARPS_DEFAULT = 2`).
        let [dx, dy, dz] = crate::spirv::local_size(words).expect("default LocalSize");
        let default_slots = spirv_workgroup_bytes(words) / size_of::<f32>();
        let default_subgroups = (dx * dy * dz) as usize / 32;
        assert!(
            default_slots >= default_subgroups,
            "{name} defaults: {default_slots} shared slots for {default_subgroups} subgroups"
        );
        // Specialized for every subgroup width the host can pin (`sg` in 8..=64, 64 invocations).
        for sg in [8u32, 16, 32, 64] {
            let params = crate::spec::KernelParams::multi(sg, 64 / sg);
            let constants = crate::spec::Shape::Params(params).constants(words);
            crate::spec::check_constants_supplied(words, &constants).unwrap();
            let [x, y, z] =
                crate::spirv::local_size_with(words, &constants).expect("specialized LocalSize");
            let subgroups = (x * y * z) as usize / sg as usize;
            // `reg_part` is the only shared variable of these builds.
            let slots = spirv_workgroup_bytes_with(words, &constants) / size_of::<f32>();
            assert!(
                slots >= subgroups,
                "{name} (sg={sg}): {slots} shared slots for {subgroups} subgroups"
            );
        }
    }
}

/// No coopvec build declares a capability infr never enables on the device:
/// `ReplicatedCompositesEXT` (a `coopvecNV<..>(0.0)` constructor compiles to
/// `OpConstantCompositeReplicateEXT`; VK_EXT_shader_replicated_composites is not enabled).
#[test]
fn coopvec_builds_declare_no_replicated_composites() {
    // SPIR-V `Capability` enumerants (spirv.h).
    const REPLICATED_COMPOSITES_EXT: u32 = 6024;
    const COOPERATIVE_VECTOR_NV: u32 = 5394;
    for (name, words) in [
        native_f16_coopvec_spv(false),
        native_f16_coopvec_spv(true),
        native_quant_coopvec_spv(infr_core::DType::Q8_0, false).expect("q8_0"),
        native_quant_coopvec_spv(infr_core::DType::Q8_0, true).expect("q8_0_res"),
        native_quant_coopvec_spv(infr_core::DType::Q4K, false).expect("q4k"),
        native_quant_coopvec_spv(infr_core::DType::Q4K, true).expect("q4k_res"),
        native_i8_coopvec_spv(false),
        native_i8_coopvec_spv(true),
        native_f8_coopvec_spv(false),
        native_f8_coopvec_spv(true),
        native_idm_f16_coopvec_spv(),
        native_idm_quant_coopvec_spv(infr_core::DType::Q8_0).expect("idm_q8_0"),
        native_idm_quant_coopvec_spv(infr_core::DType::Q4K).expect("idm_q4k"),
    ] {
        let caps = spirv_capabilities(words);
        // The scan sees the module's capabilities at all.
        assert!(caps.contains(&COOPERATIVE_VECTOR_NV), "{name}: {caps:?}");
        assert!(
            !caps.contains(&REPLICATED_COMPOSITES_EXT),
            "{name} declares ReplicatedCompositesEXT"
        );
    }
}

#[test]
fn attn_flash_cm2_hd_and_mla_gates_and_spvs() {
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();
    caps.coopmat2 = true;
    caps.coopmat_f16 = Some(infr_core::backend::COOPMAT_TILE_16);

    // Default off.
    for hd in [64, 128, 256, 512] {
        assert!(!flash_coopmat2_hd_ok(&caps, &tuning, hd));
    }

    tuning.flash_coopmat2 = true;
    for (hd, want_name, want_br) in [
        (64, "attn_flash_cm2_hd64", 64),
        (128, "attn_flash_cm2", 64),
        (256, "attn_flash_cm2_hd256", 64),
        (512, "attn_flash_cm2_hd512", 32),
    ] {
        assert!(flash_coopmat2_hd_ok(&caps, &tuning, hd));
        let (name, spv, br) = attn_flash_cm2_spv_for_hd(hd).expect("cm2 build");
        assert_eq!(name, want_name);
        assert_eq!(br, want_br);
        assert!(!spv.is_empty());
    }
    assert!(!flash_coopmat2_hd_ok(&caps, &tuning, 96));
    assert!(attn_flash_cm2_spv_for_hd(96).is_none());

    let (mla_name, mla_spv) = attn_flash_cm2_hd576_512_spv();
    assert_eq!(mla_name, "attn_flash_cm2_hd576_512");
    assert!(!mla_spv.is_empty());
}

#[test]
fn coopmat2_gemm_and_moe_gates_and_spvs() {
    use infr_core::DType::{Mxfp4, Q4K, Q6K, Q8_0};
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();
    caps.coopmat2 = true;
    caps.coopmat_f16 = Some(infr_core::backend::COOPMAT_TILE_16);
    caps.coopmat_bf16 = Some(infr_core::backend::COOPMAT_TILE_16);
    caps.coopmat_i8 = Some(infr_core::backend::COOPMAT_TILE_16);

    // Off by default even with full hardware capabilities.
    assert!(!f16_coopmat2_gemm_ok(&caps, &tuning));
    assert!(!bf16_coopmat2_gemm_ok(&caps, &tuning));
    assert!(!i8cm_kq_coopmat2_ok(&caps, &tuning, Q4K));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &tuning, Q4K));

    // Opt-in flags gate each family cleanly.
    tuning.gemm_f8cm_coopmat2 = true;
    tuning.gemm_float_coopmat = true;
    assert!(f16_coopmat2_gemm_ok(&caps, &tuning));
    assert!(bf16_coopmat2_gemm_ok(&caps, &tuning));
    assert!(!native_gemm_f16_cm2_spv(false).1.is_empty());
    assert!(!native_gemm_f16_cm2_spv(true).1.is_empty());
    assert!(!native_gemm_bf16_cm2_spv(false).1.is_empty());
    assert!(!native_gemm_bf16_cm2_spv(true).1.is_empty());

    tuning.i8cm_kq_enabled = true;
    assert!(i8cm_kq_coopmat2_ok(&caps, &tuning, Q4K));
    assert!(i8cm_kq_coopmat2_ok(&caps, &tuning, Q6K));
    assert!(!i8cm_kq_coopmat2_ok(&caps, &tuning, Q8_0));
    for dt in [Q4K, Q6K] {
        for res in [false, true] {
            assert!(
                !native_gemm_i8cm_cm2_kq_spv(dt, res)
                    .expect("spv")
                    .1
                    .is_empty()
            );
        }
    }
    assert!(native_gemm_i8cm_cm2_kq_spv(Q8_0, false).is_none());

    tuning.moe_coopmat_experts = true;
    tuning.moe_coopmat_mxfp4 = true;
    assert!(moe_i8cm_kq_coopmat2_ok(&caps, &tuning, Q4K));
    assert!(moe_i8cm_kq_coopmat2_ok(&caps, &tuning, Q6K));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &tuning, Mxfp4));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &tuning, Q8_0));
    for dt in [Q4K, Q6K] {
        for bm32 in [false, true] {
            assert!(
                !native_gemm_i8cm_cm2_kq_xp_spv(dt, bm32)
                    .expect("xp spv")
                    .1
                    .is_empty()
            );
        }
    }
    assert!(native_gemm_i8cm_cm2_kq_xp_spv(Q8_0, false).is_none());

    // Dropping caps.coopmat2 gates everything back off.
    caps.coopmat2 = false;
    assert!(!f16_coopmat2_gemm_ok(&caps, &tuning));
    assert!(!bf16_coopmat2_gemm_ok(&caps, &tuning));
    assert!(!i8cm_kq_coopmat2_ok(&caps, &tuning, Q4K));
    assert!(!moe_i8cm_kq_coopmat2_ok(&caps, &tuning, Q4K));
}

#[test]
fn quantized_coopvec_gates_and_combo_probes() {
    use ash::vk::ComponentTypeKHR as Ct;
    use infr_core::DType::{F16, Q4K, Q8_0};

    assert!(crate::caps::coopvec_i8_i32_supported([(
        Ct::SINT8,
        Ct::SINT8,
        Ct::SINT8,
        Ct::SINT32,
        Ct::SINT32,
    )]));
    assert!(!crate::caps::coopvec_i8_i32_supported([(
        Ct::FLOAT16,
        Ct::FLOAT16,
        Ct::FLOAT16,
        Ct::FLOAT32,
        Ct::FLOAT32,
    )]));
    let e4m3 = Ct::from_raw(crate::caps::CT_E4M3);
    assert!(crate::caps::coopvec_f8_e4m3_f32_supported([(
        Ct::FLOAT16,
        e4m3,
        e4m3,
        Ct::FLOAT32,
        Ct::FLOAT32,
    )]));
    assert!(!crate::caps::coopvec_f8_e4m3_f32_supported([(
        Ct::FLOAT16,
        Ct::FLOAT16,
        Ct::FLOAT16,
        Ct::FLOAT32,
        Ct::FLOAT32,
    )]));

    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();
    caps.i8 = true;
    caps.coopvec = true;

    // Off by default.
    assert!(!quant_coopvec_gemv_ok(
        &caps, &tuning, true, Q8_0, 1, 64, 64, 64
    ));
    assert!(!raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, false, 1, 64, 64, 64
    ));
    assert!(!moe_quant_coopvec_ok(
        &caps, &tuning, true, Q8_0, 64, 64, 64, 64
    ));

    tuning.gemv_coopvec = true;
    assert!(quant_coopvec_gemv_ok(
        &caps, &tuning, true, Q8_0, 1, 64, 64, 4
    ));
    assert!(quant_coopvec_gemv_ok(
        &caps, &tuning, true, Q4K, 1, 256, 64, 4
    ));
    assert!(!quant_coopvec_gemv_ok(
        &caps, &tuning, true, Q4K, 1, 128, 64, 4
    ));
    assert!(!quant_coopvec_gemv_ok(
        &caps, &tuning, true, F16, 1, 64, 64, 64
    ));
    assert!(!quant_coopvec_gemv_ok(
        &caps, &tuning, false, Q8_0, 1, 64, 64, 64
    ));
    assert!(raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, false, 1, 64, 64, 64
    ));
    assert!(!raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, false, 1, 32, 64, 64
    ));
    assert!(!raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, false, 1, 64, 64, 32
    ));
    // FP8 raw coopvec also requires caps.f16; INT8 and FP8 both require caps.i8.
    assert!(!raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, true, 1, 64, 64, 64
    ));
    caps.f16 = true;
    assert!(raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, true, 1, 64, 64, 64
    ));
    caps.i8 = false;
    assert!(!raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, false, 1, 64, 64, 64
    ));
    assert!(!raw_quant_coopvec_gemv_ok(
        &caps, &tuning, true, true, 1, 64, 64, 64
    ));
    caps.i8 = true;
    assert_eq!(quant_coopvec_groups(512), 1);
    assert_eq!(quant_coopvec_groups(528), 2);

    tuning.moe_coopvec = true;
    assert!(moe_quant_coopvec_ok(
        &caps, &tuning, true, Q8_0, 64, 64, 4, 4
    ));
    assert!(moe_quant_coopvec_ok(
        &caps, &tuning, true, Q4K, 256, 64, 4, 4
    ));
    assert!(!moe_quant_coopvec_ok(
        &caps, &tuning, true, Q4K, 128, 64, 4, 4
    ));
    assert!(!moe_quant_coopvec_ok(
        &caps, &tuning, true, F16, 64, 64, 64, 64
    ));
    assert_eq!(idm_quant_coopvec_groups(2, 4, 64), 1);
    assert_eq!(idm_quant_coopvec_groups(2, 4, 128), 2);
}

#[test]
fn f16_coopvec_gemv_gate_checks_caps_tuning_shape_and_alignment() {
    let mut caps = infr_core::backend::Capabilities::default();
    let mut tuning = crate::tuning::Tuning::default();

    // Off by default even when caps and shape qualify.
    caps.f16 = true;
    caps.coopvec = true;
    caps.coopvec_f16_f32 = true;
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));

    // Enabled with valid decode shape and 64-byte aligned address.
    tuning.gemv_coopvec = true;
    assert!(f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));
    assert!(f16_coopvec_gemv_ok(&caps, &tuning, 1, 32, 16, 64));

    // Capability guards.
    caps.coopvec_f16_f32 = false;
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));
    caps.coopvec = true;
    caps.coopvec_f16_f32 = true;
    caps.f16 = false;
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));
    caps.f16 = true;

    // Shape and alignment guards fall through cleanly (in_f % 32 == 0, out_f % 16 == 0,
    // arena_addr % 64 == 0 per VUID-RuntimeSpirv-OpCooperativeVectorMatrixMulNV-10097).
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 2, 64, 64, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 0, 64, 64, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 0, 64, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 0, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 16, 64, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 24, 64, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 24, 0x1000));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 32));
    assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1001));

    // Verify both SPIR-V modules resolve with expected names and non-empty words.
    let (name, spv) = native_f16_coopvec_spv(false);
    assert_eq!(name, "native_f16_coopvec");
    assert!(!spv.is_empty());
    let (name_res, spv_res) = native_f16_coopvec_spv(true);
    assert_eq!(name_res, "native_f16_coopvec_res");
    assert!(!spv_res.is_empty());
}

fn cpu(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f32;
            for kk in 0..k {
                s += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = s;
        }
    }
    c
}

fn check(got: &[f32], want: &[f32], label: &str) {
    let mut max_rel = 0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        max_rel = infr_testkit::nan_max(max_rel, (g - w).abs() / w.abs().max(1.0));
    }
    println!("{label} max_rel_err = {max_rel:.4e}");
    assert!(max_rel < 2e-2, "{label} rel err {max_rel} too high");
}

#[test]
#[ignore = "requires a Vulkan GPU with cooperative matrix"]
fn coopmat_gemm_tiled_matches_cpu() {
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "coopmat_gemm_tiled_matches_cpu") {
        return;
    }
    let (m, k, n) = (128usize, 96usize, 64usize); // m,n %64, k %32
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let got = be.matmul_f16(&a, &b, m, k, n).unwrap();
    check(&got, &cpu(&a, &b, m, k, n), "tiled");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn warp_gemm_matches_cpu() {
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "warp_gemm_matches_cpu") {
        return;
    }
    for &(m, k, n) in &[
        (128usize, 16usize, 128usize),
        (256, 128, 256),
        (128, 512, 128),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let got = be.matmul_warp(&a, &b, m, k, n).unwrap();
        check(&got, &cpu(&a, &b, m, k, n), "warp");
    }
}

#[test]
#[ignore = "benchmark, requires GPU"]
fn coopmat_gemm_bench() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = VulkanBackend::new().unwrap();
    if !crate::test_has_f16_coopmat(&be, "coopmat_gemm_bench") {
        return;
    }
    for s in [1024usize, 2048, 4096] {
        let dt = be.bench_tiled_gemm(s, s, s, 20).unwrap();
        let flops = 2.0 * (s as f64).powi(3);
        println!(
            "tiled coopmat GEMM {s}^3: {:.3} ms, {:.0} GFLOP/s",
            dt * 1e3,
            flops / dt / 1e9
        );
    }
    // Attention shapes (per head, 32k ctx): QK=[512,128]·[128,32768], PV=[512,32768]·[32768,128]
    for &(m, k, n, label) in &[
        (512usize, 128usize, 32768usize, "QK m512 k128 n32k"),
        (512, 32768, 128, "PV m512 k32k n128"),
    ] {
        let dt = be.bench_tiled_gemm(m, k, n, 20).unwrap();
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        println!(
            "tiled coopmat GEMM {label}: {:.3} ms, {:.0} GFLOP/s",
            dt * 1e3,
            flops / dt / 1e9
        );
    }
    // mul_mm-style warp-tiled GEMM at the same shapes (m,n %128, k %16)
    for &(m, k, n, label) in &[
        (2048usize, 2048usize, 2048usize, "warp 2048^3"),
        (512, 128, 32768, "warp QK m512 k128 n32k"),
        (512, 32768, 128, "warp PV m512 k32k n128"),
    ] {
        let dt = be.bench_warp_gemm(m, k, n, 20).unwrap();
        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        println!(
            "{label}: {:.3} ms, {:.0} GFLOP/s",
            dt * 1e3,
            flops / dt / 1e9
        );
    }
}

/// The `attn_flash_cm8` builds: one per head dim and head count, none for another shape, and each
/// within the 32 KiB of shared memory that lets four workgroups share a DG2 core.
#[test]
fn the_cm8_flash_builds_cover_their_shapes_within_32_kib() {
    for (hd, rows) in [(128, 64), (256, 32)] {
        let shared = flash_cm8_shared_bytes(hd).expect("a build");
        assert!(shared <= 32 * 1024, "hd {hd}: {shared} bytes");
        for g in [1, 2, 4] {
            let (name, spv, bm) = attn_flash_cm8_spv(hd, g).expect("a build");
            let suffix = if g > 1 {
                format!("_g{g}")
            } else {
                String::new()
            };
            assert_eq!(name, format!("attn_flash_cm8_hd{hd}{suffix}"));
            assert_eq!(bm, rows, "{name}");
            assert_eq!(spirv_workgroup_bytes(spv), shared as usize, "{name}");
        }
    }
    for (hd, g) in [(64, 1), (192, 2), (512, 1), (128, 8), (256, 0)] {
        assert!(attn_flash_cm8_spv(hd, g).is_none(), "hd {hd}, {g} heads");
    }
}

/// The scaled score, the subtraction from it and the running sum carry `NoContraction` in every
/// `attn_flash_cm8` build: a driver that fused them in one `GQA_G` build and not in another would
/// break their bit identity. The only undecorated float multiplies are by 2^15 and 2^-15, exact.
#[test]
fn the_cm8_flash_builds_forbid_contraction_where_bits_must_agree() {
    const OP_DECORATE: u32 = 71;
    const NO_CONTRACTION: u32 = 42;
    const OP_FADD: u32 = 129;
    const OP_FSUB: u32 = 131;
    const OP_FMUL: u32 = 133;
    for hd in [128, 256] {
        for g in [1, 2, 4] {
            let (name, spv, _) = attn_flash_cm8_spv(hd, g).expect("a build");
            let mut fixed = std::collections::HashSet::new();
            let (mut loose_sums, mut fixed_products) = (0, 0);
            let mut at = 5;
            while at < spv.len() {
                let (words, op) = ((spv[at] >> 16) as usize, spv[at] & 0xffff);
                if op == OP_DECORATE && spv[at + 2] == NO_CONTRACTION {
                    fixed.insert(spv[at + 1]);
                }
                let held = words > 2 && fixed.contains(&spv[at + 2]);
                if matches!(op, OP_FADD | OP_FSUB) && !held {
                    loose_sums += 1;
                }
                if op == OP_FMUL && held {
                    fixed_products += 1;
                }
                at += words;
            }
            assert_eq!(loose_sums, 0, "{name}: an add or subtract may be fused");
            assert_eq!(
                fixed_products, 9,
                "{name}: eight scores and the running sum"
            );
        }
    }
}
