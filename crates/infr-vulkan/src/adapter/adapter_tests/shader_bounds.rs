//! Host constants and shapes held to the shader sources that state them.

use super::*;

/// Read a `#define <name> <integer>` back out of GLSL source, with or without GLSL's `u`
/// suffix. Panics when the define is gone — a shader that no longer states its bound is exactly
/// the drift this guards.
fn glsl_define_u32(src: &str, name: &str) -> u32 {
    for line in src.lines() {
        let Some(rest) = line.trim_start().strip_prefix("#define ") else {
            continue;
        };
        let mut it = rest.split_whitespace();
        if it.next() == Some(name) {
            let v = it
                .next()
                .unwrap_or_else(|| panic!("`#define {name}` has no value"));
            return v
                .strip_suffix('u')
                .unwrap_or(v)
                .parse()
                .unwrap_or_else(|e| panic!("`#define {name} {v}` is not a u32: {e}"));
        }
    }
    panic!("`#define {name}` not found in the shader source");
}

/// `src` sizes what `decls` declare by the generated `shared_limits.glsl`, which the recorder's
/// limits come from too: it includes that file and states no `limit` of its own.
fn sized_by_the_generated_limit(name: &str, src: &str, limit: &str, decls: &[&str]) {
    assert!(
        src.contains("#include \"shared_limits.glsl\"")
            && !src.contains(&format!("#define {limit} ")),
        "{name} no longer takes {limit} from shared_limits.glsl"
    );
    for decl in decls {
        assert!(
            src.contains(decl),
            "{name} no longer has `{decl}`, which {limit} bounds"
        );
    }
}

/// `mla.comp` cannot refuse dims past its shared arrays, so the host's refusals hold only while
/// the arrays are sized by the limits it refuses by.
#[test]
fn mla_shader_bounds_match_host() {
    let src = include_str!("../../../shaders/mla.comp");
    for (limit, decl) in [
        ("MLA_MAX_KEY_LEN", "shared float sq[MLA_MAX_KEY_LEN];"),
        (
            "MLA_MAX_KV_LORA_RANK",
            "shared float sv[MLA_MAX_KV_LORA_RANK];",
        ),
    ] {
        sized_by_the_generated_limit("mla.comp", src, limit, &[decl]);
    }
}

/// `hyper_mix.comp` holds a token's whole `hc x hc` Sinkhorn matrix in a private array of
/// `HC_MAX * HC_MAX` floats and cannot bounds-check it; `hyper_check_hc` admits every `hc` up to
/// `HYPER_CONNECT_MAX_MULT`. Raise the host bound without the shader's and the widest admitted
/// streams write past the array — undefined, not an error.
#[test]
fn hyper_mix_bound_matches_host() {
    let src = include_str!("../../../shaders/hyper_mix.comp");
    assert_eq!(
        glsl_define_u32(src, "HC_MAX"),
        infr_core::graph::HYPER_CONNECT_MAX_MULT,
        "hyper_mix.comp's HC_MAX drifted from HYPER_CONNECT_MAX_MULT"
    );
    assert!(
        src.contains("float m[HC_MAX*HC_MAX];"),
        "hyper_mix.comp's matrix is no longer sized by HC_MAX"
    );
}

/// Same drift guard, one axis over: the `-DMLA_SG` builds specialize `P_SG` / `P_WARPS` via
/// `params.glsl` (`P_WG_X = 128`) and size their cross-subgroup scratch as `2 * MLA_SG_KB * P_WARPS`.
#[test]
fn mla_sg_width_matches_host() {
    let src = include_str!("../../../shaders/mla.comp");
    assert!(
        src.contains("#define P_SG_DEFAULT 32")
            && src.contains("#define P_WARPS_DEFAULT 4")
            && src.contains("#include \"params.glsl\"")
            && src.contains("shared float sgred[2 * MLA_SG_KB * P_WARPS];"),
        "mla.comp's sgred[] is no longer parameterized through params.glsl's P_WARPS"
    );
}

/// The split-K kernels' score arrays are sized by the limits the recorder refuses a longer chunk
/// by, the rows-batched build's through the `-DSC_MAX` that `build/shaders/attn.rs` passes, and
/// the combine's by the chunk count.
#[test]
fn attn_partial_chunk_bound_matches_host() {
    sized_by_the_generated_limit(
        "attn_partial.comp",
        include_str!("../../../shaders/attn_partial.comp"),
        "ATTN_PARTIAL_MAX_CHUNK",
        &["shared float sc[ATTN_PARTIAL_MAX_CHUNK];"],
    );
    sized_by_the_generated_limit(
        "attn_partial_mrows.comp",
        include_str!("../../../shaders/attn_partial_mrows.comp"),
        "ATTN_MROWS_CHUNK",
        &["const uint SC = SC_MAX;", "shared float sc[NS * SC];"],
    );
    assert!(
        include_str!("../../../build/shaders/attn.rs").contains("\"-DSC_MAX=ATTN_MROWS_CHUNK\""),
        "attn_partial_mrows_c256's SC_MAX is no longer ATTN_MROWS_CHUNK"
    );
    sized_by_the_generated_limit(
        "attn_combine.comp",
        include_str!("../../../shaders/attn_combine.comp"),
        "ATTN_MAX_CHUNKS",
        &[
            "shared float spm[ATTN_MAX_CHUNKS];",
            "shared float spl[ATTN_MAX_CHUNKS];",
            "shared float wexp[ATTN_MAX_CHUNKS];",
        ],
    );
}

/// The flash partial kernels accumulate a head in shared memory sized by the recorder's limit.
#[test]
fn attn_flash_head_bound_matches_host() {
    for (name, src) in [
        (
            "attn_flash.comp",
            include_str!("../../../shaders/attn_flash.comp"),
        ),
        (
            "attn_flash_partial.comp",
            include_str!("../../../shaders/attn_flash_partial.comp"),
        ),
    ] {
        sized_by_the_generated_limit(
            name,
            src,
            "ATTN_FLASH_MAX_HD",
            &["shared float Os[BM * ATTN_FLASH_MAX_HD];"],
        );
    }
}

/// `attn_flash_own.comp`'s `HD_TILE` is the hd<=128 default cap and the hd=256 build define:
/// the source's default is the host's `ATTN_FLASH_MAX_HD` (128), the `hd256` build is the
/// BM=16 variant at `ATTN_FLASH_HD256_MAX_HD` (256), and the hd256 tile's shared memory is the
/// accumulator-O build's 588 B a row at `BM=16`. Raise either host bound without the shader's
/// and the builds drift: their `HD`/fragment arrays no longer match the dims the recorder admits.
#[test]
fn attn_flash_own_hd256_bound_matches_host() {
    let src = include_str!("../../../shaders/attn_flash_own.comp");
    assert_eq!(
        glsl_define_u32(src, "HD_TILE") as usize,
        crate::recorder::ATTN_FLASH_MAX_HD
    );
    assert_eq!(crate::recorder::ATTN_FLASH_MAX_HD, 128);
    assert_eq!(crate::recorder::ATTN_FLASH_HD256_MAX_HD, 256);
    assert!(src.contains("const uint HD_K = HD_K_TILE;"));
    assert!(src.contains("const uint HD_V = HD_V_TILE;"));
    assert!(src.contains("const uint V_STRIDE = V_STRIDE_TILE;"));
    assert!(src.contains("#define HD_K_TILE HD_TILE"));
    assert!(src.contains("#define HD_V_TILE HD_TILE"));
    assert!(src.contains("#define V_STRIDE_TILE HD_V_TILE"));
    assert!(src.contains("#define WARPS_N_TILE 2"));
    // The `attn_flash_own_bm16_hd256` build is `-DBM_TILE=16` at the hd256 cap.
    let build = include_str!("../../../build/shaders/attn.rs");
    let entry = build
        .split("\"attn_flash_own_bm16_hd256\"")
        .nth(1)
        .expect("attn_flash_own_bm16_hd256 is not in build/shaders/attn.rs");
    let entry = &entry[..entry.find("),").expect("unterminated build entry")];
    assert!(entry.contains("\"-DBM_TILE=16\""), "{entry}");
    let hd_arg = entry
        .split("\"-DHD_TILE=")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("the hd256 build no longer sets -DHD_TILE");
    assert_eq!(
        hd_arg
            .trim_end_matches('u')
            .parse::<usize>()
            .expect("a numeric -DHD_TILE"),
        crate::recorder::ATTN_FLASH_HD256_MAX_HD
    );
    assert_eq!(
        crate::recorder::flash_hd256_tile_shared_bytes(),
        16 * crate::FLASH_OWN_SHARED_PER_ROW
    );
    assert_eq!(
        crate::recorder::FLASH_HD256_BM,
        crate::recorder::flash_hd256_tile_shared_bytes() / crate::FLASH_OWN_SHARED_PER_ROW
    );
    // Recompute the hd=256 BM=16 tile's shared bytes from the shader's own declarations:
    // Ss[BM*BN] f32 + Ps[BM*BN] f16 + Oscr[WARPS_M*WARPS_N*256] f32 + mrow/lrow/corr[BM] f32 +
    // Vt[WARPS_M*WARPS_N*256] f16, with WARPS_M = BM/16 and WARPS_N = 2.
    for decl in [
        "shared float Ss[BM * BN];",
        "shared float16_t Ps[BM * BN];",
        "shared float Oscr[WARPS_M * WARPS_N * 256u];",
        "shared float mrow[BM];",
        "shared float lrow[BM];",
        "shared float corr[BM];",
        "shared float16_t Vt[WARPS_M * WARPS_N * 256u];",
        "const uint WARPS_M = BM_TILE / 16u;",
        "const uint WARPS_N = uint(WARPS_N_TILE);",
    ] {
        assert!(src.contains(decl), "attn_flash_own.comp lacks `{decl}`");
    }
    // Also verify the 576/512 MLA flash build's defines and shared memory constant (BM=16,
    // WARPS_N=4 -> 12,480 B).
    let mla_entry = build
        .split("\"attn_flash_own_bm16_hd576_512\"")
        .nth(1)
        .expect("attn_flash_own_bm16_hd576_512 is not in build/shaders/attn.rs");
    let mla_entry = &mla_entry[..mla_entry.find("),").expect("unterminated build entry")];
    for flag in [
        "\"-DBM_TILE=16\"",
        "\"-DHD_K_TILE=576u\"",
        "\"-DHD_V_TILE=512u\"",
        "\"-DV_STRIDE_TILE=576u\"",
        "\"-DWARPS_N_TILE=4\"",
    ] {
        assert!(mla_entry.contains(flag), "{mla_entry}");
    }
    let mla_shared = 16 * 64 * 4 + 16 * 64 * 2 + 4 * 256 * 4 + 3 * 16 * 4 + 4 * 256 * 2;
    assert_eq!(crate::recorder::MLA_FLASH_SHARED_BYTES, mla_shared);
    assert!(
        build.contains("\"attn_flash_own_bm16_hd576_512_hfold\"")
            && build.contains("\"-DHEAD_FOLD\""),
        "attn_flash_own_bm16_hd576_512_hfold is not in build/shaders/attn.rs"
    );
    // Non-coopmat 576/512 MLA flash build (BM=16, Q_ONCE off -> QS_PITCH=9, SM_T=16 -> 15,936 B).
    let mla_nc_shared = (16 * 9 + 64 * 16) * 8 + (16 * 68 + 2 * 16 * 16 + 3 * 16) * 4;
    assert_eq!(crate::kernels::MLA_NC_FA_SHARED_BYTES, mla_nc_shared);
    assert!(
        mla_nc_shared <= 32 * 1024,
        "mla nc_fa tile takes {mla_nc_shared} B"
    );
    let bm = crate::recorder::FLASH_HD256_BM;
    let bn = 64u32;
    let subgroups = (bm / 16) * 2;
    let bytes = bm * bn * 4 + bm * bn * 2 + subgroups * 256 * 4 + bm * 3 * 4 + subgroups * 256 * 2;
    assert_eq!(bytes, crate::recorder::flash_hd256_tile_shared_bytes());
    assert!(bytes <= 32 * 1024, "hd256 tile takes {bytes} B");
}

/// `attn_kv.comp` stages the query and owns its output dims through `ATTN_KV_MAX_HD`.
#[test]
fn attn_kv_bound_matches_host() {
    sized_by_the_generated_limit(
        "attn_kv.comp",
        include_str!("../../../shaders/attn_kv.comp"),
        "ATTN_KV_MAX_HD",
        &[
            "shared float q_sh[ATTN_KV_MAX_HD];",
            "#define ATTN_KV_ACC (ATTN_KV_MAX_HD / 64)",
            "float acc[ATTN_KV_ACC];",
            "#define P_SG_DEFAULT 32",
            "#define P_WARPS_DEFAULT 2",
            "#include \"params.glsl\"",
        ],
    );
}

/// `qk_norm_rope.comp` and `qk_norm_rope_interleaved.comp` stage a head in a shared array sized
/// by the host's limit.
#[test]
fn qk_norm_rope_bound_matches_host() {
    for (name, src) in [
        (
            "qk_norm_rope.comp",
            include_str!("../../../shaders/qk_norm_rope.comp"),
        ),
        (
            "qk_norm_rope_interleaved.comp",
            include_str!("../../../shaders/qk_norm_rope_interleaved.comp"),
        ),
    ] {
        sized_by_the_generated_limit(
            name,
            src,
            "QK_NORM_ROPE_MAX_HD",
            &["shared float xs[QK_NORM_ROPE_MAX_HD];"],
        );
    }
}

/// Every DeltaNet kernel that holds a key head in shared memory sizes it by `DN_MAX_KD`, and
/// the chunked-split prep pass steps the head by `DN_PREP_KSTEP`; the host refusals in the
/// `Op::DeltaNet` arm are only as good as these two.
#[test]
fn deltanet_bounds_match_host() {
    for (name, src, decl) in [
        (
            "deltanet.comp",
            include_str!("../../../shaders/deltanet.comp"),
            "shared float ss[DN_MAX_KD * COL_BLOCK];",
        ),
        (
            "deltanet_strided.comp",
            include_str!("../../../shaders/deltanet_strided.comp"),
            "shared float ss[DN_MAX_KD * COL_BLOCK];",
        ),
        (
            "deltanet_scan.comp",
            include_str!("../../../shaders/deltanet_scan.comp"),
            "shared float ss[DN_MAX_KD * COLS];",
        ),
        (
            "deltanet_chunked.comp",
            include_str!("../../../shaders/deltanet_chunked.comp"),
            "shared float kn[C * DN_MAX_KD];",
        ),
        (
            "deltanet_prep.comp",
            include_str!("../../../shaders/deltanet_prep.comp"),
            "shared float kn[C * DN_MAX_KD];",
        ),
    ] {
        sized_by_the_generated_limit(name, src, "DN_MAX_KD", &[decl]);
    }
    let prep = include_str!("../../../shaders/deltanet_prep.comp");
    assert_eq!(
        glsl_define_u32(prep, "DN_PREP_KSTEP") as usize,
        DN_PREP_KSTEP,
        "deltanet_prep.comp's coopmat K step drifted from the host guard"
    );
    assert!(
        prep.contains("kf += DN_PREP_KSTEP"),
        "deltanet_prep.comp no longer steps the key head by DN_PREP_KSTEP"
    );
}

/// `deltanet_seq.ncol` reports `DN_SEQ_NCOL`, which the host divides `head_v` by for the grid
/// and requires to divide it; the shader's own `NCOL` must be the same number.
#[test]
fn deltanet_seq_ncol_matches_host() {
    let src = include_str!("../../../shaders/deltanet_seq.comp");
    assert_eq!(
        glsl_define_u32(src, "NCOL") as usize,
        crate::recorder::DN_SEQ_NCOL,
        "deltanet_seq.comp's NCOL drifted from the host's DN_SEQ_NCOL"
    );
}

/// `DN_DECODE_NCOL` is the column block the host divides `head_v` by for `deltanet_decode`'s
/// grid; `deltanet_decode.comp`'s own `NCOL` must match it.
#[test]
fn deltanet_decode_ncol_matches_host() {
    let src = include_str!("../../../shaders/deltanet_decode.comp");
    assert_eq!(
        glsl_define_u32(src, "NCOL") as usize,
        crate::recorder::DN_DECODE_NCOL,
        "deltanet_decode.comp's NCOL drifted from the host's DN_DECODE_NCOL"
    );
}

/// `attn_decode.wg` and `attn_decode.dsw` report `kernels::ATTN_DECODE_WG` (the standard builds'
/// default `P_WG_X = 64`; `-DG4_ROWSPLIT` specializes at `KernelParams::multi(32, 4)` = 128) and
/// `kernels::ATTN_DECODE_DSW`: `attn_decode.comp` parameterizes its workgroup via `params.glsl`
/// with `P_SG_DEFAULT = ATTN_DECODE_DSW` and `P_WG_X = P_SG * P_WARPS` defaulting to
/// `ATTN_DECODE_WG`, its `P_SG == ATTN_DECODE_DSW` path spreads every key's dot over `DSW` lanes
/// (checked in the hd 128 build's one vec4 per lane per key, the hd 256/512 builds' `DSW`-strided
/// vec4s, and the hd 256/512 query load), its `P_SG == 64` and narrow `P_SG` paths handle the other
/// subgroup widths, and every reduction stays a plain `subgroupAdd` (never clustered).
#[test]
fn attn_decode_shape_matches_host() {
    let src = include_str!("../../../shaders/attn_decode.comp");
    let wg = crate::kernels::ATTN_DECODE_WG;
    let dsw = crate::kernels::ATTN_DECODE_DSW;
    assert!(
        src.contains("#include \"params.glsl\""),
        "attn_decode.comp no longer parameterizes its workgroup via params.glsl"
    );
    let p_sg_default = glsl_define_u32(src, "P_SG_DEFAULT");
    let p_warps_default = glsl_define_u32(src, "P_WARPS_DEFAULT");
    assert_eq!(
        p_sg_default, dsw,
        "attn_decode.comp's P_SG_DEFAULT drifted from ATTN_DECODE_DSW"
    );
    assert_eq!(
        p_sg_default * p_warps_default,
        wg,
        "attn_decode.comp's default workgroup size drifted from ATTN_DECODE_WG"
    );
    for decl in [
        "const uint WG_X = P_SG * P_WARPS;",
        "shared float red[GQA_G * WG_X];",
        &format!("if (P_SG == {dsw}u)"),
        "else if (P_SG == 64u)",
        "r += P_SG",
    ] {
        assert!(
            src.contains(decl),
            "attn_decode.comp lacks `{decl}` for its parameterized subgroup/workgroup shape"
        );
    }
    for form in [
        format!("kvh * {dsw}u + lane"),
        format!("attn_kread4(jr0 + kh + {dsw}u)"),
        format!("q4[qbase + lane + {dsw}u * i]"),
    ] {
        assert!(
            src.contains(&form),
            "attn_decode.comp no longer spreads one key over ATTN_DECODE_DSW lanes: no `{form}`"
        );
    }
    assert!(
        !src.contains("subgroupClusteredAdd("),
        "attn_decode.comp reduces a key's dot over a cluster narrower than the subgroup"
    );
    for hd in [64, 128, 256, 512] {
        let (name, spv) = crate::kernels::attn_decode_kernel(hd, false, false, 1, false, false)
            .unwrap_or_else(|| panic!("missing attn_decode build for hd={hd}"));
        assert_eq!(
            crate::spirv::local_size(spv),
            Some([wg, 1, 1]),
            "{name} default WorkgroupSize drifted from ATTN_DECODE_WG"
        );
        for sg in [8u32, 16, 32, 64] {
            let params = crate::spec::KernelParams::multi(sg, wg / sg);
            let constants = crate::spec::Shape::Params(params).constants(spv);
            crate::spec::check_constants_supplied(spv, &constants).unwrap();
            assert_eq!(
                crate::spirv::local_size_with(spv, &constants),
                Some([wg, 1, 1]),
                "{name} specialized at sg={sg} drifted from ATTN_DECODE_WG"
            );
        }
    }
    for dynac in [false, true] {
        let (name, spv) = crate::kernels::attn_decode_kernel(128, false, dynac, 4, false, true)
            .expect("missing attn_decode_g4_rowsplit build");
        let params = crate::spec::KernelParams::multi(32, 4);
        let constants = crate::spec::Shape::Params(params).constants(spv);
        crate::spec::check_constants_supplied(spv, &constants).unwrap();
        assert_eq!(
            crate::spirv::local_size_with(spv, &constants),
            Some([128, 1, 1]),
            "{name} specialized at 4x32 drifted from 128"
        );
    }
}

/// `sample_topk.comp` gathers candidates into `shared float gval[KMAX]`, sized by the limit the
/// recorder and the `Op::Sample` guard admit `top_k` up to.
#[test]
fn sample_kmax_matches_host() {
    sized_by_the_generated_limit(
        "sample_topk.comp",
        include_str!("../../../shaders/sample_topk.comp"),
        "SAMPLE_KMAX",
        &["#define KMAX SAMPLE_KMAX", "shared float gval[KMAX];"],
    );
}

/// The recorder limits no shader is built with: each is what these declarations hold.
#[test]
fn host_only_head_and_thread_limits_match_their_shaders() {
    use crate::recorder::{ATTN_MROWS_MAX_HD, ATTN_SPLIT_MAX_HD, F32_MO_MAX_TPO_LOG2};
    // The split pass stages a head as vec4 slots, one a lane over its subgroup.
    let lanes = crate::kernels::ATTN_DECODE_DSW as usize;
    let slots = ATTN_SPLIT_MAX_HD / (4 * lanes);
    let split = include_str!("../../../shaders/attn_partial.comp");
    let mrows = include_str!("../../../shaders/attn_partial_mrows.comp");
    let f32_mo = include_str!("../../../shaders/native_gemv_f32_mo.comp");
    let threads = 1usize << F32_MO_MAX_TPO_LOG2;
    for (name, src, want) in [
        ("attn_partial.comp", split, format!("vec4 qreg[{slots}];")),
        (
            "attn_partial.comp",
            split,
            format!("for (uint i = 0u; i < {slots}u; i++) {{"),
        ),
        (
            "attn_partial_mrows.comp",
            mrows,
            format!("#if HD_MAX != 128 && HD_MAX != {ATTN_MROWS_MAX_HD}"),
        ),
        (
            "native_gemv_f32_mo.comp",
            f32_mo,
            format!("shared float red[{threads}];"),
        ),
        (
            "native_gemv_f32_mo.comp",
            f32_mo,
            format!("layout(local_size_x = {threads},"),
        ),
    ] {
        assert!(src.contains(&want), "{name} no longer has `{want}`");
    }
}
