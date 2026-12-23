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

/// `MLA_MAX_KEY_LEN` / `MLA_MAX_KV_LORA_RANK` are the host's copy of `mla.comp`'s shared-array
/// sizes, and nothing in the toolchain ties the two together — the shader could be re-sized
/// and the `Op::Mla` guard would go on enforcing the old number (rejecting work the kernel now
/// fits, or, the dangerous direction, admitting dims that overrun `sq`/`sv`). Read the numbers
/// back out of the shader text and compare, and check the arrays are still declared THROUGH the
/// defines rather than with bare literals that this test could not see.
#[test]
fn mla_shader_bounds_match_host() {
    let src = include_str!("../../../shaders/mla.comp");
    assert_eq!(
        glsl_define_u32(src, "MLA_MAX_KEY_LEN"),
        MLA_MAX_KEY_LEN,
        "mla.comp's sq[] capacity drifted from the host guard"
    );
    assert_eq!(
        glsl_define_u32(src, "MLA_MAX_KV_LORA_RANK"),
        MLA_MAX_KV_LORA_RANK,
        "mla.comp's sv[] capacity drifted from the host guard"
    );
    assert!(
        src.contains("shared float sq[MLA_MAX_KEY_LEN];"),
        "mla.comp's sq[] is no longer sized by MLA_MAX_KEY_LEN"
    );
    assert!(
        src.contains("shared float sv[MLA_MAX_KV_LORA_RANK];"),
        "mla.comp's sv[] is no longer sized by MLA_MAX_KV_LORA_RANK"
    );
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

/// Same drift guard, one axis over: the `-DMLA_SG` builds size their cross-subgroup scratch as
/// `128 / MLA_SG_WIDTH` and sum exactly that many slots, while the HOST is what actually pins
/// the pipeline's `requiredSubgroupSize` (`kernels::MLA_SG_WIDTH`, passed to `kernel_sg` by
/// `Recorder::mla`). Let the two drift apart and every score comes out summed over the wrong
/// number of subgroups — a wrong number, not a crash, and every shape check still passes.
#[test]
fn mla_sg_width_matches_host() {
    let src = include_str!("../../../shaders/mla.comp");
    assert_eq!(
        glsl_define_u32(src, "MLA_SG_WIDTH"),
        crate::kernels::MLA_SG_WIDTH,
        "mla.comp's MLA_SG_WIDTH drifted from the width Recorder::mla pins"
    );
    assert!(
        src.contains("shared float sgred[2 * MLA_SG_KB * MLA_NSG];")
            && src.contains("#define MLA_NSG (128 / MLA_SG_WIDTH)"),
        "mla.comp's sgred[] is no longer sized through MLA_SG_WIDTH"
    );
}

/// The partial kernels' score arrays are sized by a define the host copies; read both back
/// out of their sources (the rows-batched build's from its define in `build/shaders/attn.rs`).
#[test]
fn attn_partial_chunk_bound_matches_host() {
    let src = include_str!("../../../shaders/attn_partial.comp");
    assert_eq!(
        glsl_define_u32(src, "ATTN_PARTIAL_MAX_CHUNK") as usize,
        ATTN_PARTIAL_MAX_CHUNK,
        "attn_partial.comp's ATTN_PARTIAL_MAX_CHUNK drifted from the host cap"
    );
    assert!(
        src.contains("shared float sc[ATTN_PARTIAL_MAX_CHUNK];"),
        "attn_partial.comp's sc[] is no longer sized by ATTN_PARTIAL_MAX_CHUNK"
    );
    assert!(
        include_str!("../../../build/shaders/attn.rs")
            .contains(&format!("\"-DSC_MAX={ATTN_MROWS_CHUNK}u\"")),
        "attn_partial_mrows_c256's SC_MAX drifted from ATTN_MROWS_CHUNK"
    );
}

/// `attn_kv.comp` stages the query and owns its output dims through `ATTN_KV_MAX_HD`,
/// which the host bound of the same name must match.
#[test]
fn attn_kv_bound_matches_host() {
    let src = include_str!("../../../shaders/attn_kv.comp");
    assert_eq!(
        glsl_define_u32(src, "ATTN_KV_MAX_HD") as usize,
        ATTN_KV_MAX_HD,
        "attn_kv.comp's head bound drifted from the host guard"
    );
    for sized in [
        "shared float q_sh[ATTN_KV_MAX_HD];",
        "#define ATTN_KV_ACC (ATTN_KV_MAX_HD / 64)",
        "float acc[ATTN_KV_ACC];",
        "layout(local_size_x = 64,",
    ] {
        assert!(
            src.contains(sized),
            "attn_kv.comp no longer has `{sized}`, which the bound relies on"
        );
    }
}

/// `qk_norm_rope.comp` and `qk_norm_rope_interleaved.comp` stage a head in a shared array the
/// host bound `QK_NORM_ROPE_MAX_HD` must match; see `mla_shader_bounds_match_host`.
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
        assert_eq!(
            glsl_define_u32(src, "QK_NORM_ROPE_MAX_HD"),
            QK_NORM_ROPE_MAX_HD,
            "{name}'s xs[] capacity drifted from the host guard"
        );
        assert!(
            src.contains("shared float xs[QK_NORM_ROPE_MAX_HD];"),
            "{name}'s xs[] is no longer sized by QK_NORM_ROPE_MAX_HD"
        );
    }
}

/// Every DeltaNet kernel that holds a key head in shared memory sizes it by `DN_MAX_KD`, and
/// the chunked-split prep pass steps the head by `DN_PREP_KSTEP`; the host refusals in the
/// `Op::DeltaNet` arm are only as good as these two mirrors.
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
        assert_eq!(
            glsl_define_u32(src, "DN_MAX_KD") as usize,
            DN_MAX_KD,
            "{name}'s key-head capacity drifted from the host guard"
        );
        assert!(
            src.contains(decl),
            "{name}'s shared key-head buffer is no longer sized by DN_MAX_KD"
        );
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

/// `attn_decode.wg` and `attn_decode.dsw` report `kernels::ATTN_DECODE_WG` and
/// `kernels::ATTN_DECODE_DSW`: the shader's workgroup must be that size, and every key's dot must
/// be spread over that many lanes and reduced across the whole subgroup (a plain
/// `subgroupAdd`), not a narrower cluster. The lane stride is checked in the two key-read
/// forms (the hd 128 build's one vec4 per lane per key, and the hd 256/512 builds'
/// `DSW`-strided vec4s) and in the hd 256/512 query load.
#[test]
fn attn_decode_shape_matches_host() {
    let src = include_str!("../../../shaders/attn_decode.comp");
    let wg = crate::kernels::ATTN_DECODE_WG;
    assert!(
        src.contains(&format!("layout(local_size_x = {wg}, ")),
        "attn_decode.comp's workgroup size drifted from ATTN_DECODE_WG"
    );
    let dsw = crate::kernels::ATTN_DECODE_DSW;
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
}

/// `sample_topk.comp` gathers candidates into `shared float gval[KMAX]`; the `Op::Sample` guard
/// admits up to `kernels::SAMPLE_KMAX`.
#[test]
fn sample_kmax_matches_host() {
    let src = include_str!("../../../shaders/sample_topk.comp");
    assert_eq!(
        glsl_define_u32(src, "KMAX") as usize,
        crate::kernels::SAMPLE_KMAX,
        "sample_topk.comp's KMAX drifted from SAMPLE_KMAX"
    );
    assert!(
        src.contains("shared float gval[KMAX];"),
        "sample_topk.comp's gval[] is no longer sized by KMAX"
    );
}
