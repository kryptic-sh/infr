mod accessors;
mod codegen;
mod glslc;
mod shaders;

use glslc::{Build, compile_shaders, glslc_path};
use std::path::PathBuf;

/// Compile GLSL compute shaders (which need features WGSL/naga can't express, e.g.
/// cooperative matrix) to SPIR-V via `glslc` at build time. Output to OUT_DIR.
fn main() {
    if std::env::var_os("CARGO_CFG_TARGET_OS").as_deref() == Some(std::ffi::OsStr::new("macos")) {
        return;
    }
    println!("cargo:rerun-if-changed=shaders");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    codegen::gen_grids(&out);
    codegen::gen_rope_limits(&out);
    codegen::gen_shared_limits(&out);
    let tagged = with_streamed_twins(with_twins(&shaders::builds()));
    let builds: Vec<Build> = tagged.iter().map(|(_, b)| b.clone()).collect();
    // `include_bytes!` takes `OUT_DIR` as text, so a build whose path is not text cannot work.
    let out_text = out.to_str().expect("OUT_DIR is not UTF-8");
    accessors::gen_accessors(out_text, &builds);
    let glslc = glslc_path();
    // The compiler the kernel-to-precision test preprocesses with (`glslc -E`), test-only.
    println!("cargo:rustc-env=INFR_TEST_GLSLC={}", glslc.display());
    // The compiled SPIR-V directory and `built_stems.rs`, for the `spirv-val` integration test.
    println!("cargo:rustc-env=INFR_TEST_SPV_DIR={out_text}");
    if let Err(msg) = compile_shaders(&glslc, &out, &builds) {
        // `cargo::error` prints each line once as `error: infr-vulkan@…: <line>` and fails the
        // build when the script returns. Exiting non-zero instead would make cargo also dump the
        // script's stdout, printing the whole message a second time.
        for line in msg.lines() {
            println!("cargo::error={line}");
        }
        return;
    }
    codegen::gen_fingerprint(&out, &builds);
    codegen::gen_built_stems(&out, &tagged);
    codegen::gen_gemm_map(&out, &builds);
}

/// The base builds, each followed by the twins its source and defines call for.
fn with_twins(builds: &[(&'static str, shaders::Entry)]) -> Vec<(&'static str, Build)> {
    // Subgroup-16 twins for the bandwidth-critical decode GEMV/reduction family (Intel, see
    // caps.sg_pref): every build of these SOURCES also gets a `<stem>_sg16` variant compiled with
    // -DSG=16 (subgroup width parameterized in the shader — shared-array sizing and lane strides
    // derive from SG; subgroup ops are width-agnostic). The base builds take no -DSG: the shader
    // defaults SG to 32 and it only folds into constants, so they are the plain SG=32 kernels.
    // Selected at kernel-cache time by `caps.sg_pref == 16` (Intel); never created elsewhere.
    const SG16_SOURCES: &[&str] = &[
        "native_gemv_id_multi_sg",
        "native_mmv_id_multi",
        "native_mmv_mw",
    ];
    builds
        .iter()
        .flat_map(|&(family, (src_stem, dst_stem, defines))| {
            let base = (
                src_stem.to_string(),
                dst_stem.to_string(),
                defines.iter().map(|d| d.to_string()).collect::<Vec<_>>(),
            );
            let mut out = vec![(family, base.clone())];
            // Packed-metadata Q4_K / Q5_K twin of every `native_mmv_mrow` layout (`-DQ4K_PACKED_META`):
            // one aligned 16-byte header load per sub-block instead of the byte/half loads of d,
            // dmin and the twelve packed scale bytes. Same dots, same lane layout — the scalar build
            // stays beside it for an exact A/B across two-output, four-output, `_m16`, and
            // `FUSE_QUANT` builds alike.
            let f = &base.2;
            if base.0 == "native_mmv_mrow" && f.iter().any(|d| d == "-DFMT_Q4K" || d == "-DFMT_Q5K")
            {
                let mut meta = base.2.clone();
                meta.push("-DQ4K_PACKED_META".to_string());
                out.push((
                    family,
                    (base.0.clone(), format!("{}_packed_meta", base.1), meta),
                ));
            }
            // gfx12 twin of every int8 coopmat GEMM build (`-DI8CM_GFX12`): the same kernel
            // reading its accumulator elements through the gfx12 (RDNA4) fragment layout instead
            // of the RDNA3 one. The layout is the hardware's, so the backend picks the build the
            // init-time probe recognised (`caps::I8cmLayout`); the define only swaps the
            // `FRAG_ROW` macro, so the default build stays byte-identical. Every residual twin
            // added below is cloned too (`<stem>_res` -> `<stem>_res_gfx12`).
            if src_stem == "native_gemm_i8cm_kq"
                && !base
                    .2
                    .iter()
                    .any(|d| d == "-DUSE_RES" || d == "-DEXPERT_GRID")
            {
                let mut res = base.2.clone();
                res.push("-DUSE_RES".to_string());
                out.push((family, (base.0.clone(), format!("{}_res", base.1), res)));
            }
            if matches!(src_stem, "native_gemm_i8cm_q8_0" | "native_gemm_i8cm_kq") {
                let twins: Vec<_> = out
                    .iter()
                    .filter(|(_, (_, dst, defines))| {
                        !dst.ends_with("_gfx12") && !defines.iter().any(|d| d == "-DUSE_CM2")
                    })
                    .map(|(family, (src, dst, defines))| {
                        let mut gfx12 = defines.clone();
                        gfx12.push("-DI8CM_GFX12".to_string());
                        (*family, (src.clone(), format!("{dst}_gfx12"), gfx12))
                    })
                    .collect();
                out.extend(twins);
            }
            // Fresh-accumulator twin of the coopmat f16 GEMMs float, K-quant, Q2_0 and PQ2_0
            // weights take (`-DFRESH_ACC`, suffix `_fa`, picked by `gemm.coopmat_fresh_acc`
            // through `native_gemm_fresh_acc_name` / the f16 projection `_fa` getters): each BK
            // k-tile accumulates from zero and is added into the running accumulators in f32. The
            // default builds stay byte-identical. `_cm8` and `_bf16cm` (opt-in tiles) get none.
            const FRESH_ACC_FORMATS: &[&str] = &[
                "-DFMT_F16",
                "-DFMT_BF16",
                "-DFMT_Q2K",
                "-DFMT_Q3K",
                "-DFMT_Q4K",
                "-DFMT_Q5K",
                "-DFMT_Q6K",
                // PQ2_0 / PQ1_0 / PTQ1_0 builds name these too, with their QK overrides.
                "-DFMT_Q2_0",
                "-DFMT_Q1_0",
                "-DFMT_TQ1_0",
            ];
            let fresh_acc = match src_stem {
                "native_gemm_f16" => !f.iter().any(|d| d == "-DUSE_CM2"),
                "native_gemm_warp_f16" => !f.iter().any(|d| d == "-DUSE_CM2" || d == "-DCM8"),
                "native_gemm_warp" => {
                    f.iter().any(|d| FRESH_ACC_FORMATS.contains(&d.as_str()))
                        && !f.iter().any(|d| d == "-DBF16CM" || d == "-DCM_M=8")
                }
                _ => false,
            };
            if fresh_acc {
                let mut fa = base.2.clone();
                fa.push("-DFRESH_ACC".to_string());
                out.push((family, (base.0.clone(), format!("{}_fa", base.1), fa)));
            }
            // Softcap-epilogue twin (`-DSOFTCAP`, suffix `_softcap`) of the plain BM=64 A_GLOBAL
            // n128 warp tile (and its `_fa` twin; the `_srow` block below clones these too): the
            // fused `Linear(dst) → Softcap(dst)` epilogue (`native_gemm_warp_*_n128_ag_softcap`),
            // which is the LM-head prefill route of the final-logit-softcap models. The BM=16/32
            // row tiles, `_direct`, split-K and the other tile families keep the split op; the
            // opt-in ternary formats (Q2_0/PQ2_0) keep it too (their coopmat cases stay plain).
            if src_stem == "native_gemm_warp" {
                let twins: Vec<_> = out
                    .iter()
                    .filter_map(|(family, (src, dst, defines))| {
                        let has = |flag: &str| defines.iter().any(|d| d == flag);
                        if !has("-DNARROW_N")
                            || !has("-DA_GLOBAL")
                            || has("-DFMT_Q2_0")
                            || has("-DSPLIT_K")
                            || has("-DA_DIRECT")
                            || has("-DUSE_RES")
                            || has("-DSOFTCAP")
                            || has("-DBM32")
                            || has("-DBM16")
                            || has("-DNARROW_N64")
                            || has("-DCM_M=8")
                            || has("-DBF16CM")
                            || has("-DBATCHED_HEADS")
                        {
                            return None;
                        }
                        let mut sc = defines.clone();
                        sc.push("-DSOFTCAP".to_string());
                        Some((*family, (src.clone(), format!("{dst}_softcap"), sc)))
                    })
                    .collect();
                out.extend(twins);
            }
            // Row-scaled activation twin (`-DACT_SCALE`, suffix `_srow`) for the staged 64x64
            // `native_gemm` and float-weight `native_gemm_f16` / `native_gemm_warp_f16` builds
            // (including `_fa` twins, but not the opt-in `-DCM8` ones): scales activations by
            // `2^-e` in the staging loop and multiplies scaled output rows by `srow[row]` in the
            // epilogue.
            if matches!(
                src_stem,
                "native_gemm" | "native_gemm_f16" | "native_gemm_warp_f16"
            ) {
                let srow_twins: Vec<_> = out
                    .iter()
                    .filter(|(_, (_, _, defines))| {
                        !defines.iter().any(|d| d == "-DACT_SCALE" || d == "-DCM8")
                    })
                    .map(|(family, (src, dst, defines))| {
                        let mut as_defines = defines.clone();
                        as_defines.push("-DACT_SCALE".to_string());
                        (*family, (src.clone(), format!("{dst}_srow"), as_defines))
                    })
                    .collect();
                out.extend(srow_twins);
            }
            // Residual-epilogue twin (`-DUSE_RES`) of every non-split-K `native_gemm_warp` build
            // that has none yet: both the base tile and its `_fa` twin (when present) get a `_res`
            // sibling, and `_cm8`/`_bf16cm` builds keep their resident-only handling. The fused
            // Linear+Add prefill route selects it through `native_gemm_routed_name` + `_res`.
            if src_stem == "native_gemm_warp" {
                let twins: Vec<_> = out
                    .iter()
                    .filter_map(|(family, (src, dst, defines))| {
                        if defines.iter().any(|d| {
                            d == "-DUSE_RES"
                                || d == "-DSOFTCAP"
                                || d == "-DSPLIT_K"
                                || d == "-DBF16CM"
                                || d == "-DBATCHED_HEADS"
                        }) {
                            return None;
                        }
                        let mut res_defines = defines.clone();
                        res_defines.push("-DUSE_RES".to_string());
                        Some((*family, (src.clone(), format!("{dst}_res"), res_defines)))
                    })
                    .collect();
                out.extend(twins);
                // Row-scaled activation twin (`-DACT_SCALE`, suffix `_srow`) of every
                // `native_gemm_warp` build except opt-in `_direct`/`_cm8`/`_bf16cm` and pre-cast
                // `A_GLOBAL` split-K (`*_sk_ag`, whose `store_f16_row` already scales A and whose
                // `splitk_reduce_srow` undoes the scale). Covers both pre-cast `A_GLOBAL` epilogue
                // scaling and staged A-scaling + epilogue (or staged `SPLIT_K` A-scaling).
                let srow_twins: Vec<_> = out
                    .iter()
                    .filter_map(|(family, (src, dst, defines))| {
                        let has = |flag: &str| defines.iter().any(|d| d == flag);
                        if has("-DACT_SCALE")
                            || has("-DA_DIRECT")
                            || has("-DCM_M=8")
                            || has("-DBF16CM")
                            || has("-DBATCHED_HEADS")
                            || (has("-DA_GLOBAL") && has("-DSPLIT_K"))
                        {
                            return None;
                        }
                        let mut as_defines = defines.clone();
                        as_defines.push("-DACT_SCALE".to_string());
                        Some((*family, (src.clone(), format!("{dst}_srow"), as_defines)))
                    })
                    .collect();
                out.extend(srow_twins);
            }
            if SG16_SOURCES.contains(&src_stem) {
                let mut sg_defines = base.2.clone();
                sg_defines.push("-DSG=16".to_string());
                out.push((
                    family,
                    (src_stem.to_string(), format!("{dst_stem}_sg16"), sg_defines),
                ));
            }
            // Residual-epilogue twin of every `native_mmv_mrow` build that has none yet: the
            // multi-row int8 GEMV adds a row's residual in-kernel (`-DUSE_RES`, see
            // native_mmv_mrow.comp), so a fused Linear+Add at any row count from 1 to 16 needs
            // the `_res` twin of the layout it picks. The explicit `_m4_res` entries in the table
            // cover the narrow tier; this gives the default, `-DOUTS4` and `_m16` tiers the same
            // twin (packed-metadata twins included, named `<layout>_res_packed_meta`).
            if src_stem == "native_mmv_mrow" {
                let twins: Vec<_> = out
                    .iter()
                    .filter_map(|(family, (src, dst, defines))| {
                        if defines
                            .iter()
                            .any(|d| d == "-DUSE_RES" || d == "-DFUSE_QUANT" || d == "-DROW_TILES")
                            || defines.iter().any(|d| d.contains("MMV_MROW_M4_ROWS"))
                        {
                            return None;
                        }
                        let mut res_defines = defines.clone();
                        res_defines.push("-DUSE_RES".to_string());
                        let res_dst = if let Some(base_name) = dst.strip_suffix("_packed_meta") {
                            format!("{base_name}_res_packed_meta")
                        } else {
                            format!("{dst}_res")
                        };
                        Some((*family, (src.clone(), res_dst, res_defines)))
                    })
                    .collect();
                out.extend(twins);
            }
            out
        })
        .collect()
}

/// Whether a build of the source `src_stem` with `defines` is of a family that reads its weight
/// through a `-DSTREAMED` build. `native_gemm_warp`'s `_cm8` and `_bf16cm` builds answer yes and
/// get none: see [`dead_streamed_twin`].
///
/// STREAMED weight builds: the `-DSTREAMED` build reads the weight from a
/// `bufferDeviceAddress` arena pool (native_weight_addr.glsl) instead of a bound SSBO, lifting the
/// ~4 GiB `maxStorageBufferRange` cap one SSBO binding imposes. `wants_streamed_twin` marks the
/// families that get a STREAMED build; `mechanism_b_resident` (below) marks the ones whose
/// bound-SSBO build is dispatched as well. No path binds the weight of
/// native_gemv(_sg/_rm/_rm_v2), native_gemv_f16_anyk/native_gemv_bf16_anyk or
/// conv1d_silu(_par)/e2b_gate as an SSBO (`Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate`
/// resolve the weight's own BDA address and dispatch the STREAMED build), so they are not on the
/// resident whitelist. For every family off that whitelist STREAMED is the SOLE weight build: no
/// bound-SSBO "resident" build is emitted. The families with a live resident build are the
/// mechanism-(b) ones, which is why the whitelist is named for that. The list below enumerates
/// which families qualify for a STREAMED build at all:
///   * native_gemv / native_gemv_mrow / native_gemv_sg / native_gemv_rm / native_gemv_rm_v2 —
///     decode/small-m GEMV family (any-m rows loop, spec-decode multi-row, subgroup-reduce
///     projection band, multi-output-row, and its experimental variants). Both plain and
///     -DUSE_RES builds get a twin: production DOES dispatch fused-residual GEMVs on resident
///     weights (the decode Linear+Add fusion — the recorder's `linear_add_native`), and
///     every weight path, residual or not, needs a STREAMED build
///     (`native_gemv_mrow` itself has no `-DUSE_RES` build — the multi-row spec-decode path
///     never fuses a residual — so the guard is a no-op there). The STREAMED arm only reroutes
///     the weight-word chokepoint (NW), which is independent of the USE_RES residual-buffer
///     binding shuffle — see native_gemv.comp's binding layout (WB dropped under STREAMED; RB2/YB
///     shift is driven purely by USE_RES, unaffected by STREAMED).
///   * native_gemm / native_gemm_warp — the prefill coopmat-dequant GEMM family (base 64×64 and
///     the 8-warp warptile: wide/NARROW_N/A_GLOBAL/SPLIT_K/BM* × every quant format, plus the
///     opt-in -DBF16CM / `_cm8` (-DCM_M=8) coopmat variants and the -DFMT_F16 split-K build). A
///     streamed dense prefill Linear routes through the SAME tile the resident path picks, just
///     arena-addressed (the adapter's `quant_linear`). BF16CM, CM_M=8 and FMT_F16 are included,
///     opt-in or float-upload as they are, because none of them changes the weight-READ source:
///     BF16CM/CM_M only retype/resize the coopmat A/B fragment (CMTYPE / CM_M/CM_N), and
///     FMT_F16's dq/dqblk (native_decode.glsl) route through the exact same ru16->rb->NW()
///     chokepoint every other format uses, so all of them compile a working STREAMED build off
///     the shader's STREAMED arm. This function names every native_gemm / native_gemm_warp
///     variant; [`dead_streamed_twin`] then drops the twins nothing dispatches.
fn wants_streamed_twin(src_stem: &str, defines: &[String]) -> bool {
    match src_stem {
        "native_gemv" => true,
        "native_gemm" => true,
        "native_gemm_warp" => !defines.iter().any(|d| d == "-DBATCHED_HEADS"),
        "native_gemv_mrow" | "native_gemv_sg" | "native_gemv_rm" | "native_gemv_rm_v2" => true,
        // Token-embedding gather (Op::EmbedGather): reads the GGUF table via the shared NW()
        // chokepoint, same as native_gemv. Every format variant gets a twin.
        "embed_gather" => true,
        // The transposed `sc_embT` build (`Backend::build_sc_embt`): reads the resident table
        // through the same NW() chokepoint, so every format variant takes the STREAMED build.
        "embed_transpose" => true,
        // The int8 dp4a GEMV family. Same additive reasoning as the dequant GEMVs above
        // (including -DUSE_RES: production dispatches fused-residual int8 GEMVs on resident
        // weights too — the recorder's `linear_add_mmv`/`linear_mmv_mrow`); these carry their own
        // decode (not native_decode.glsl's), so each declares the `NW(i)` chokepoint locally —
        // see native_mmv.comp.
        "native_mmv" | "native_mmv_mrow" | "native_mmv_mw" => true,
        // `native_gemm_mmq_wide` is natively BDA-only (no bound-SSBO or `-DSTREAMED` toggle)
        // and dispatched through `kernels::native_gemm_mmq_wide_spv`, not `native_gemm_map.rs`.
        "native_gemm_mmq_wide" => false,
        // The tiled dp4a expert-GEMM family (base + every EXPERT_GRID tile variant). The
        // `-DPAGED` builds already read the arena by device address (LUT/slot form) and never
        // get a `_streamed` twin — STREAMED is the LUT-less resident form of the same read.
        stem if stem.starts_with("native_gemm_mmq_") => !defines.iter().any(|d| d == "-DPAGED"),
        // The id-indexed resident expert family. STREAMED repurposes `stride` as the
        // per-expert BYTE stride applied on the 64-bit pointer (ids picks the expert, no
        // LUT), killing the u32 element-space multiply's overflow reach; same PAGED
        // exclusion.
        "native_gemv_id"
        | "native_gemv_id_multi"
        | "native_gemv_id_multi_sg"
        | "native_mmv_id_q4_k" => !defines.iter().any(|d| d == "-DPAGED"),
        // The float-weight resident family: the dedicated f16/bf16 linear GEMVs (typed
        // buffer_reference reads — see native_gemv_f16_anyk.comp's STREAMED doc), the
        // mrow/vec4-tiled `native_gemv_f32` family, and the non-coopmat fma prefill GEMM.
        // native_gemv_f16_anyk_res IS the fused-residual f16 GEMV file, included because no path
        // binds its weight as an SSBO either.
        "native_gemv_f16_anyk"
        | "native_gemv_f16_anyk_noext"
        | "native_gemv_bf16_anyk"
        | "native_gemv_f32"
        | "native_gemv_f32_mo"
        | "native_gemv_kq_fma"
        | "native_gemv_f16_anyk_res"
        | "native_gemm_fma" => true,
        // Model-specific float-weight kernels: qwen35's SSM depthwise conv1d+SiLU (both the
        // sequential and batch-pass-1 variants — conv1d_shift never reads the weight) and
        // gemma4 E2B's per-layer fused inp_gate GEMV. Same typed buffer_reference seam as the
        // linear family above (see conv1d_silu.comp's STREAMED doc). Every variant of these
        // sources gets a twin; NOT in `mechanism_b_resident` below:
        // `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` resolve the weight's own BDA
        // address and dispatch this STREAMED build, so nothing binds it as an SSBO and a resident
        // build would be dead, as for native_gemv_f16_anyk/native_gemv_bf16_anyk above. (The
        // per-layer PROJ counterpart of the gate has no kernel, since nothing dispatches one: see
        // the base builds in `build/shaders`.)
        "conv1d_silu" | "conv1d_silu_par" | "e2b_gate" => true,
        // The coopmat f16/repacked-quant projection GEMM (prefill C=A·Wᵀ): the quant arms ride
        // along on the shared WQ() seam — see native_gemm_f16.comp's STREAMED doc.
        "native_gemm_f16" | "native_gemm_warp_f16" => true,
        // int8-coopmat Q8_0 prefill GEMM (`gemm.i8_coopmat_q8` measurement kernel, base +
        // -DROW_SCALE): the raw Q8_0 weight byte read (a local `rb()`/`NW()` chokepoint, not
        // native_decode.glsl's) gets the same inline-buffer_reference seam as native_gemm_f16 —
        // see native_gemm_i8cm_q8_0.comp's STREAMED doc. Both defines only affect the
        // ACTIVATION scale source, never the weight binding.
        "native_gemm_i8cm_q8_0" => true,
        // Load-time Q8_0->E4M3 repack (feeds the -DPREPACK fp8-coopmat GEMM's prepacked weight
        // buffer): reads the Q8_0 source via the same native_decode.glsl NW() chokepoint as
        // native_gemm_warp — see repack_q8_to_f8.comp's STREAMED doc. The E4M3 output buffer
        // (binding 1) is a derived scratch buffer the arena doesn't own, so it stays bound.
        "repack_q8_to_f8" => true,
        _ => false,
    }
}

/// Whether a twin family's resident (non-`-DSTREAMED`) build is still dispatched and so compiles.
///
/// For every twin family off this whitelist the recorder dispatches STREAMED-only
/// (weights read by 64-bit device address), so a resident (non-`-DSTREAMED`) build would be
/// dead. The STREAMED build is the SOLE weight build, emitted under the base (unsuffixed) name
/// (see the `else` arm in [`with_streamed_twins`]). `mechanism_b_resident` is the whitelist of
/// twin-family builds whose RESIDENT SPV is dispatched (bound-descriptor read), so it must
/// compile alongside the SUFFIXED streamed twin instead. Every entry is mechanism-(b): the
/// standalone mmq Q4_K/Q6_K, the int8/fp8-coopmat GEMMs, the Q8_0→E4M3 repack, and
/// native_gemm_warp's `_cm8`/`_bf16cm` coopmat tiles all bind a `BdaSub` sub-range via vkb and
/// read through the bound descriptor — their resident build IS live, which is why the whitelist
/// is named for that mechanism. native_gemv/_sg/_rm/_rm_v2,
/// native_gemv_f16_anyk/native_gemv_bf16_anyk and conv1d_silu/conv1d_silu_par/e2b_gate are not on
/// it, because nothing binds their weight as an SSBO: `linear_native_at` and its
/// `_sg`/`_rm`/`_rm_v2` siblings and `Recorder::linear_at`/`linear_bf16_at` take the weight's
/// device address, and `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` resolve it with
/// `device_addr()`. All of them take the STREAMED route. The rest of each twin family (the
/// dense/expert coopmat GEMM tiles, the mmv/mrow/id float and dequant GEMVs, embed_gather,
/// native_gemm_f16, native_gemm_fma) is STREAMED-only too.
/// NOTE: `-DSTREAMED` is the ONLY reason the source of a dual family compiles twice, so it names
/// a real second build for EXACTLY the mechanism-(b) entries that emit a `_streamed` twin
/// (native_gemm_warp's cm8/bf16cm are whitelisted but resident-ONLY via [`dead_streamed_twin`],
/// so they carry none). Elsewhere the define rides unconditionally on the sole build. It is not
/// renamed or removed on its own: once the dual sources lose their resident builds, `-DSTREAMED`
/// is unconditional everywhere and folds away with them.
fn mechanism_b_resident(src: &str, defines: &[String]) -> bool {
    match src {
        "native_gemm_i8cm_q8_0" | "repack_q8_to_f8" => true,
        "native_gemm_warp" => defines.iter().any(|d| d == "-DCM_M=8" || d == "-DBF16CM"),
        "native_gemm_mmq_q4_k" | "native_gemm_mmq_q6_k" => defines.is_empty(),
        _ => false,
    }
}

/// Whether a [`mechanism_b_resident`] build's `_streamed` twin has no caller and is not built.
///
/// Some `mechanism_b_resident` builds are dispatched only through the bound descriptor, so
/// nothing reaches their arena-addressed twin: `native_gemm_warp`'s native-coopmat
/// `_cm8`/`_bf16cm` tiles are read straight from the resident SPV by
/// `Recorder::matmul_native_cm8` (and its bf16cm sibling), never through the `native_gemm_spv`
/// arena map. Emit resident-only for them.
fn dead_streamed_twin(src: &str, defines: &[String]) -> bool {
    src == "native_gemm_warp" && defines.iter().any(|d| d == "-DCM_M=8" || d == "-DBF16CM")
}

/// Each build of a family [`wants_streamed_twin`] names, as the `-DSTREAMED` build, the resident
/// one or both; every other build as it is.
fn with_streamed_twins(builds: Vec<(&'static str, Build)>) -> Vec<(&'static str, Build)> {
    builds
        .into_iter()
        .flat_map(|(family, (src_stem, dst_stem, defines))| {
            if !wants_streamed_twin(&src_stem, &defines) {
                return vec![(family, (src_stem, dst_stem, defines))];
            }
            let mut sd = defines.clone();
            sd.push("-DSTREAMED".to_string());
            if mechanism_b_resident(&src_stem, &defines) {
                if dead_streamed_twin(&src_stem, &defines) {
                    // Resident is dispatched directly; the STREAMED twin has no caller — drop it.
                    vec![(family, (src_stem, dst_stem, defines))]
                } else {
                    // Dual build: the resident SPV is live and the SUFFIXED streamed twin is too
                    // (parity recorders / production mmq / int8-coopmat parity). Keep both names.
                    let streamed = (src_stem.clone(), format!("{dst_stem}_streamed"), sd);
                    vec![(family, (src_stem, dst_stem, defines)), (family, streamed)]
                }
            } else {
                // STREAMED is the SOLE weight build — emit it under the base name (no `_streamed`
                // suffix): there is no resident sibling to disambiguate against.
                vec![(family, (src_stem, dst_stem, sd))]
            }
        })
        .collect()
}
