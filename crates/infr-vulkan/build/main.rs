mod accessors;
mod codegen;
mod glslc;
mod shaders;

use glslc::{compile_shaders, glslc_path};

/// Compile GLSL compute shaders (which need features WGSL/naga can't express, e.g.
/// cooperative matrix) to SPIR-V via `glslc` at build time. Output to OUT_DIR.
fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    codegen::gen_grids(&out);
    codegen::gen_rope_limits(&out);
    let builds = shaders::builds();
    // Subgroup-16 twins for the bandwidth-critical decode GEMV/reduction family (Intel R2, see
    // caps.sg_pref): every build of these SOURCES also gets a `<stem>_sg16` variant compiled with
    // -DSG=16 (subgroup width parameterized in the shader — shared-array sizing and lane strides
    // derive from SG; subgroup ops are width-agnostic). The base (SG=32) builds are byte-identical
    // to the pre-SG SPIR-V — the define only folds to the constants they already contained.
    // Selected at kernel-cache time by `caps.sg_pref == 16` (Intel); never created elsewhere.
    const SG16_SOURCES: &[&str] = &["native_gemv_id_multi_sg", "native_mmv_mw", "quant_q8_row"];
    let builds: Vec<(String, String, Vec<String>)> = builds
        .iter()
        .flat_map(|(src_stem, dst_stem, defines)| {
            let base = (
                src_stem.to_string(),
                dst_stem.to_string(),
                defines.iter().map(|d| d.to_string()).collect::<Vec<_>>(),
            );
            let mut out = vec![base.clone()];
            // Packed-metadata Q4_K twin of the OUTS4 int8 decode/verify layout (`-DQ4K_PACKED_META`):
            // one aligned 16-byte header load per sub-block instead of the byte/half loads of d,
            // dmin and the twelve packed scale bytes. Same dots, same lane layout — the scalar build
            // stays beside it for an exact A/B. The fused-quant builds get no twin, so
            // `mmv_mrow.q4k_packed_meta` does not reach them.
            let f = &base.2;
            if base.0 == "native_mmv_mrow"
                && f.iter().any(|d| d == "-DFMT_Q4K")
                && f.iter().any(|d| d == "-DOUTS4")
                && !f.iter().any(|d| d == "-DFUSE_QUANT")
            {
                let mut meta = base.2.clone();
                meta.push("-DQ4K_PACKED_META".to_string());
                out.push((base.0.clone(), format!("{}_packed_meta", base.1), meta));
            }
            // gfx12 twin of every int8 coopmat GEMM build (`-DI8CM_GFX12`): the same kernel
            // reading its accumulator elements through the gfx12 (RDNA4) fragment layout instead
            // of the RDNA3 one. The layout is the hardware's, so the backend picks the build the
            // init-time probe recognised (`caps::I8cmLayout`); the define only swaps the
            // `FRAG_ROW` macro, so the default build stays byte-identical.
            if matches!(*src_stem, "native_gemm_i8cm_q8_0" | "native_gemm_i8cm_kq") {
                let mut gfx12 = base.2.clone();
                gfx12.push("-DI8CM_GFX12".to_string());
                out.push((base.0.clone(), format!("{}_gfx12", base.1), gfx12));
            }
            // Fresh-accumulator twin of the coopmat f16 GEMMs float and K-quant weights take
            // (`-DFRESH_ACC`, suffix `_fa`, picked by `gemm.coopmat_fresh_acc` through
            // `native_gemm_fresh_acc_name` / the f16 projection `_fa` getters): each BK k-tile
            // accumulates from zero and is added into the running accumulators in f32. The default
            // builds stay byte-identical. `_cm8` and `_bf16cm` (resident-only, opt-in tiles) get
            // none.
            const FRESH_ACC_FORMATS: &[&str] = &[
                "-DFMT_F16",
                "-DFMT_BF16",
                "-DFMT_Q2K",
                "-DFMT_Q3K",
                "-DFMT_Q4K",
                "-DFMT_Q5K",
                "-DFMT_Q6K",
            ];
            let fresh_acc = match *src_stem {
                "native_gemm_f16" | "native_gemm_warp_f16" => true,
                "native_gemm_warp" => {
                    f.iter().any(|d| FRESH_ACC_FORMATS.contains(&d.as_str()))
                        && !f.iter().any(|d| d == "-DBF16CM" || d == "-DCM_M=8")
                }
                _ => false,
            };
            if fresh_acc {
                let mut fa = base.2.clone();
                fa.push("-DFRESH_ACC".to_string());
                out.push((base.0.clone(), format!("{}_fa", base.1), fa));
            }
            if SG16_SOURCES.contains(src_stem) {
                let mut sg_defines = base.2.clone();
                sg_defines.push("-DSG=16".to_string());
                out.push((src_stem.to_string(), format!("{dst_stem}_sg16"), sg_defines));
            }
            out
        })
        .collect();
    // STREAMED weight builds (resident-BDA): the `-DSTREAMED` build reads the weight from a
    // `bufferDeviceAddress` arena pool (native_weight_addr.glsl) instead of a bound SSBO, lifting the
    // ~4 GiB `maxStorageBufferRange` cap one SSBO binding imposes. `wants_streamed_twin` marks the
    // families that get a STREAMED build; `mechanism_b_resident` (below) marks the few whose
    // bound-SSBO build is STILL dispatched — every eager-runner / parity-recorder / production
    // consumer that used to justify a resident build for native_gemv(_sg/_rm/_rm_v2),
    // native_gemv_f16_anyk/native_gemv_bf16_anyk, or conv1d_silu(_par)/e2b_gate is gone (retired
    // alongside the resident paths themselves — production's
    // `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` now resolve the weight's own BDA
    // address and dispatch the STREAMED build directly, same as every other ported family), so
    // those families dropped out of the resident whitelist too. For every other family STREAMED is
    // now the SOLE weight build — the bound-SSBO "resident" build is no longer emitted, and the
    // only families with a genuinely-live resident build left are the mechanism-(b) ones (below),
    // which is why the whitelist is named for that. The list below still enumerates which families
    // qualify for a STREAMED twin at all:
    //   * native_gemv / native_gemv_mrow / native_gemv_sg / native_gemv_rm / native_gemv_rm_v2 —
    //     decode/small-m GEMV family (any-m rows loop, spec-decode multi-row, subgroup-reduce
    //     projection band, multi-output-row, and its experimental variants). Both plain and
    //     -DUSE_RES builds get a twin: production DOES dispatch fused-residual GEMVs on resident
    //     weights (the decode Linear+Add fusion — the recorder's `linear_add_native`), and the
    //     resident-BDA endgame needs every bound-SSBO weight path covered, residual or not
    //     (`native_gemv_mrow` itself has no `-DUSE_RES` build today — the multi-row spec-decode path
    //     never fuses a residual — so the guard is a no-op there). The STREAMED arm only reroutes
    //     the weight-word chokepoint (NW), which is independent of the USE_RES residual-buffer
    //     binding shuffle — see native_gemv.comp's binding layout (WB dropped under STREAMED; RB2/YB
    //     shift is driven purely by USE_RES, unaffected by STREAMED).
    //   * native_gemm / native_gemm_warp — the prefill coopmat-dequant GEMM family (base 64×64 and
    //     the 8-warp warptile: wide/NARROW_N/A_GLOBAL/SPLIT_K/BM* × every quant format, plus the
    //     opt-in -DBF16CM / `_cm8` (-DCM_M=8) coopmat variants and the -DFMT_F16 split-K build). A
    //     streamed dense prefill Linear routes through the SAME tile the resident path picks, just
    //     arena-addressed (the adapter's `quant_linear`). Previously EXCLUDED BF16CM/CM_M=8/
    //     FMT_F16 as opt-in-only or float-upload-only — re-audited: none of the three change the
    //     weight-READ source. BF16CM/CM_M only retype/resize the coopmat A/B fragment (CMTYPE /
    //     CM_M/CM_N), and FMT_F16's dq/dqblk (native_decode.glsl) route through the exact same
    //     ru16->rb->NW() chokepoint every other format uses — so all three compile a working
    //     `_streamed` twin off the STREAMED arm this file already carries. Every native_gemm /
    //     native_gemm_warp variant now gets a twin.
    let wants_streamed_twin = |src_stem: &str, defines: &[String]| -> bool {
        match src_stem {
            "native_gemv" => true,
            "native_gemm" | "native_gemm_warp" => true,
            "native_gemv_mrow" | "native_gemv_sg" | "native_gemv_rm" | "native_gemv_rm_v2" => true,
            // Token-embedding gather (Op::EmbedGather): reads the GGUF table via the shared NW()
            // chokepoint, same as native_gemv. Every format variant gets a twin.
            "embed_gather" => true,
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
            // `native_gemv_f32_thread.comp` (the eager thread-per-output f32 GEMV) is NOT here —
            // see the base builds list above for why it's gone entirely. native_gemv_f16_anyk_res
            // IS the fused-residual f16 GEMV file, included since the resident-BDA endgame deletes
            // every bound-SSBO weight path.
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
            // sources gets a twin; NOT in `mechanism_b_resident` below — production's
            // `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` now resolve the weight's own
            // BDA address and dispatch this STREAMED build directly (the old bound-SSBO resident
            // build is dead), same as native_gemv_f16_anyk/native_gemv_bf16_anyk above. (e2b_proj —
            // the per-layer PROJ counterpart — is gone entirely: see the base builds list above.)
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
    };
    // Resident-BDA endgame: for every twin family the recorder now dispatches STREAMED-only
    // (weights read by 64-bit device address), the resident (non-`-DSTREAMED`) build is dead — the
    // `_streamed` twin is the SOLE weight build, emitted under the base (unsuffixed) name (see the
    // `else` arm below). `mechanism_b_resident` is the whitelist of twin-family builds whose
    // RESIDENT SPV is still genuinely dispatched (bound-descriptor read), so it must keep compiling
    // alongside the SUFFIXED streamed twin instead. Every surviving entry is mechanism-(b): the
    // standalone mmq Q4_K/Q6_K, the int8/fp8-coopmat GEMMs, the Q8_0→E4M3 repack, and
    // native_gemm_warp's `_cm8`/`_bf16cm` coopmat tiles all bind a `BdaSub` sub-range via vkb and
    // read through the bound descriptor — their resident build IS live, which is why the whitelist
    // is named for that mechanism (nothing else qualifies any more). native_gemv/_sg/_rm/_rm_v2,
    // native_gemv_f16_anyk/native_gemv_bf16_anyk, and conv1d_silu/conv1d_silu_par/e2b_gate used to
    // be here too (the eager `VulkanBackend::linear_native`/`linear_{f16,bf16}`, the
    // `Recorder::linear_native_{sg,rm,rm_v2}` parity dispatchers, and production's own
    // `Recorder::conv1d_silu`/`conv1d_silu_batch`/`e2b_gate` all bound the weight as an SSBO), but
    // every one of those callers is gone — the STREAMED twin is now the sole route everywhere
    // (`linear_native_at` and its `_sg`/`_rm`/`_rm_v2` siblings,
    // `Recorder::linear_at`/`linear_bf16_at`, and `Recorder::conv1d_silu`/
    // `conv1d_silu_batch`/`e2b_gate` themselves now resolve `device_addr()` and delegate to their
    // own `_streamed` twin), so dropping them from this whitelist just stops compiling the now-dead
    // bound-SSBO half. Everything else in a twin family (the dense/expert coopmat GEMM tiles, the
    // mmv/mrow/id float and dequant GEMVs, embed_gather, native_gemm_f16, native_gemm_fma) was
    // ALREADY STREAMED-only.
    // NOTE: `-DSTREAMED` is the ONLY reason the source of a dual family compiles twice, so it names
    // a real second build for EXACTLY these mechanism-(b) entries — the 5 emitted `_streamed` twins
    // (native_gemm_i8cm_q8_0 base + `_rowscale`, native_gemm_mmq_q4k/_q6k standalone, repack_q8_to_f8;
    // native_gemm_warp's cm8/bf16cm are whitelisted but resident-ONLY via `dead_streamed_twin`, so
    // they carry no twin). Elsewhere the define rides unconditionally on the sole build. Once these
    // dual sources lose their resident builds, `-DSTREAMED` becomes unconditional everywhere and
    // folds away with them — which is why it is NOT renamed/removed in isolation.
    let mechanism_b_resident = |src: &str, defines: &[String]| -> bool {
        match src {
            "native_gemm_i8cm_q8_0" | "repack_q8_to_f8" => true,
            "native_gemm_warp" => defines.iter().any(|d| d == "-DCM_M=8" || d == "-DBF16CM"),
            "native_gemm_mmq_q4_k" | "native_gemm_mmq_q6_k" => defines.is_empty(),
            _ => false,
        }
    };
    // Dead `_streamed` twins (#75): a few `mechanism_b_resident` families keep their
    // bound-descriptor resident build but nothing ever dispatches the arena-addressed twin.
    // `native_gemm_warp`'s native-coopmat `_cm8`/`_bf16cm` tiles are read straight from the
    // resident SPV by `Recorder::matmul_native_cm8` (and its bf16cm sibling) — never through the
    // `native_gemm_spv` arena map — so their STREAMED twin was compiled but unreachable. Emit
    // resident-only for them.
    let dead_streamed_twin = |src: &str, defines: &[String]| -> bool {
        src == "native_gemm_warp" && defines.iter().any(|d| d == "-DCM_M=8" || d == "-DBF16CM")
    };
    let builds: Vec<(String, String, Vec<String>)> = builds
        .into_iter()
        .flat_map(|(src_stem, dst_stem, defines)| {
            if !wants_streamed_twin(&src_stem, &defines) {
                return vec![(src_stem, dst_stem, defines)];
            }
            let mut sd = defines.clone();
            sd.push("-DSTREAMED".to_string());
            if mechanism_b_resident(&src_stem, &defines) {
                if dead_streamed_twin(&src_stem, &defines) {
                    // Resident is dispatched directly; the STREAMED twin has no caller — drop it.
                    vec![(src_stem, dst_stem, defines)]
                } else {
                    // Dual build: the resident SPV is live and the SUFFIXED streamed twin is too
                    // (parity recorders / production mmq / int8-coopmat parity). Keep both names.
                    let streamed = (src_stem.clone(), format!("{dst_stem}_streamed"), sd);
                    vec![(src_stem, dst_stem, defines), streamed]
                }
            } else {
                // STREAMED is the SOLE weight build — emit it under the base name (no `_streamed`
                // suffix): there is no resident sibling to disambiguate against.
                vec![(src_stem, dst_stem, sd)]
            }
        })
        .collect();
    accessors::gen_accessors(&out, &builds);
    let glslc = glslc_path();
    // The compiler the kernel-to-precision test preprocesses with (`glslc -E`), test-only.
    println!("cargo:rustc-env=INFR_TEST_GLSLC={}", glslc.display());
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
    codegen::gen_built_stems(&out, &builds);
    codegen::gen_gemm_map(&out, &builds);
}
