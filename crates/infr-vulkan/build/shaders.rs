//! The build list: every shader variant the build script compiles, by family. A family's module
//! holds its builds in runs, and [`builds`] joins the runs in one fixed order, which is the order
//! of the shader-set fingerprint (see `codegen::gen_fingerprint`).

mod attn;
mod gemm;
mod misc;
mod mmv;
mod moe;
mod norm;
mod sample;

/// (source stem, output stem, extra glslc defines)
pub(crate) type Entry = (&'static str, &'static str, &'static [&'static str]);

/// Every base build; `main` derives the twin variants from these.
pub(crate) fn builds() -> Vec<Entry> {
    [
        misc::SPEC_PROBE,
        gemm::PROJ,
        attn::ATTN,
        norm::NORM,
        sample::SAMPLE,
        misc::MISC,
        norm::ROPE,
        mmv::LINEAR,
        gemm::KQ_FMA,
        mmv::KQ_WARP,
        attn::ATTN_KV,
        norm::QK_NORM,
        mmv::GEMV,
        moe::MOE,
        mmv::MMV,
        gemm::MMQ,
        attn::NC_FA,
        gemm::INT8,
        moe::EXPERT_MMQ,
        gemm::MMQ_CODES,
        moe::ROUTER,
        sample::GATHER,
        moe::BUCKET,
        gemm::WARP,
        misc::PROBES,
        gemm::NATIVE,
    ]
    .concat()
}
