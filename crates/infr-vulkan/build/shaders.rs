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
pub type Entry = (&'static str, &'static str, &'static [&'static str]);

/// Every base build with its family name (the module under `build/shaders/` that defines it);
/// `main` derives the twin variants from these.
pub fn builds() -> Vec<(&'static str, Entry)> {
    const RUNS: &[(&str, &[Entry])] = &[
        ("misc", misc::SPEC_PROBE),
        ("gemm", gemm::PROJ),
        ("attn", attn::ATTN),
        ("norm", norm::NORM),
        ("sample", sample::SAMPLE),
        ("misc", misc::MISC),
        ("norm", norm::ROPE),
        ("mmv", mmv::LINEAR),
        ("gemm", gemm::KQ_FMA),
        ("mmv", mmv::KQ_WARP),
        ("attn", attn::ATTN_KV),
        ("norm", norm::QK_NORM),
        ("mmv", mmv::GEMV),
        ("moe", moe::MOE),
        ("mmv", mmv::MMV),
        ("gemm", gemm::MMQ),
        ("attn", attn::NC_FA),
        ("gemm", gemm::INT8),
        ("moe", moe::EXPERT_MMQ),
        ("moe", moe::EXPERT_KQ_FMA),
        ("gemm", gemm::MMQ_CODES),
        ("moe", moe::ROUTER),
        ("sample", sample::GATHER),
        ("moe", moe::BUCKET),
        ("gemm", gemm::WARP),
        ("misc", misc::PROBES),
        ("gemm", gemm::NATIVE),
    ];
    RUNS.iter()
        .flat_map(|&(family, entries)| entries.iter().map(move |&entry| (family, entry)))
        .collect()
}
