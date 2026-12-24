# Whether to replace GLSL as the shader language

2026-12-06.

Deferred by the owner (2026-12-06); it comes back when the owner raises it. New
kernels stay GLSL. The order when it does: survey the candidates (Slang,
rust-gpu, CubeCL, WGSL with naga, GLSL plus checks) against the requirements,
spike one kernel family, then the owner decides. The requirements and the survey
notes are in the closed plan 32 (`git log -- docs/plan/32-shader-language.md`).
