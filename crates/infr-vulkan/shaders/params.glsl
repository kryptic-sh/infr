// The shape parameters the host sets at pipeline creation by specialization constant.
// One SPIR-V module serves every value; `src/spec.rs` supplies every constant declared here.
//
// The kernel includes this after `wave64.glsl`, having defined `P_SG_DEFAULT`, optionally
// `P_WARPS_DEFAULT` for multi-subgroup workgroups, and, if it reads `P_ROWS`, `P_ROWS_DEFAULT`:
// a parameter a kernel does not read is not declared. The defaults are what the module runs when
// nothing specializes it, and what `spirv-opt --freeze-spec-const` folds to compare against a
// build with literals.
//
// Single-subgroup workgroups (no `P_WARPS_DEFAULT`): `P_SG` is the subgroup width and
// `gl_WorkGroupSize.x` (id 1010), one subgroup per workgroup.
// Multi-subgroup workgroups (`P_WARPS_DEFAULT` defined): `P_SG` (id 1010) is the subgroup width,
// `P_WARPS` (id 1015) is the subgroups per workgroup, and `P_WG_X` = `gl_WorkGroupSize.x`
// (id 1011) is `P_SG * P_WARPS`.
// On the wave64 path at 32 the host sets `W64` too and `wave64.glsl` runs the workgroup as
// virtual 32-lane subgroups; at 64 `W64` is false and the kernel runs natively at 64 lanes.
// `P_ROWS`: output rows per workgroup (id 1014).
//
// The local size is declared in both forms: the literal gives the default, without which
// `local_size_x_id` alone would default to 1.
//
// The build script compiles every source that includes this file for SPIR-V 1.5, where the
// specialized size is a `WorkgroupSize`-decorated constant. SPIR-V 1.6 would declare it with
// `LocalSizeId`, which needs the `maintenance4` device feature.
#ifndef PARAMS_GLSL
#define PARAMS_GLSL
#ifdef P_WARPS_DEFAULT
layout(local_size_x = P_SG_DEFAULT * P_WARPS_DEFAULT, local_size_y = 1, local_size_z = 1) in;
layout(local_size_x_id = 1011) in;
layout(constant_id = 1010) const uint P_SG = P_SG_DEFAULT;
layout(constant_id = 1015) const uint P_WARPS = P_WARPS_DEFAULT;
#define P_WG_X gl_WorkGroupSize.x
#else
layout(local_size_x = P_SG_DEFAULT, local_size_y = 1, local_size_z = 1) in;
layout(local_size_x_id = 1010) in;
#define P_SG gl_WorkGroupSize.x
#endif
#ifdef P_ROWS_DEFAULT
layout(constant_id = 1014) const uint P_ROWS = P_ROWS_DEFAULT;
#endif
#endif
