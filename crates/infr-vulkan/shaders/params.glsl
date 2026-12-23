// The shape parameters the host sets at pipeline creation by specialization constant (plan 10).
// One SPIR-V module serves every value; `src/spec.rs` supplies every constant declared here.
//
// The kernel includes this after `wave64.glsl`, having defined `P_SG_DEFAULT` and, if it reads
// `P_ROWS`, `P_ROWS_DEFAULT`: a parameter a kernel does not read is not declared. The defaults are
// what the module runs when nothing specializes it, and what `spirv-opt --freeze-spec-const` folds
// to compare against a build with literals.
//
// `P_SG`: the subgroup width. The workgroup is exactly that many invocations in x, one subgroup,
// pinned to that width with full subgroups. On the wave64 path at 32 the host sets `W64` too and
// `wave64.glsl` runs the workgroup as one virtual subgroup.
// `P_ROWS`: output rows per workgroup.
//
// The local size is declared in both forms: the literal gives the default, without which
// `local_size_x_id` alone would default to 1.
//
// The build script compiles every source that includes this file for SPIR-V 1.5, where the
// specialized size is a `WorkgroupSize`-decorated constant. SPIR-V 1.6 would declare it with
// `LocalSizeId`, which needs the `maintenance4` device feature.
#ifndef PARAMS_GLSL
#define PARAMS_GLSL
layout(local_size_x = P_SG_DEFAULT, local_size_y = 1, local_size_z = 1) in;
layout(local_size_x_id = 1010) in;
#define P_SG gl_WorkGroupSize.x
#ifdef P_ROWS_DEFAULT
layout(constant_id = 1014) const uint P_ROWS = P_ROWS_DEFAULT;
#endif
#endif
