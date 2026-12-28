//! Declaring round-to-nearest-even for 16-bit floats on a compiled SPIR-V module.
//!
//! SPIR-V leaves the rounding of a conversion to `float16_t` implementation-defined unless the
//! module declares a rounding mode, and drivers disagree: RADV rounds to nearest even, while AMD's
//! proprietary driver truncates on RDNA2 — so every f16 the shaders store (the KV cache, the Q8
//! activation scales) came out up to one ulp low there, and a device's arithmetic stopped matching
//! every other device's. `glslc` has no flag for execution modes, so rather than editing every
//! shader and building each one twice (llama.cpp's `_rte` variants), [`with_rte_f16`] adds the
//! declaration to a module at pipeline-creation time. The caller decides where: only on devices
//! that report `shaderRoundingModeRTEFloat16` (the declaration is invalid elsewhere) AND were seen
//! to truncate by default (see `VulkanBackend::arm_f16_rounding`).
//!
//! Transcribed from the SPIR-V specification (unified, 1.6): the physical layout (§2.3), the
//! logical layout (§2.4) and the enumerant values below.

use std::collections::{BTreeSet, HashMap};

/// SPIR-V's magic number, the module's first word.
const MAGIC: u32 = 0x0723_0203;
/// Words before the first instruction: magic, version, generator, bound, schema.
const HEADER_WORDS: usize = 5;
/// Float controls are core from SPIR-V 1.4; earlier modules would also need
/// `OpExtension "SPV_KHR_float_controls"`, which is not worth supporting — every shader here is
/// built for `vulkan1.3`, i.e. SPIR-V 1.6.
const MIN_VERSION: u32 = 0x0001_0400;

const OP_CAPABILITY: u32 = 17;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_FLOAT: u32 = 22;
/// `Capability RoundingModeRTE`.
const CAPABILITY_ROUNDING_MODE_RTE: u32 = 4467;
/// `ExecutionMode RoundingModeRTE`, whose one literal is the float width it applies to.
const EXECUTION_MODE_ROUNDING_MODE_RTE: u32 = 4462;
/// `ExecutionMode LocalSize`, whose three literals are the workgroup's x, y and z extents.
const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const F16_WIDTH: u32 = 16;

/// One instruction's first word: word count in the high half, opcode in the low.
const fn inst_word(word_count: u32, opcode: u32) -> u32 {
    (word_count << 16) | opcode
}

/// `spv` with `RoundingModeRTE` for 16-bit floats declared on every entry point, or `None` when
/// there is nothing to do: the module has no 16-bit float type, already declares the capability,
/// predates SPIR-V 1.4, or is not well-formed enough to patch safely. `None` means "use `spv`
/// unchanged", so a malformed module still reaches the driver's own validation, not a panic here.
pub fn with_rte_f16(spv: &[u32]) -> Option<Vec<u32>> {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC || spv[1] < MIN_VERSION {
        return None;
    }
    let mut last_capability_end = None;
    let mut last_entry_point_end = None;
    let mut entry_points = Vec::new();
    let mut has_f16 = false;
    let mut at = HEADER_WORDS;
    while at < spv.len() {
        let word_count = (spv[at] >> 16) as usize;
        let opcode = spv[at] & 0xffff;
        if word_count == 0 || at + word_count > spv.len() {
            return None;
        }
        let operands = &spv[at + 1..at + word_count];
        match opcode {
            OP_CAPABILITY => {
                if operands.first() == Some(&CAPABILITY_ROUNDING_MODE_RTE) {
                    return None;
                }
                last_capability_end = Some(at + word_count);
            }
            // Operands: execution model, entry-point <id>, name, interface <id>s.
            OP_ENTRY_POINT => {
                entry_points.push(*operands.get(1)?);
                last_entry_point_end = Some(at + word_count);
            }
            // Operands: result <id>, width (then an optional encoding).
            OP_TYPE_FLOAT => has_f16 |= operands.get(1) == Some(&F16_WIDTH),
            _ => {}
        }
        at += word_count;
    }
    let (capability_at, modes_at) = (last_capability_end?, last_entry_point_end?);
    if !has_f16 || modes_at < capability_at {
        return None;
    }

    let mut out = Vec::with_capacity(spv.len() + 2 + 4 * entry_points.len());
    out.extend_from_slice(&spv[..capability_at]);
    out.extend([inst_word(2, OP_CAPABILITY), CAPABILITY_ROUNDING_MODE_RTE]);
    out.extend_from_slice(&spv[capability_at..modes_at]);
    // Execution modes come straight after the entry points (logical layout, §2.4), in any order.
    for id in entry_points {
        out.extend([
            inst_word(4, OP_EXECUTION_MODE),
            id,
            EXECUTION_MODE_ROUNDING_MODE_RTE,
            F16_WIDTH,
        ]);
    }
    out.extend_from_slice(&spv[modes_at..]);
    Some(out)
}

/// The workgroup size `spv` declares, at the defaults of any specialization constants it takes it
/// from: [`local_size_with`] with no constants.
pub fn local_size(spv: &[u32]) -> Option<[u32; 3]> {
    local_size_with(spv, &[])
}

/// The workgroup size `spv` runs when specialized with `constants` (`(constant_id, value)`): its
/// `WorkgroupSize` constant where it declares one, which overrides any `LocalSize` (SPIR-V §2.4),
/// each component taking its supplied value or else its default; else its literal `LocalSize`
/// execution mode. `None` when it declares neither, or is not well-formed enough to read.
pub fn local_size_with(spv: &[u32], constants: &[(u32, u32)]) -> Option<[u32; 3]> {
    let mut literal = None;
    let mut sized = None;
    let mut composites = HashMap::new();
    let mut values = HashMap::new();
    let mut spec_ids = HashMap::new();
    for ins in instructions(spv)? {
        let ins = ins?;
        match (ins[0] & 0xffff, ins) {
            // Operands: entry-point <id>, mode, then the mode's literals.
            (OP_EXECUTION_MODE, &[_, _, EXECUTION_MODE_LOCAL_SIZE, x, y, z]) => {
                literal = Some([x, y, z]);
            }
            // Operands: target <id>, decoration, then the decoration's literals.
            (OP_DECORATE, &[_, target, DECORATION_BUILT_IN, BUILT_IN_WORKGROUP_SIZE]) => {
                sized = Some(target);
            }
            (OP_DECORATE, &[_, target, DECORATION_SPEC_ID, spec]) => {
                spec_ids.insert(target, spec);
            }
            // Operands: result type, result <id>, value.
            (OP_CONSTANT | OP_SPEC_CONSTANT, &[_, _, id, value]) => {
                values.insert(id, value);
            }
            // Operands: result type, result <id>, the constituents' <id>s.
            (OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT_COMPOSITE, &[_, _, id, x, y, z]) => {
                composites.insert(id, [x, y, z]);
            }
            _ => {}
        }
    }
    let Some(sized) = sized else {
        return literal;
    };
    let value = |id: u32| {
        spec_ids
            .get(&id)
            .and_then(|spec| constants.iter().find(|(c, _)| c == spec))
            .map(|&(_, v)| v)
            .or_else(|| values.get(&id).copied())
    };
    let [x, y, z] = *composites.get(&sized)?;
    Some([value(x)?, value(y)?, value(z)?])
}

/// The `constant_id` of every specialization constant `spv` declares, once each.
pub fn spec_ids(spv: &[u32]) -> BTreeSet<u32> {
    instructions(spv)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|ins| match (ins[0] & 0xffff, ins) {
            (OP_DECORATE, &[_, _, DECORATION_SPEC_ID, spec]) => Some(spec),
            _ => None,
        })
        .collect()
}

/// The instructions of `spv`, or `None` when it has no SPIR-V header. An instruction that runs
/// past the end, or claims no words, ends the list with a `None`.
fn instructions(spv: &[u32]) -> Option<impl Iterator<Item = Option<&[u32]>>> {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC {
        return None;
    }
    let mut rest = Some(&spv[HEADER_WORDS..]);
    Some(std::iter::from_fn(move || {
        let words = rest.filter(|w| !w.is_empty())?;
        let count = (words[0] >> 16) as usize;
        if count == 0 || count > words.len() {
            rest = None;
            return Some(None);
        }
        let (ins, after) = words.split_at(count);
        rest = Some(after);
        Some(Some(ins))
    }))
}

const OP_CONSTANT: u32 = 43;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const DECORATION_SPEC_ID: u32 = 1;

const OP_DECORATE: u32 = 71;
/// `Decoration BuiltIn`, whose one literal is the built-in.
const DECORATION_BUILT_IN: u32 = 11;
/// `BuiltIn WorkgroupSize`: the constant that is the module's workgroup size.
const BUILT_IN_WORKGROUP_SIZE: u32 = 25;
/// `BuiltIn NumWorkgroups`: GLSL's `gl_NumWorkGroups`.
const BUILT_IN_NUM_WORKGROUPS: u32 = 24;

/// Whether `spv` declares `gl_NumWorkGroups` (an `OpDecorate … BuiltIn NumWorkgroups`). A shader
/// that does not cannot tell how many workgroups its dispatch has, so the same grid recorded as
/// several `vkCmdDispatchBase` ranges runs every workgroup exactly as one dispatch would (see
/// `crate::work`). A module too malformed to read answers `true`, the answer that forbids the
/// split.
pub fn reads_num_workgroups(spv: &[u32]) -> bool {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC {
        return true;
    }
    let mut at = HEADER_WORDS;
    while at < spv.len() {
        let word_count = (spv[at] >> 16) as usize;
        if word_count == 0 || at + word_count > spv.len() {
            return true;
        }
        // Operands: target <id>, decoration, then the decoration's literals.
        if let [w, _, DECORATION_BUILT_IN, BUILT_IN_NUM_WORKGROUPS] = spv[at..at + word_count]
            && w == inst_word(4, OP_DECORATE)
        {
            return true;
        }
        at += word_count;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal compute module: `Shader` and `Float16` capabilities, a memory model, one entry
    /// point `%1 "main"`, its `LocalSize`, and `%2 = OpTypeFloat width`. Only the layout matters;
    /// no body is needed to exercise the patch.
    fn module(version: u32, float_width: u32) -> Vec<u32> {
        let name = u32::from_le_bytes(*b"main");
        vec![
            MAGIC,
            version,
            0,
            3,
            0,
            inst_word(2, OP_CAPABILITY),
            1, // Shader
            inst_word(2, OP_CAPABILITY),
            9, // Float16
            inst_word(3, 14),
            0,
            1, // OpMemoryModel Logical GLSL450
            inst_word(5, OP_ENTRY_POINT),
            5, // GLCompute
            1,
            name,
            0, // "main\0" padded to a whole word
            inst_word(6, OP_EXECUTION_MODE),
            1,
            17, // LocalSize 64 1 1
            64,
            1,
            1,
            inst_word(3, OP_TYPE_FLOAT),
            2,
            float_width,
        ]
    }

    #[test]
    fn declares_the_capability_and_the_mode_where_the_layout_puts_them() {
        let spv = module(0x0001_0600, 16);
        let got = with_rte_f16(&spv).expect("an f16 module is patched");
        let mut want = spv[..9].to_vec();
        want.extend([inst_word(2, OP_CAPABILITY), CAPABILITY_ROUNDING_MODE_RTE]);
        want.extend_from_slice(&spv[9..17]);
        want.extend([inst_word(4, OP_EXECUTION_MODE), 1, 4462, 16]);
        want.extend_from_slice(&spv[17..]);
        assert_eq!(got, want);
        assert_eq!(with_rte_f16(&got), None, "patching twice must be a no-op");
    }

    #[test]
    fn leaves_modules_it_cannot_or_need_not_patch_alone() {
        assert_eq!(with_rte_f16(&module(0x0001_0600, 32)), None, "no f16 type");
        assert_eq!(with_rte_f16(&module(0x0001_0300, 16)), None, "SPIR-V 1.3");
        let mut truncated = module(0x0001_0600, 16);
        truncated.truncate(truncated.len() - 1);
        assert_eq!(
            with_rte_f16(&truncated),
            None,
            "instruction runs past the end"
        );
        let mut not_spirv = module(0x0001_0600, 16);
        not_spirv[0] = 0;
        assert_eq!(with_rte_f16(&not_spirv), None, "bad magic");
    }

    #[test]
    fn reads_the_local_size() {
        assert_eq!(local_size(&module(0x0001_0600, 16)), Some([64, 1, 1]));
        let mut truncated = module(0x0001_0600, 16);
        truncated.truncate(20);
        assert_eq!(local_size(&truncated), None, "LocalSize runs past the end");
    }

    /// [`module`] with its workgroup size declared by a `WorkgroupSize` constant, as a
    /// `params.glsl` kernel does: `x` is a specialization constant (id 1010, default 32), `y` and
    /// `z` are 1.
    fn sized_module() -> Vec<u32> {
        let mut spv = module(0x0001_0500, 32);
        spv.extend([
            inst_word(4, OP_DECORATE),
            10,
            DECORATION_SPEC_ID,
            1010,
            inst_word(4, OP_DECORATE),
            12,
            DECORATION_BUILT_IN,
            BUILT_IN_WORKGROUP_SIZE,
            inst_word(4, OP_SPEC_CONSTANT),
            3,
            10,
            32,
            inst_word(4, OP_CONSTANT),
            3,
            11,
            1,
            inst_word(6, OP_SPEC_CONSTANT_COMPOSITE),
            4,
            12,
            10,
            11,
            11,
        ]);
        spv
    }

    #[test]
    fn a_workgroup_size_constant_overrides_the_literal_local_size() {
        let spv = sized_module();
        assert_eq!(local_size(&spv), Some([32, 1, 1]), "the defaults");
        assert_eq!(local_size_with(&spv, &[(1010, 8)]), Some([8, 1, 1]));
        assert_eq!(local_size_with(&spv, &[(7, 8)]), Some([32, 1, 1]));
    }

    /// A `WorkgroupSize` constant that cannot be read is no size at all: never the literal
    /// `LocalSize` beside it, which the constant overrides.
    #[test]
    fn a_malformed_workgroup_size_constant_reads_as_none() {
        let whole = sized_module();
        let at = whole.len() - 6;
        let mut unknown_constituent = whole.clone();
        unknown_constituent[at + 3] = 99;
        assert_eq!(
            local_size(&unknown_constituent),
            None,
            "no such constituent"
        );
        let mut no_composite = whole.clone();
        no_composite.truncate(at);
        assert_eq!(local_size(&no_composite), None, "no composite");
        let mut cut = whole.clone();
        cut.truncate(whole.len() - 1);
        assert_eq!(local_size(&cut), None, "the composite runs past the end");
    }

    /// Every shader the build script was asked to write, as its path and words, read by
    /// `BUILT_STEMS` rather than by listing `OUT_DIR`: the build script never clears that
    /// directory, so a stale `.spv` of an earlier build stays there but harms nothing, and a
    /// missing one fails with its name.
    fn built_shader_modules() -> Vec<(std::path::PathBuf, Vec<u32>)> {
        let stems = crate::precision_table::BUILT_STEMS;
        assert!(!stems.is_empty(), "BUILT_STEMS is empty");
        let out = std::path::Path::new(env!("OUT_DIR"));
        stems
            .iter()
            .map(|stem| {
                let path = out.join(format!("{stem}.spv"));
                let bytes = std::fs::read(&path)
                    .unwrap_or_else(|e| panic!("missing built shader {}: {e}", path.display()));
                (path, crate::kernels::spv_words(&bytes))
            })
            .collect()
    }

    /// Every shader this crate builds declares a workgroup size [`local_size`] reads, as a literal
    /// `LocalSize` or a `WorkgroupSize` constant, so the device-limit check in
    /// `ops::try_make_compute_kernel` sees every kernel rather than skipping the ones it cannot
    /// read.
    #[test]
    fn every_built_shader_declares_a_readable_local_size() {
        let modules = built_shader_modules();
        let mut widest = 0;
        for (path, words) in &modules {
            let local = local_size(words)
                .unwrap_or_else(|| panic!("{} declares no readable LocalSize", path.display()));
            widest = widest.max(local.iter().product::<u32>());
        }
        assert_eq!(
            local_size(crate::kernels::rmsnorm_wide_spv()),
            Some([widest, 1, 1]),
            "rmsnorm's -DWIDE build is the widest workgroup here"
        );
    }

    /// The first storage class a variable of `spv` declares that is not on the list, or `None`. The
    /// list holds what the hazard barrier covers (storage buffers, bound or by device address) and
    /// what is no memory it has to order (an invocation's own, a workgroup's, push constants and
    /// inputs). Uniform buffers, images and samplers are off it, and so is any class not thought of.
    fn non_storage_class(spv: &[u32]) -> Option<u32> {
        const OP_VARIABLE: u32 = 59;
        const OP_UNTYPED_VARIABLE_KHR: u32 = 4418;
        const INPUT: u32 = 1;
        const WORKGROUP: u32 = 4;
        const PRIVATE: u32 = 6;
        const FUNCTION: u32 = 7;
        const PUSH_CONSTANT: u32 = 9;
        const STORAGE_BUFFER: u32 = 12;
        const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
        const ALLOWED: [u32; 7] = [
            INPUT,
            WORKGROUP,
            PRIVATE,
            FUNCTION,
            PUSH_CONSTANT,
            STORAGE_BUFFER,
            PHYSICAL_STORAGE_BUFFER,
        ];
        instructions(spv)
            .expect("a SPIR-V module")
            .map(|ins| ins.expect("a whole instruction"))
            .filter(|ins| matches!(ins[0] & 0xffff, OP_VARIABLE | OP_UNTYPED_VARIABLE_KHR))
            .map(|ins| ins[3])
            .find(|class| !ALLOWED.contains(class))
    }

    /// Every shader this crate builds reads device memory through storage buffers and device addresses
    /// alone, which is what lets the recorder's hazard barrier name storage accesses only
    /// (`recorder/hazard.rs`): a uniform buffer or a sampled image would be read stale after it.
    #[test]
    fn every_built_shader_reads_memory_as_storage() {
        let modules = built_shader_modules();
        for (path, words) in &modules {
            assert_eq!(
                non_storage_class(words),
                None,
                "{} declares a variable of a storage class that the hazard barrier is not known \
                 to cover",
                path.display()
            );
        }

        // A planted UniformConstant (0: images and samplers), Uniform (2: uniform buffers),
        // AtomicCounter (10) and Image (11) are each found.
        for class in [0, 2, 11, 10] {
            let mut planted = module(0x0001_0600, 16);
            planted.extend([inst_word(4, 59), 9, 10, class]);
            assert_eq!(non_storage_class(&planted), Some(class));
        }
        // `OpUntypedVariableKHR` carries its storage class the same way.
        for class in [0, 12] {
            let mut untyped = module(0x0001_0600, 16);
            untyped.extend([inst_word(4, 4418), 9, 10, class]);
            assert_eq!(
                non_storage_class(&untyped),
                (class != 12).then_some(class),
                "untyped class {class}"
            );
        }
        // `StorageBuffer` and `PhysicalStorageBuffer`.
        for class in [12, 5349] {
            let mut storage = module(0x0001_0600, 16);
            storage.extend([inst_word(4, 59), 9, 10, class]);
            assert_eq!(non_storage_class(&storage), None, "class {class}");
        }
    }

    #[test]
    fn finds_a_num_workgroups_decoration() {
        let plain = module(0x0001_0600, 16);
        assert!(!reads_num_workgroups(&plain));
        let mut decorated = plain.clone();
        // OpDecorate %3 BuiltIn NumWorkgroups, after the execution mode.
        decorated.splice(23..23, [inst_word(4, OP_DECORATE), 3, 11, 24]);
        assert!(reads_num_workgroups(&decorated));
        let mut other = plain.clone();
        // BuiltIn WorkgroupId (26) is not NumWorkgroups.
        other.splice(23..23, [inst_word(4, OP_DECORATE), 3, 11, 26]);
        assert!(!reads_num_workgroups(&other));
        let mut truncated = decorated.clone();
        truncated.truncate(25);
        assert!(reads_num_workgroups(&truncated), "unreadable answers true");
        // Real shaders: the GEMV recovers its flat index from gl_NumWorkGroups.x; the dp4a
        // K-quant GEMM reads only gl_WorkGroupID.
        assert!(reads_num_workgroups(
            crate::kernels::native_streamed_build_spv(infr_core::DType::Q4K, false)
                .expect("GEMV build")
                .1
        ));
        assert!(!reads_num_workgroups(
            crate::kernels::native_gemm_dp4a_kq_spv(infr_core::DType::Q4K)
                .expect("dp4a build")
                .1
        ));
    }

    /// A real shader from this crate's build, not just the hand-written module above: the patch
    /// finds its f16 type and entry point, and adds exactly the two instructions (6 words).
    #[test]
    fn patches_a_real_f16_shader() {
        let spv = crate::kernels::store_f16_spv();
        let got = with_rte_f16(spv).expect("store_f16 (the KV-cache store) has an f16 type");
        assert_eq!(got.len(), spv.len() + 6);
    }
}
