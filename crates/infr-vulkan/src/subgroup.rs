//! The subgroup width a pipeline is pinned to, and the wave64 path's constants.

/// `constant_id` of `W64` in `shaders/wave64.glsl`.
pub const WAVE64_SPEC_ID: u32 = 1000;

/// The subgroup width the wave64 path runs every pipeline at.
pub const WAVE64_WIDTH: u32 = 64;

/// The subgroup width a pipeline is to run at, and whether it is created with
/// `REQUIRE_FULL_SUBGROUPS`. [`Self::for_stage`] says how the device is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupPin {
    pub size: u32,
    pub full: bool,
}

impl SubgroupPin {
    /// This pin as a compute pipeline of the device takes it.
    /// `unrequired` is [`crate::caps::SubgroupProbe::unrequired_size`]: with a width there,
    /// nothing is chained and the pipeline runs at that width.
    ///
    /// # Errors
    /// The pin asks for a width other than the only one of a device that cannot be told it.
    pub fn for_stage(self, unrequired: Option<u32>) -> Result<StagePin, String> {
        if let Some(only) = unrequired.filter(|&only| only != self.size) {
            return Err(format!(
                "asks for a subgroup of {}, but this device's only width is {only} and compute \
                 cannot require another",
                self.size
            ));
        }
        Ok(StagePin {
            width: self.size,
            required: unrequired.is_none(),
            full: self.full,
        })
    }
}

/// A [`SubgroupPin`] resolved against the device, which [`SubgroupPin::for_stage`] alone makes, so
/// that no pipeline is created with a required size the device does not take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagePin {
    width: u32,
    required: bool,
    full: bool,
}

impl StagePin {
    /// The width the pipeline runs at.
    pub fn width(self) -> u32 {
        self.width
    }

    /// The `requiredSubgroupSize` to chain, if any.
    pub fn required_size(self) -> Option<u32> {
        self.required.then_some(self.width)
    }

    /// Whether to set `REQUIRE_FULL_SUBGROUPS`. Without a required size its rule is that
    /// `local_size_x` is a multiple of the device's subgroup size (VUID-02759), which is then
    /// [`Self::width`].
    pub fn full(self) -> bool {
        self.full
    }
}

/// The [`SubgroupPin`] for a kernel that asked for `required_sg`, or `None` to leave the width to
/// the driver.
///
/// On the wave64 path every pipeline runs at [`WAVE64_WIDTH`], whatever it asked for, and asks for
/// full subgroups wherever the spec allows it (a literal `local_size_x` that is a multiple of 64,
/// VUID-02759): there every subgroup holds 64 invocations, which `wave64.glsl` splits into two
/// 32-lane halves. A workgroup of at most 32 invocations cannot ask for it; `wave64.glsl` runs such
/// a workgroup as one subgroup, which `VulkanBackend::new_with` checks once per device
/// (`caps::check_wave64_layout`).
pub fn subgroup_pin(
    required_sg: Option<u32>,
    wave64: bool,
    local_size: Option<[u32; 3]>,
) -> Option<SubgroupPin> {
    if wave64 {
        return Some(SubgroupPin {
            size: WAVE64_WIDTH,
            full: local_size.is_some_and(|l| l[0] % WAVE64_WIDTH == 0),
        });
    }
    required_sg.map(|size| SubgroupPin { size, full: true })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_that_cannot_require_a_size_has_none_chained() {
        for size in [4, 8, 16, 32, 64] {
            for full in [false, true] {
                let pin = SubgroupPin { size, full };
                let device = pin.for_stage(Some(size)).unwrap();
                assert_eq!(device.required_size(), None);
                assert_eq!((device.width(), device.full()), (size, full));
                assert_eq!(pin.for_stage(None).unwrap().required_size(), Some(size));
            }
        }
    }

    #[test]
    fn a_width_other_than_the_devices_only_one_is_refused() {
        let pin = SubgroupPin {
            size: 16,
            full: true,
        };
        let err = pin.for_stage(Some(32)).unwrap_err();
        assert!(err.contains("16") && err.contains("32"), "{err}");
    }

    #[test]
    fn wave64_pins_every_pipeline_to_64_and_full_only_where_allowed() {
        let wg = |x| Some([x, 1, 1]);
        // Wave32 devices: exactly what the kernel asked for, always with full subgroups.
        assert_eq!(subgroup_pin(None, false, wg(64)), None);
        assert_eq!(
            subgroup_pin(Some(32), false, wg(32)),
            Some(SubgroupPin {
                size: 32,
                full: true
            })
        );
        assert_eq!(
            subgroup_pin(Some(16), false, wg(128)),
            Some(SubgroupPin {
                size: 16,
                full: true
            })
        );
        // Wave64: 64 whatever was asked, including nothing; full only for a multiple of 64.
        for asked in [None, Some(16), Some(32)] {
            for (x, full) in [(32, false), (64, true), (96, false), (256, true)] {
                assert_eq!(
                    subgroup_pin(asked, true, wg(x)),
                    Some(SubgroupPin { size: 64, full }),
                    "asked {asked:?}, local_size_x {x}"
                );
            }
            assert_eq!(
                subgroup_pin(asked, true, None),
                Some(SubgroupPin {
                    size: 64,
                    full: false
                }),
                "an unreadable workgroup size must not claim full subgroups"
            );
        }
    }

    /// Every built module that touches subgroups is covered by `shaders/wave64.glsl` (it carries
    /// the `W64` specialization constant), is a cooperative-matrix kernel (never dispatched on the
    /// wave64 path), or is on the short list of kernels whose subgroup arithmetic holds at ANY
    /// width. A covered module must also be one the header's two modes fit — a workgroup of at most
    /// 32 invocations, or `local_size_x` a multiple of 64 so the host can ask for full subgroups —
    /// and use only operations the header remaps. In a module with more than 32 invocations every
    /// plain reduction must come with its cluster-32 twin of the same opcode (the macro emits both;
    /// a lone plain one, say from a header included before `wave64.glsl`, spans both halves of a
    /// 64-lane subgroup on a wave64 device).
    #[test]
    fn subgroup_kernels_are_wave64_safe() {
        use std::collections::HashMap;
        // SPIR-V enumerants (unified spec 1.6).
        const OP_CAPABILITY: u32 = 17;
        const CAPABILITY_COOPMAT: u32 = 6022; // CooperativeMatrixKHR
        const OP_CONSTANT: u32 = 43;
        const OP_DECORATE: u32 = 71;
        const DECORATION_SPEC_ID: u32 = 1;
        const DECORATION_BUILTIN: u32 = 11;
        const OP_ELECT: u32 = 333;
        const OP_SHUFFLE_XOR: u32 = 346; // OpGroupNonUniformShuffleXor
        const OP_FADD: u32 = 350;
        const OP_UMIN: u32 = 354;
        const OP_ARITH_FIRST: u32 = 349; // OpGroupNonUniformIAdd
        const OP_ARITH_LAST: u32 = 364; // OpGroupNonUniformLogicalXor
        const OP_QUAD_LAST: u32 = 366; // OpGroupNonUniformQuadSwap
        const OP_ROTATE: u32 = 4431; // OpGroupNonUniformRotateKHR
        const REDUCE: u32 = 0;
        const INCLUSIVE_SCAN: u32 = 1;
        const CLUSTERED_REDUCE: u32 = 3;
        // SubgroupSize, NumSubgroups, SubgroupId, SubgroupLocalInvocationId.
        const SUBGROUP_BUILTINS: [u32; 4] = [36, 38, 40, 41];
        // SubgroupEq/Ge/Gt/Le/LtMask.
        const LANE_MASKS: std::ops::RangeInclusive<u32> = 4416..=4420;
        // The workgroup `wave64.glsl` runs as one subgroup rather than as 32-lane halves.
        const WHOLE_MAX: u32 = 32;
        const HOW_TO_ADD: &str = "remap it in shaders/wave64.glsl the way subgroupAdd is \
                                  (a cluster-32 twin under VW_HALVES), then allow its opcode here";
        // Kernels written for any subgroup width, read for it: `moe_topk.comp` reduces with
        // subgroupMax/Min, picks a lane with subgroupElect and walks `gl_NumSubgroups` partials,
        // none of which assumes 32 lanes; `wave64_probe.comp` and `spec_probe.comp` read the real
        // subgroups on purpose;
        // `native_bf16_sgrot*` / `native_mrow_bf16_sgrot` reduce with a `subgroupRotate` butterfly
        // over `gl_SubgroupSize` and walk `gl_NumSubgroups` partials (handling 8/16/32/64 natively);
        // `hadamard_s512` and `hadamard_s1024` only call `subgroupShuffleXor` with masks < 32
        // (verified below), which stays inside each 32-lane half on both wave32 and wave64.
        const WIDTH_AGNOSTIC: &[&str] = &[
            "moe_topk",
            "spec_probe",
            "wave64_probe",
            "native_bf16_sgrot",
            "native_mrow_bf16_sgrot",
            "hadamard_s512",
            "hadamard_s1024",
        ];

        let (mut covered, mut agnostic, mut coopmat) = (0, 0, 0);
        for entry in std::fs::read_dir(env!("OUT_DIR")).expect("OUT_DIR") {
            let path = entry.expect("dir entry").path();
            if path.extension().is_none_or(|e| e != "spv") {
                continue;
            }
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let spv = crate::kernels::spv_words(&std::fs::read(&path).expect("read spv"));
            let mut consts = HashMap::new();
            let (mut w64, mut uses, mut cm, mut bad) = (false, false, false, Vec::new());
            let (mut elects, mut fadd_scans) = (0usize, 0usize);
            // Per opcode: plain reductions, and cluster-size ids of the clustered ones.
            let mut plain: HashMap<u32, usize> = HashMap::new();
            let mut clustered: Vec<(u32, u32)> = Vec::new();
            let mut shuffle_xor_masks: Vec<u32> = Vec::new();
            let mut at = 5usize;
            while at < spv.len() {
                let wc = (spv[at] >> 16) as usize;
                assert!(wc > 0 && at + wc <= spv.len(), "{name}: malformed SPIR-V");
                let (op, ins) = (spv[at] & 0xffff, &spv[at..at + wc]);
                match op {
                    OP_CAPABILITY => cm |= ins[1] == CAPABILITY_COOPMAT,
                    OP_CONSTANT if wc == 4 => {
                        consts.insert(ins[2], ins[3]);
                    }
                    OP_DECORATE if wc == 4 && ins[2] == DECORATION_SPEC_ID => {
                        w64 |= ins[3] == WAVE64_SPEC_ID;
                    }
                    OP_DECORATE if wc == 4 && ins[2] == DECORATION_BUILTIN => {
                        if SUBGROUP_BUILTINS.contains(&ins[3]) {
                            uses = true;
                        } else if LANE_MASKS.contains(&ins[3]) {
                            uses = true;
                            bad.push(format!("lane-mask builtin {}", ins[3]));
                        }
                    }
                    OP_ELECT => {
                        uses = true;
                        elects += 1;
                    }
                    OP_SHUFFLE_XOR => {
                        uses = true;
                        shuffle_xor_masks.push(ins[5]);
                    }
                    OP_ARITH_FIRST..=OP_ARITH_LAST => {
                        uses = true;
                        match ins[4] {
                            REDUCE => *plain.entry(op).or_default() += 1,
                            INCLUSIVE_SCAN if op == OP_FADD => fadd_scans += 1,
                            CLUSTERED_REDUCE => clustered.push((op, ins[6])),
                            g => bad.push(format!(
                                "opcode {op} with group operation {g}: {HOW_TO_ADD}"
                            )),
                        }
                    }
                    o if (OP_ELECT..=OP_QUAD_LAST).contains(&o) || o == OP_ROTATE => {
                        uses = true;
                        bad.push(format!("opcode {o}: {HOW_TO_ADD}"));
                    }
                    _ => {}
                }
                at += wc;
            }
            if !uses {
                continue;
            }
            if cm {
                // Cooperative-matrix kernels never run on the wave64 path: the backend drops every
                // coopmat tier there (`!wave64` on `coopmat_f16` in `VulkanBackend::new_with`),
                // because a coopmat fragment spans the whole 64-lane subgroup.
                coopmat += 1;
                continue;
            }
            // A shuffle XOR stays inside each 32-lane half of a 64-lane subgroup only when its
            // mask constant is below 32; a wider mask crosses halves on the wave64 path.
            for &id in &shuffle_xor_masks {
                let mask = consts.get(&id).copied();
                assert!(
                    mask.is_some_and(|m| m < 32),
                    "{name}: OpGroupNonUniformShuffleXor mask {mask:?} (id {id}) is not a \
                     constant below 32 — on wave64 it spans both 32-lane halves"
                );
            }
            if !w64 {
                assert!(
                    WIDTH_AGNOSTIC.iter().any(|k| name.starts_with(k)),
                    "{name}: uses subgroups without including wave64.glsl (and is not one of the \
                     width-agnostic kernels) — on a wave64 device its subgroups are 64 lanes"
                );
                agnostic += 1;
                continue;
            }
            // A `params.glsl` module runs `W64` only at the emulated width: a wider one is native
            // there, with `W64` off (`crate::spec::Shape::constants`). For multi-subgroup modules
            // (`WG_X_SPEC_ID`), also check the specialized size at `EMULATED_WIDTH` when its
            // default `P_SG` is narrower (e.g. `_sg16` twins).
            let emulated = [(crate::spec::SG_SPEC_ID, crate::spec::EMULATED_WIDTH)];
            let local = crate::spirv::local_size_with(&spv, &emulated)
                .unwrap_or_else(|| panic!("{name}: no readable LocalSize"));
            let invocations: u32 = local.iter().product();
            assert!(
                invocations <= WHOLE_MAX || local[0].is_multiple_of(64),
                "{name}: workgroup {local:?} is neither at most {WHOLE_MAX} invocations nor 64-aligned \
                 in x, so wave64.glsl can neither run it as one subgroup nor ask for full ones"
            );
            if crate::spirv::spec_ids(&spv).contains(&crate::spec::WG_X_SPEC_ID) {
                for warps in [1u32, 2, 4, 8] {
                    let wg_x = crate::spec::EMULATED_WIDTH * warps;
                    let spec_local = crate::spirv::local_size_with(
                        &spv,
                        &[
                            (crate::spec::SG_SPEC_ID, crate::spec::EMULATED_WIDTH),
                            (crate::spec::WG_X_SPEC_ID, wg_x),
                            (crate::spec::WARPS_SPEC_ID, warps),
                        ],
                    )
                    .unwrap_or_else(|| panic!("{name}: no readable specialized LocalSize"));
                    let spec_inv: u32 = spec_local.iter().product();
                    assert!(
                        spec_inv <= WHOLE_MAX || spec_local[0].is_multiple_of(64),
                        "{name}: specialized workgroup {spec_local:?} (warps={warps}) is neither \
                         at most {WHOLE_MAX} invocations nor 64-aligned in x"
                    );
                }
            }
            let mut twins: HashMap<u32, usize> = HashMap::new();
            for (op, id) in clustered {
                match consts.get(&id) {
                    Some(32) => *twins.entry(op).or_default() += 1,
                    Some(&n) if n < 32 && 32 % n == 0 => {}
                    n => bad.push(format!(
                        "opcode {op} clustered at {n:?}, which does not divide 32"
                    )),
                }
            }
            if invocations > WHOLE_MAX {
                // `vw_half_elect` is the elect's twin: a cluster-32 UMin.
                *plain.entry(OP_UMIN).or_default() += elects;
                for (op, &n) in &plain {
                    let t = twins.get(op).copied().unwrap_or(0);
                    if n > t {
                        bad.push(format!(
                            "opcode {op}: {n} plain reduction(s) (elects counted as UMin) but {t} \
                             cluster-32 twin(s) — one spans both halves; {HOW_TO_ADD}"
                        ));
                    }
                }
                // `vw_half_inclusive_add` scans twice beside its plain twin.
                if fadd_scans % 3 != 0 {
                    bad.push(format!(
                        "{fadd_scans} float inclusive scans, not three per subgroupInclusiveAdd"
                    ));
                }
            }
            assert!(
                bad.is_empty(),
                "{name}: includes wave64.glsl but is not wave64-safe: {bad:?}"
            );
            covered += 1;
        }
        assert!(
            covered > 0 && agnostic > 0 && coopmat > 0,
            "matched {covered} wave64.glsl modules, {agnostic} width-agnostic and {coopmat} \
             coopmat ones — the check ran over nothing"
        );
    }

    fn strip_line_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        for line in src.lines() {
            let code = line.split("//").next().unwrap_or("");
            out.push_str(code);
            out.push('\n');
        }
        out
    }

    fn parse_fn_header<'a>(line: &'a str, expected_indent: Option<&str>) -> Option<&'a str> {
        let rest = match expected_indent {
            Some(indent) => line.strip_prefix(indent)?,
            None => line.trim_start(),
        };
        let rest = if let Some(after) = rest.strip_prefix("pub") {
            if let Some(t) = after.strip_prefix(' ') {
                t
            } else if let Some(inner) = after.strip_prefix('(') {
                let (_, tail) = inner.split_once(')')?;
                tail.strip_prefix(' ')?
            } else {
                rest
            }
        } else {
            rest
        };
        let rest = rest.strip_prefix("unsafe ").unwrap_or(rest);
        let name = rest.strip_prefix("fn ")?.split(['(', '<']).next()?;
        (!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
            .then_some(name)
    }

    fn split_fns<'a>(code: &'a str, expected_indent: Option<&str>) -> Vec<(&'a str, &'a str)> {
        let mut starts = Vec::new();
        let mut offset = 0usize;
        for line in code.split_inclusive('\n') {
            if let Some(name) = parse_fn_header(line, expected_indent) {
                starts.push((name, offset));
            }
            offset += line.len();
        }
        let mut out = Vec::with_capacity(starts.len());
        for (i, &(name, start)) in starts.iter().enumerate() {
            let end = starts.get(i + 1).map_or(code.len(), |&(_, next)| next);
            out.push((name, &code[start..end]));
        }
        out
    }

    fn quoted_strings(code: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\'' {
                if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                    i += 4;
                    continue;
                }
                if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                    i += 3;
                    continue;
                }
                i += 1;
            } else if bytes[i] == b'"' {
                let start = i + 1;
                i = start;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        out.push(&code[start..i]);
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        out
    }

    fn ident_tokens(code: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(&code[start..i]);
            } else {
                i += 1;
            }
        }
        out
    }

    fn extract_fp_add_shaders<'a>(
        expr: &str,
        fp_add_stems: &std::collections::HashMap<&'a str, &'a str>,
        fn_to_shaders: &std::collections::HashMap<String, std::collections::BTreeSet<&'a str>>,
    ) -> std::collections::BTreeSet<&'a str> {
        let mut shaders = std::collections::BTreeSet::new();
        for lit in quoted_strings(expr) {
            if let Some(&shader) = fp_add_stems.get(lit) {
                shaders.insert(shader);
            }
        }
        for tok in ident_tokens(expr) {
            if let Some(stem) = tok.strip_suffix("_spv")
                && let Some(&shader) = fp_add_stems.get(stem)
            {
                shaders.insert(shader);
            }
            if let Some(sh) = fn_to_shaders.get(tok) {
                shaders.extend(sh.iter().copied());
            }
        }
        shaders
    }

    fn split_top_level_commas(s: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (i, ch) in s.char_indices() {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    out.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        if start <= s.len() {
            out.push(s[start..].trim());
        }
        out
    }

    fn find_last_let_binding<'a>(prefix: &'a str, var: &str) -> Option<&'a str> {
        let mut best: Option<usize> = None;
        let mut search = 0;
        while let Some(rel) = prefix[search..].find("let ") {
            let pos = search + rel;
            let before_ok = pos.checked_sub(1).is_none_or(|prev| {
                let b = prefix.as_bytes()[prev];
                !b.is_ascii_alphanumeric() && b != b'_'
            });
            if before_ok {
                let tail = &prefix[pos..];
                if let Some(eq) = tail.find('=') {
                    let pat = &tail[..eq];
                    if !pat.contains(';') && ident_tokens(pat).contains(&var) {
                        best = Some(pos);
                    }
                }
            }
            search = pos + 4;
        }
        let stmt = &prefix[best?..];
        let mut depth = 0usize;
        for (i, ch) in stmt.char_indices() {
            match ch {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                ';' if depth == 0 => return Some(&stmt[..i]),
                _ => {}
            }
        }
        Some(stmt)
    }

    /// Every recorder call in `src/recorder/` that builds a pipeline without pinning a subgroup
    /// width (`be.kernel(...)` or `sg: 0` passed to `be.kernel_sg`) for a shader whose compiled
    /// SPIR-V contains a floating-point `subgroupAdd` (`OpGroupNonUniformFAdd`) must be on
    /// `ALLOWED_UNPINNED_FP_ADD` with its reason. Leaving the width to the driver lets it compile
    /// two builds of one shader at different widths, breaking cross-build bit identity.
    #[test]
    fn unpinned_fp_subgroup_add_kernels_are_explicitly_listed() {
        use std::collections::{BTreeMap, BTreeSet, HashMap};
        use std::path::Path;

        const OP_FADD: u32 = 350; // OpGroupNonUniformFAdd
        const ALLOWED_UNPINNED_FP_ADD: &[(&str, &str)] = &[
            (
                "mla.comp",
                "attention_mla.rs::mla routes only the scalar builds (sg == false, no \
                 OpGroupNonUniformFAdd) to be.kernel; all sg == true builds pin MLA_SG_WIDTH via \
                 be.kernel_sg",
            ),
            (
                "native_gemv_bf16.comp",
                "linear_native.rs::native_gemv_build intercepts F16 and Bf16 early and pins sg: \
                 32; the trailing sg: 0 fallback calls native_streamed_build_spv / \
                 native_mrow_spv (which statically list Bf16 arms) only for quantized dtypes",
            ),
            (
                "native_gemv_bf16_anyk.comp",
                "linear.rs::linear_bf16_at: single fallback build for non-multiple-of-32 in_f \
                 bf16 weights; no cross-build bit-identity promise",
            ),
            (
                "native_gemv_mrow.comp",
                "linear_native.rs::native_gemv_build (sg: 0): static scan sees native_mrow_spv in \
                 the dead quantized mrow arm; linear_native_mrow_at pins m=2..=16 via \
                 kernel_params",
            ),
            (
                "native_gemv_rm_v2.comp",
                "linear_native.rs::linear_native_rm_v2_at / linear_add_native_at: reg/sg variants \
                 pin via kernel_params; dbuf/wg128 have no subgroup ops and use kernel()",
            ),
        ];

        // 1. Identify every compiled SPIR-V stem that executes OpGroupNonUniformFAdd and map it
        //    to its source `.comp` filename.
        let out_dir = Path::new(env!("OUT_DIR"));
        let mut fp_add_stems: HashMap<&str, &str> = HashMap::new();
        for &(stem, args) in crate::precision_table::BUILT_ARGS {
            let spv_path = out_dir.join(format!("{stem}.spv"));
            let spv = crate::kernels::spv_words(&std::fs::read(&spv_path).expect("read spv"));
            let mut has_fadd = false;
            let mut at = 5usize;
            while at < spv.len() {
                let wc = (spv[at] >> 16) as usize;
                assert!(wc > 0 && at + wc <= spv.len(), "{stem}: malformed SPIR-V");
                if (spv[at] & 0xffff) == OP_FADD {
                    has_fadd = true;
                    break;
                }
                at += wc;
            }
            if has_fadd {
                let shader = args
                    .last()
                    .and_then(|s| s.rsplit(['/', '\\']).next())
                    .expect("glslc source arg");
                fp_add_stems.insert(stem, shader);
            }
        }
        assert!(
            !fp_add_stems.is_empty(),
            "no SPIR-V module with OpGroupNonUniformFAdd found — the check ran over nothing"
        );

        // 2. Map SPIR-V selector helpers in `src/kernels/*.rs` and `src/recorder/choose*.rs` to
        //    the fp-subgroupAdd shaders they can return.
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let kernels_dir = manifest_dir.join("src").join("kernels");
        let recorder_dir = manifest_dir.join("src").join("recorder");

        let mut helper_sources: Vec<String> = Vec::new();
        let mut kernel_files: Vec<_> = std::fs::read_dir(&kernels_dir)
            .expect("read src/kernels")
            .map(|e| e.expect("dir entry").path())
            .filter(|p| {
                p.extension().is_some_and(|e| e == "rs")
                    && !p.file_stem().unwrap().to_string_lossy().ends_with("_tests")
            })
            .collect();
        kernel_files.sort();
        for p in kernel_files {
            helper_sources.push(strip_line_comments(
                &std::fs::read_to_string(&p).expect("read kernel helper"),
            ));
        }
        for name in ["choose.rs", "choose_expert.rs", "choose_prefill.rs"] {
            let p = recorder_dir.join(name);
            if p.exists() {
                helper_sources.push(strip_line_comments(
                    &std::fs::read_to_string(&p).expect("read recorder chooser"),
                ));
            }
        }

        let mut fn_to_shaders: HashMap<String, BTreeSet<&str>> = HashMap::new();
        for code in &helper_sources {
            for (fname, body) in split_fns(code, None) {
                let mut shaders = BTreeSet::new();
                for lit in quoted_strings(body) {
                    if let Some(&shader) = fp_add_stems.get(lit) {
                        shaders.insert(shader);
                    }
                }
                if !shaders.is_empty() {
                    fn_to_shaders
                        .entry(fname.to_string())
                        .or_default()
                        .extend(shaders);
                }
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for code in &helper_sources {
                for (fname, body) in split_fns(code, None) {
                    let mut cur = fn_to_shaders.get(fname).cloned().unwrap_or_default();
                    let before = cur.len();
                    for tok in ident_tokens(body) {
                        if tok != fname
                            && let Some(sh) = fn_to_shaders.get(tok)
                        {
                            cur.extend(sh.iter().copied());
                        }
                    }
                    if cur.len() > before {
                        fn_to_shaders.insert(fname.to_string(), cur);
                        changed = true;
                    }
                }
            }
        }

        // 3. Scan every production file in `src/recorder/` for unpinned `.kernel(` calls and
        //    `sg: 0` builds (which `kernel_sg` treats as unpinned).
        let mut recorder_files: Vec<_> = std::fs::read_dir(&recorder_dir)
            .expect("read src/recorder")
            .map(|e| e.expect("dir entry").path())
            .filter(|p| {
                p.is_file()
                    && p.extension().is_some_and(|e| e == "rs")
                    && !p.file_stem().unwrap().to_string_lossy().ends_with("_tests")
            })
            .collect();
        recorder_files.sort();
        assert!(
            !recorder_files.is_empty(),
            "no recorder files scanned — check CARGO_MANIFEST_DIR"
        );

        let mut found: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for path in &recorder_files {
            let file_name = path.file_name().unwrap().to_string_lossy().into_owned();
            let code = strip_line_comments(&std::fs::read_to_string(path).expect("read recorder"));
            for (mname, body) in split_fns(&code, Some("    ")) {
                // (a) Direct `.kernel(` calls.
                let mut search = 0;
                while let Some(rel) = body[search..].find(".kernel(") {
                    let call_start = search + rel;
                    let args_start = call_start + ".kernel(".len();
                    let mut depth = 1usize;
                    let mut pos = args_start;
                    for (off, ch) in body[args_start..].char_indices() {
                        match ch {
                            '(' => depth += 1,
                            ')' => {
                                depth -= 1;
                                if depth == 0 {
                                    pos = args_start + off;
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    let args_str = &body[args_start..pos];
                    let mut shaders =
                        extract_fp_add_shaders(args_str, &fp_add_stems, &fn_to_shaders);
                    if shaders.is_empty() {
                        let args = split_top_level_commas(args_str);
                        if let Some(&spv_arg) = args.get(1)
                            && !spv_arg.is_empty()
                            && spv_arg
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                            && let Some(stmt) = find_last_let_binding(&body[..call_start], spv_arg)
                        {
                            shaders.extend(extract_fp_add_shaders(
                                stmt,
                                &fp_add_stems,
                                &fn_to_shaders,
                            ));
                        }
                    }
                    for sh in shaders {
                        found
                            .entry(sh)
                            .or_default()
                            .insert(format!("{file_name}::{mname}"));
                    }
                    search = pos.saturating_add(1).min(body.len());
                }

                // (b) `sg: 0` struct fields passed to `kernel_sg` (0 means unpinned).
                let mut sg_search = 0;
                while let Some(rel) = body[sg_search..].find("sg: 0") {
                    let pos = sg_search + rel;
                    let after = body.as_bytes().get(pos + 5).copied();
                    if after.is_none_or(|b| !b.is_ascii_alphanumeric() && b != b'_') {
                        let slice_start = body[..pos]
                            .rfind("return ")
                            .map_or(0, |r| r + "return ".len());
                        for sh in extract_fp_add_shaders(
                            &body[slice_start..pos],
                            &fp_add_stems,
                            &fn_to_shaders,
                        ) {
                            found
                                .entry(sh)
                                .or_default()
                                .insert(format!("{file_name}::{mname} (sg: 0)"));
                        }
                    }
                    sg_search = (pos + 5).min(body.len());
                }
            }
        }

        let allowed: BTreeSet<&str> = ALLOWED_UNPINNED_FP_ADD.iter().map(|&(s, _)| s).collect();
        let unexpected: Vec<String> = found
            .iter()
            .filter(|&(&sh, _)| !allowed.contains(sh))
            .map(|(sh, sites)| format!("{sh} (at {sites:?})"))
            .collect();
        assert!(
            unexpected.is_empty(),
            "unpinned recorder build(s) of shader(s) with floating-point subgroupAdd \
             (OpGroupNonUniformFAdd): {unexpected:?} — pin them via kernel_sg/kernel_params, or \
             add them to ALLOWED_UNPINNED_FP_ADD with a reason"
        );
        let stale: Vec<&str> = allowed
            .iter()
            .copied()
            .filter(|sh| !found.contains_key(sh))
            .collect();
        assert!(
            stale.is_empty(),
            "stale entry in ALLOWED_UNPINNED_FP_ADD (now pinned or no longer uses \
             OpGroupNonUniformFAdd): {stale:?} — remove it from the allowlist"
        );
    }
}
