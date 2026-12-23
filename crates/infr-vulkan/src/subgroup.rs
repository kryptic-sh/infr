//! The subgroup width a pipeline is pinned to, and the wave64 path's constants.

/// `constant_id` of `W64` in `shaders/wave64.glsl`.
pub(crate) const WAVE64_SPEC_ID: u32 = 1000;

/// The subgroup width the wave64 path pins every pipeline to.
pub(crate) const WAVE64_WIDTH: u32 = 64;

/// How a pipeline's subgroup is pinned: `requiredSubgroupSize`, and whether it is created with
/// `REQUIRE_FULL_SUBGROUPS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubgroupPin {
    pub size: u32,
    pub full: bool,
}

/// The [`SubgroupPin`] for a kernel that asked for `required_sg`, or `None` to leave the width to
/// the driver.
///
/// On the wave64 path every pipeline pins [`WAVE64_WIDTH`], whatever it asked for, and asks for
/// full subgroups wherever the spec allows it (a literal `local_size_x` that is a multiple of 64,
/// VUID-02759): there every subgroup holds 64 invocations, which `wave64.glsl` splits into two
/// 32-lane halves. A workgroup of at most 32 invocations cannot ask for it; `wave64.glsl` runs such
/// a workgroup as one subgroup, which `VulkanBackend::new_with` checks once per device
/// (`caps::check_wave64_layout`).
pub(crate) fn subgroup_pin(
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
        // over `gl_SubgroupSize` and walk `gl_NumSubgroups` partials (handling 8/16/32/64 natively).
        const WIDTH_AGNOSTIC: &[&str] = &[
            "moe_topk",
            "spec_probe",
            "wave64_probe",
            "native_bf16_sgrot",
            "native_mrow_bf16_sgrot",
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
            // there, with `W64` off (`crate::spec::Shape::constants`).
            let emulated = [(crate::spec::SG_SPEC_ID, crate::spec::EMULATED_WIDTH)];
            let local = crate::spirv::local_size_with(&spv, &emulated)
                .unwrap_or_else(|| panic!("{name}: no readable LocalSize"));
            let invocations: u32 = local.iter().product();
            assert!(
                invocations <= WHOLE_MAX || local[0].is_multiple_of(64),
                "{name}: workgroup {local:?} is neither at most {WHOLE_MAX} invocations nor 64-aligned \
                 in x, so wave64.glsl can neither run it as one subgroup nor ask for full ones"
            );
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
}
