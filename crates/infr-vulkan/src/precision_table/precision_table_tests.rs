use super::*;

/// A row of `stems` with a reason, the rest empty.
fn row(stems: &'static [Stem]) -> Row {
    Row {
        stems,
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("a reason"),
    }
}

/// Two rows over four stems: the baseline each fault below is planted in.
fn clean() -> (Vec<Row>, Vec<&'static str>) {
    (
        vec![
            row(&[Stem::Prefix("gemm_")]),
            row(&[Stem::Exact("rope"), Stem::Exact("rope_f16")]),
        ],
        vec!["gemm_a", "gemm_b", "rope", "rope_f16"],
    )
}

#[test]
fn a_complete_table_has_no_problems() {
    let (table, stems) = clean();
    assert_eq!(check(&table, &stems), Vec::<String>::new());
}

#[test]
fn stems_match_by_exact_name_or_prefix() {
    assert!(Stem::Exact("rope").matches("rope"));
    assert!(!Stem::Exact("rope").matches("rope_f16"));
    assert!(Stem::Prefix("gemm_").matches("gemm_a"));
    assert!(!Stem::Prefix("gemm_").matches("gemm"));
}

#[test]
fn an_unmatched_stem_is_listed() {
    let (table, mut stems) = clean();
    stems.push("new_kernel");
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("no row covers: new_kernel"),
        "{problems:?}"
    );
}

#[test]
fn a_deleted_row_leaves_its_stems_unmatched() {
    let (mut table, stems) = clean();
    table.pop();
    let problems = check(&table, &stems);
    assert!(
        problems
            .iter()
            .any(|p| p.contains("no row covers: rope, rope_f16")),
        "{problems:?}"
    );
}

#[test]
fn a_row_matching_nothing_is_listed() {
    let (mut table, stems) = clean();
    table.push(row(&[Stem::Exact("deleted_kernel")]));
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("match no built stem: row 2"),
        "{problems:?}"
    );
}

#[test]
fn a_stem_two_rows_cover_is_listed() {
    let (mut table, stems) = clean();
    table.push(row(&[Stem::Exact("gemm_a")]));
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains("gemm_a (rows 0, 2)"), "{problems:?}");
}

#[test]
fn a_row_with_both_a_case_and_a_reason_is_listed() {
    let (mut table, stems) = clean();
    table[0].case = Some("a_case");
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("both a case and a reason"),
        "{problems:?}"
    );
}

#[test]
fn a_row_with_neither_a_case_nor_a_reason_is_listed() {
    let (mut table, stems) = clean();
    table[1].reason = None;
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("neither a case nor a reason"),
        "{problems:?}"
    );
    // A case alone is complete.
    table[1].case = Some("a_case");
    assert!(check(&table, &stems).is_empty());
}

#[test]
fn an_empty_stem_list_is_listed() {
    let (table, _) = clean();
    let problems = check(&table, &[]);
    assert!(
        problems.iter().any(|p| p.contains("ran over nothing")),
        "{problems:?}"
    );
}

#[test]
fn a_dead_matcher_in_a_live_row_is_listed() {
    let (mut table, stems) = clean();
    table[1].stems = &[
        Stem::Exact("rope"),
        Stem::Exact("rope_f16"),
        Stem::Exact("rope_removed"),
    ];
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("row 1 (Exact(\"rope_removed\"))"),
        "{problems:?}"
    );
}

#[test]
fn allowed_precisions_need_a_unit_and_no_repeats() {
    let (mut table, stems) = clean();
    table[0].allowed = &[F32_LINEAR];
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("names no compute unit"),
        "{problems:?}"
    );
    table[0].unit = Some(ComputeUnit::Fma);
    assert!(check(&table, &stems).is_empty());
    table[0].allowed = &[F32_LINEAR, F32_LINEAR];
    table[1].narrow = &[Store::F16, Store::F16];
    let problems = check(&table, &stems);
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(
        problems
            .iter()
            .any(|p| p.contains("precision") && p.contains("twice"))
    );
    assert!(problems.iter().any(|p| p.contains("store F16 twice")));
}

/// Every built kernel is covered by exactly one row, every row covers a built kernel, and
/// every row has a case or a reason, never both or neither. A kernel added to the build list
/// fails here until it has a row saying what it computes in.
#[test]
fn every_built_kernel_has_a_row() {
    let problems = check(TABLE, BUILT_STEMS);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// The descriptor an f16-operand cooperative-matrix GEMM declares, and an f32 one.
const F16_TILE: Precision = Precision::Linear {
    act: Act::F16,
    weight: Weight::F16 { exact: false },
    acc: Acc::F32,
};

fn tagged(kernel: &'static str, prec: Option<Precision>) -> infr_core::precision::DispatchTag {
    use infr_core::precision::{DispatchTag, OpRole, Part, Phase};
    DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Linear,
        op: "linear",
        graph: 0,
        index: 0,
        part: Part::Whole,
        prec,
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    }
}

fn one_row(unit: Option<ComputeUnit>, allowed: &'static [Precision]) -> Vec<Row> {
    vec![Row {
        unit,
        allowed,
        ..row(&[Stem::Exact("k")])
    }]
}

/// `check_tag` holds a declared order to its kernel's row: another order than the row's, or
/// any order on a kernel whose row states none, is an error. No declared order passes.
#[test]
fn a_declared_order_the_row_does_not_state_fails_the_check() {
    let with = |kernel, lanes: Option<usize>| infr_core::precision::DispatchTag {
        order: lanes.map(|n| ReduceOrder::Int8Lanes {
            order: int8_lanes(n, Term::ScaledThenMinusMin),
            form: Term::ScaledThenMinusMin.form(),
        }),
        ..tagged(kernel, Some(int8(Q8_PLAIN)))
    };
    let check = |kernel, lanes| check_tag(&with(kernel, lanes));
    check("native_mmv_mrow_q4k", Some(64)).unwrap();
    check("native_mmv_mrow_q4k", None).unwrap();
    check("native_mmv_mrow_q2k_m16", None).unwrap();
    for (kernel, lanes) in [("native_mmv_mrow_q4k", 16), ("native_mmv_mrow_q2k_m16", 64)] {
        let err = check(kernel, Some(lanes)).unwrap_err();
        assert!(err.contains("declared the order"), "{kernel}: {err}");
    }
}

/// The order the recorder declares for each int8 GEMV build it can pick is the one the table
/// states for that stem, none where the table states none, and the table states no order for
/// a stem the recorder cannot pick.
#[test]
fn the_recorders_int8_gemv_orders_are_the_tables() {
    use crate::recorder::{MmvO4, mmv_mrow_order, mmv_mrow_variant};
    use infr_core::DType;

    let mut declared = std::collections::BTreeSet::new();
    for dtype in [
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q8_0,
        DType::Q2K,
        DType::Q3K,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Iq4Nl,
        DType::Iq4Xs,
        DType::Q2_0,
        DType::Pq2_0,
    ] {
        // Bit 0: `mmv_mrow.m4`; bit 1: the four-output builds; bit 2: the packed Q4_K header;
        // bit 3: the one-row builds.
        for knobs in 0..16u32 {
            let o4 = MmvO4 {
                max_in_f: 0,
                all_widths: knobs & 2 != 0,
                m4: knobs & 1 != 0,
                q4k_packed_meta: knobs & 4 != 0,
                m1_decode: knobs & 8 != 0,
            };
            for (rows, res) in (1..=16).flat_map(|r| [(r, false), (r, true)]) {
                let Some((stem, _, outs)) = mmv_mrow_variant(dtype, rows, 4096, res, o4) else {
                    continue;
                };
                let row = row_of(TABLE, stem).unwrap();
                let order = mmv_mrow_order(dtype, outs).map(|(order, _)| order);
                assert_eq!(order, row.order_of(stem), "{stem} rows={rows} outs={outs}");
                if order.is_some() {
                    declared.insert(stem);
                }
            }
        }
        // The one dispatch over all rows that `linear_mmv_mrow_chunked_at` records.
        if let Some((stem, _)) = crate::kernels::native_mmv_mrow_row_tiles_spv(dtype) {
            let order = mmv_mrow_order(dtype, 2).map(|(order, _)| order);
            assert!(order.is_some(), "{stem}: no order declared");
            assert_eq!(order, row_of(TABLE, stem).unwrap().order_of(stem), "{stem}");
            declared.insert(stem);
        }
    }
    let mut stated: Vec<&str> = TABLE
        .iter()
        .flat_map(|row| {
            row.orders
                .iter()
                .flat_map(|(_, stems)| stems.iter().copied())
        })
        .collect();
    stated.sort_unstable();
    assert_eq!(stated, declared.into_iter().collect::<Vec<_>>());
}

#[test]
fn every_rows_allowed_descriptors_fit_its_unit() {
    let problems = rule_violations(TABLE);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert!(
        TABLE.iter().any(|r| !r.allowed.is_empty()),
        "no row allows anything: the rule checked nothing"
    );
}

#[test]
fn an_f32_descriptor_on_a_coopmat_row_is_a_violation() {
    let table = one_row(Some(ComputeUnit::Coopmat), &[F32_LINEAR]);
    let problems = rule_violations(&table);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains("Coopmat"), "{problems:?}");
    assert!(rule_violations(&one_row(Some(ComputeUnit::Coopmat), &[F16_TILE])).is_empty());
}

#[test]
fn each_unit_admits_its_own_operands_only() {
    let cases: [(ComputeUnit, Precision, bool); 8] = [
        (ComputeUnit::Fma, F32_LINEAR, true),
        (ComputeUnit::Fma, F16_TILE, false),
        (ComputeUnit::Coopmat, F16_TILE, true),
        (ComputeUnit::Coopmat, ATTN_F32, false),
        (ComputeUnit::Coopmat, ATTN_FLASH, true),
        (ComputeUnit::Dp4a, F32_LINEAR, false),
        (ComputeUnit::Fp8Coopmat, FP8, true),
        (ComputeUnit::Int8Coopmat, FP8, false),
    ];
    for (unit, prec, ok) in cases {
        assert_eq!(
            unit_admits(Some(unit), &prec).is_ok(),
            ok,
            "{unit:?} with {prec:?}"
        );
    }
    assert!(unit_admits(Some(ComputeUnit::Scalar), &F32_LINEAR).is_err());
    assert!(unit_admits(None, &F32_LINEAR).is_err());
}

#[test]
fn a_synthetic_f32_tag_on_a_coopmat_kernel_fails() {
    // The row lists the f32 descriptor, so only the unit can refuse it.
    let table = one_row(Some(ComputeUnit::Coopmat), &[F32_LINEAR]);
    let err = check_tag_in(&table, &tagged("k", Some(F32_LINEAR))).unwrap_err();
    assert!(err.contains("cannot run"), "{err}");
}

#[test]
fn a_tag_the_row_does_not_list_fails() {
    let table = one_row(Some(ComputeUnit::Coopmat), &[F16_TILE]);
    let err = check_tag_in(&table, &tagged("k", Some(F32_LINEAR))).unwrap_err();
    assert!(err.contains("does not allow"), "{err}");
    assert!(check_tag_in(&table, &tagged("k", Some(F16_TILE))).is_ok());
    assert!(check_tag_in(&table, &tagged("other", None)).is_err());
}

/// The real table: a coopmat GEMM tile refuses an f32 tag and takes an f16 one.
#[test]
fn a_real_coopmat_kernel_refuses_an_f32_tag() {
    let kernel = "native_gemm_warp_bf16";
    let row = row_of(TABLE, kernel).unwrap();
    assert_eq!(row.unit, Some(ComputeUnit::Coopmat));
    assert!(check_tag(&tagged(kernel, Some(F32_LINEAR))).is_err());
    assert!(check_tag(&tagged(kernel, Some(row.allowed[0]))).is_ok());
}

/// Every built stem's source, preprocessed by `glslc -E` under the flags it is built with,
/// uses the compute unit its row names.
#[test]
fn every_rows_compute_unit_is_the_scans() {
    assert_eq!(
        BUILT_ARGS.len(),
        BUILT_STEMS.len(),
        "a stem is built twice, or the argument list lost one"
    );
    let started = std::time::Instant::now();
    let scans = crate::shader_scan::scan_all(BUILT_ARGS);
    eprintln!(
        "scanned {} stems with glslc -E in {:.2?}",
        scans.len(),
        started.elapsed()
    );
    assert_eq!(scans.len(), BUILT_STEMS.len(), "a stem was not scanned");
    let problems = scan_disagreements(TABLE, &scans);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    let with_unit = scans.iter().filter(|(_, s)| !s.units.is_empty()).count();
    assert!(
        with_unit >= 20,
        "only {with_unit} stems use a unit: the scan reads nothing"
    );
}

/// A scan of real stems under their own defines: the preprocessor honours `-DBF16CM`.
#[test]
fn the_scan_follows_the_stems_defines() {
    let args = |stem: &str| {
        BUILT_ARGS
            .iter()
            .find(|(s, _)| *s == stem)
            .unwrap_or_else(|| panic!("no built stem {stem}"))
            .1
    };
    let bf16 = crate::shader_scan::scan_args(args("native_gemm_warp_bf16cm"));
    assert_eq!(bf16.half_types, ["bfloat16_t"]);
    let f16 = crate::shader_scan::scan_args(args("native_gemm_warp_bf16"));
    assert_eq!(f16.half_types, ["float16_t"]);
}

fn scanned(code: &str) -> Vec<(&'static str, crate::shader_scan::Scan)> {
    vec![("k", crate::shader_scan::scan_text(code))]
}

#[test]
fn a_coopmat_source_against_an_fma_row_is_a_disagreement() {
    let src = "coopmat<float16_t, S, 16, 16, U> a; c = coopMatMulAdd(a, b, c);";
    let fma = one_row(Some(ComputeUnit::Fma), &[]);
    let problems = scan_disagreements(&fma, &scanned(src));
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains("Coopmat"), "{problems:?}");
    let coopmat = one_row(Some(ComputeUnit::Coopmat), &[F16_TILE]);
    assert!(scan_disagreements(&coopmat, &scanned(src)).is_empty());
    // A row that names a unit the source does not use fails the other way.
    let plain = scanned("float x = a * b;");
    let problems = scan_disagreements(&coopmat, &plain);
    assert!(problems[0].contains("uses []"), "{problems:?}");
}

#[test]
fn a_bf16_descriptor_on_an_f16_coopmat_source_is_a_disagreement() {
    let src = "coopmat<float16_t, S, 16, 16, U> a; c = coopMatMulAdd(a, b, c);";
    let bf16 = one_row(Some(ComputeUnit::Coopmat), BF16_OPERAND);
    let problems = scan_disagreements(&bf16, &scanned(src));
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains("bfloat16_t"), "{problems:?}");
}

#[test]
fn a_tag_with_no_precision_fails_on_a_matrix_unit() {
    let coopmat = one_row(Some(ComputeUnit::Coopmat), &[F16_TILE]);
    let err = check_tag_in(&coopmat, &tagged("k", None)).unwrap_err();
    assert!(err.contains("declared no precision"), "{err}");
    for unit in [None, Some(ComputeUnit::Scalar), Some(ComputeUnit::Fma)] {
        assert!(check_tag_in(&one_row(unit, &[]), &tagged("k", None)).is_ok());
    }
}

/// The real table marks strictly the f32-weight router GEMV builds
/// (`native_gemv_f32*`) as router rows, every router row allows only `F32_WEIGHT_LINEAR`, and
/// non-router rows (`native_gemv_f16_anyk`, `native_gemm_fma_f32`, `native_q4k`,
/// `native_mmv_mrow_q4k`) are not marked.
#[test]
fn every_router_row_allows_only_f32_weights_and_activations() {
    let router_stems = [
        "native_gemv_f32",
        "native_gemv_f32_mo",
        "native_gemv_f32_mrow4_v4",
        "native_gemv_f32_mrow8",
        "native_gemv_f32_mrow8_v4",
        "native_gemv_f32_v4",
    ];
    for stem in router_stems {
        assert!(
            is_f32_router_kernel(stem),
            "{stem} should be a router kernel"
        );
        let row = row_of(TABLE, stem).unwrap();
        assert!(row.router, "{stem}");
        assert_eq!(row.allowed, &[F32_WEIGHT_LINEAR], "{stem}");
    }
    let mut built_router_stems: Vec<&str> = BUILT_STEMS
        .iter()
        .copied()
        .filter(|stem| is_f32_router_kernel(stem))
        .collect();
    built_router_stems.sort_unstable();
    assert_eq!(
        built_router_stems, router_stems,
        "unexpected built stems marked router in TABLE"
    );
    for stem in [
        "native_gemv_f16_anyk",
        "native_gemv_bf16_anyk",
        "native_q4k",
        "native_q8_0",
        "native_gemm_fma_f32",
        "native_gemm_mmq_q4k_xp",
        "native_mmv_mrow_q4k",
        "native_gemm_f16",
    ] {
        assert!(
            !is_f32_router_kernel(stem),
            "{stem} must not be marked a router kernel"
        );
    }
    for row in TABLE.iter().filter(|r| r.router) {
        assert!(row.is_f32_router(), "{row:?}");
    }
}

/// A row marked `router: true` that allows int8, f16, widened weights, or no
/// precision at all is rejected by `rule_violations`.
#[test]
fn a_router_row_allowing_non_f32_or_widened_weight_is_a_violation() {
    const INT8_ONLY: &[Precision] = &[int8(Q8_PLAIN)];
    const F16_ONLY: &[Precision] = &[F16_TILE];
    const WIDENED_ONLY: &[Precision] = &[F32_LINEAR];
    const MIXED: &[Precision] = &[F32_WEIGHT_LINEAR, int8(Q8_PLAIN)];
    let router_row = |unit, allowed| {
        vec![Row {
            unit,
            allowed,
            router: true,
            ..row(&[Stem::Exact("k")])
        }]
    };
    assert!(rule_violations(&router_row(Some(ComputeUnit::Fma), &[F32_WEIGHT_LINEAR])).is_empty());
    for (label, unit, allowed) in [
        ("int8", Some(ComputeUnit::Dp4a), INT8_ONLY),
        ("f16 coopmat", Some(ComputeUnit::Coopmat), F16_ONLY),
        ("widened weight", Some(ComputeUnit::Fma), WIDENED_ONLY),
        ("mixed f32 and int8", Some(ComputeUnit::Fma), MIXED),
        ("empty allowed", Some(ComputeUnit::Fma), &[][..]),
    ] {
        let problems = rule_violations(&router_row(unit, allowed));
        assert!(
            problems.iter().any(|p| p.contains("marked router")),
            "{label}: {problems:?}"
        );
    }
}

/// `check_tag` accepts an f32 router on `native_gemv_f32_v4` (exempt) and a dense
/// f32 Linear on `native_gemv_f32_v4` (not exempt), and rejects a router declared int8 (on
/// either a router kernel or an int8 kernel) and a mismatched `router_row` flag.
#[test]
fn check_tag_enforces_router_precision_and_flag() {
    use infr_core::precision::{DispatchTag, OpRole, Part, Phase};
    let mk = |role, kernel, prec, router_row| DispatchTag {
        phase: Phase::Prefill,
        role,
        op: if role == OpRole::Router {
            "MoeRoute"
        } else {
            "Linear"
        },
        graph: 0,
        index: 0,
        part: Part::Whole,
        prec: Some(prec),
        rounds: None,
        kv: None,
        kernel,
        router_row,
        order: None,
    };
    // Valid f32 router: passes check_tag and is exempt.
    let router_f32 = mk(
        OpRole::Router,
        "native_gemv_f32_v4",
        F32_WEIGHT_LINEAR,
        true,
    );
    assert!(check_tag(&router_f32).is_ok());
    assert!(router_f32.is_router_exempt());
    // Valid dense f32 Linear on the same kernel: passes check_tag and is NOT exempt.
    let dense_f32 = mk(
        OpRole::Linear,
        "native_gemv_f32_v4",
        F32_WEIGHT_LINEAR,
        true,
    );
    assert!(check_tag(&dense_f32).is_ok());
    assert!(!dense_f32.is_router_exempt());
    // Router declared int8 on a router kernel: fails check_tag.
    let router_int8_on_f32 = mk(OpRole::Router, "native_gemv_f32_v4", int8(Q8_PLAIN), true);
    assert!(check_tag(&router_int8_on_f32).is_err());
    // Router declared int8 on an int8 kernel: fails check_tag.
    let router_int8_on_dp4a = mk(
        OpRole::Router,
        "native_mmv_mrow_q4_0",
        int8(Q8_PLAIN),
        false,
    );
    let err = check_tag(&router_int8_on_dp4a).unwrap_err();
    assert!(err.contains("ran as router with non-f32"), "{err}");
    // Forged `router_row: true` on a non-router kernel: fails check_tag.
    let forged = mk(
        OpRole::Router,
        "native_gemm_fma_f32",
        F32_WEIGHT_LINEAR,
        true,
    );
    let err = check_tag(&forged).unwrap_err();
    assert!(err.contains("router_row=true"), "{err}");
}

/// The newly declared kernels (`deltanet_prep*`, `lightning_indexer*`, `hyper_*`, and the eager
/// `native_gemm_ab_*` helpers) pass `check_tag` under their table descriptors and fail under a
/// wrong precision or an undeclared matrix tag.
#[test]
fn declared_deltanet_prep_indexer_hyper_and_ab_gemm_tags_match_table() {
    use infr_core::DType;
    use infr_core::precision::{DispatchTag, OpRole, Part, Phase};
    let attn_tag = |kernel, prec| DispatchTag {
        role: OpRole::Attention,
        op: "Attention",
        ..tagged(kernel, prec)
    };
    let staged_f16 = crate::precision::f16_operand(DType::F32);
    for stem in ["deltanet_prep", "deltanet_prep_strided"] {
        assert!(check_tag(&tagged(stem, Some(staged_f16))).is_ok(), "{stem}");
        assert!(check_tag(&tagged(stem, None)).is_err(), "{stem}");
        assert!(
            check_tag(&tagged(stem, Some(F32_LINEAR))).is_err(),
            "{stem}"
        );
    }
    for stem in [
        "lightning_indexer",
        "lightning_indexer_mask",
        "lightning_indexer_cand_src",
        "lightning_indexer_cand_dst",
    ] {
        assert!(
            check_tag(&attn_tag(stem, Some(ATTN_F32_Q))).is_ok(),
            "{stem}"
        );
        assert!(
            check_tag(&attn_tag(stem, Some(ATTN_FLASH))).is_err(),
            "{stem}"
        );
    }
    for stem in [
        "hyper_mix",
        "hyper_mix_gates",
        "hyper_mix_indep",
        "hyper_pre",
        "hyper_pre_gated",
        "hyper_post",
        "hyper_post_indep",
        "hyper_post_gated",
    ] {
        assert!(
            check_tag(&tagged(stem, Some(F32_WEIGHT_LINEAR))).is_ok(),
            "{stem}"
        );
        assert!(
            check_tag(&tagged(stem, Some(F32_LINEAR))).is_err(),
            "{stem}"
        );
        assert!(check_tag(&tagged(stem, Some(F16_TILE))).is_err(), "{stem}");
    }
    for stem in ["native_gemm_ab_f16", "native_gemm_warp_ab_f16"] {
        assert!(
            check_tag(&tagged(
                stem,
                Some(crate::precision::f16_operand(DType::F16))
            ))
            .is_ok(),
            "{stem}"
        );
        assert!(check_tag(&tagged(stem, None)).is_err(), "{stem}");
        assert!(
            check_tag(&tagged(stem, Some(F32_LINEAR))).is_err(),
            "{stem}"
        );
    }
    let ab_f32 = DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Linear,
        op: "Linear",
        graph: 0,
        index: 0,
        part: Part::Whole,
        prec: Some(F32_WEIGHT_LINEAR),
        rounds: None,
        kv: None,
        kernel: "native_gemm_ab_f32",
        router_row: false,
        order: None,
    };
    assert!(check_tag(&ab_f32).is_ok());
    assert!(check_tag(&tagged("native_gemm_ab_f32", Some(F32_LINEAR))).is_err());
    assert!(check_tag(&tagged("native_gemm_ab_f32", Some(F16_TILE))).is_err());
}
