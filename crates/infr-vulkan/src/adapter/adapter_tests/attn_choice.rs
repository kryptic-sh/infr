//! Which attention tier, kernel and split-K chunk a shape takes.

use super::*;

/// The non-FA coopmat tier's score tile is bound whole, so a chunk whose tile or split-K
/// partials exceed one binding must not take it, and must take split-K rather than the
/// scalar `attn_kv`. For 16 heads and a 1024-row chunk the largest 256-aligned depth that
/// fits a 4 GiB range is 65,280 keys; 65,536 does not.
#[test]
fn the_nonfa_tier_is_refused_past_one_bindings_range() {
    const RANGE: u64 = u32::MAX as u64;
    assert!(nonfa_scratch_fits(16, 1024, 65_280, 256, 4, RANGE));
    assert!(!nonfa_scratch_fits(16, 1024, 65_536, 256, 4, RANGE));
    assert!(nonfa_scratch_fits(24, 1024, 43_520, 256, 4, RANGE));
    assert!(!nonfa_scratch_fits(24, 1024, 43_776, 256, 4, RANGE));
    // The boundary is the byte count against the range, to the byte.
    let (scores, partials) = nonfa_scratch_bytes(16, 1024, 32_768, 256, 4);
    assert!(nonfa_scratch_fits(
        16,
        1024,
        32_768,
        256,
        4,
        scores.max(partials) as u64
    ));
    assert!(!nonfa_scratch_fits(
        16,
        1024,
        32_768,
        256,
        4,
        scores.max(partials) as u64 - 1
    ));
    // The split-K partials are the larger buffer for a short, tall chunk.
    let (scores, partials) = nonfa_scratch_bytes(64, 4096, 256, 512, 4);
    assert!(partials > scores);
    assert!(!nonfa_scratch_fits(
        64,
        4096,
        256,
        512,
        4,
        partials as u64 - 1
    ));
}

/// A chunk the non-FA tier refuses takes the 512-key split-K chunk where its partials fit one
/// binding, and the next power of two where they do not: 1024 rows of 16 heads from 130,561
/// keys (the 512 chunk's partials reach 2^32 bytes there) and of 24 heads from 87,041.
#[test]
fn a_refused_nonfa_chunk_keeps_its_split_k_partials_bindable() {
    const RANGE: u64 = u32::MAX as u64;
    let partials =
        |span: usize, nh: usize, chunk: usize| (1024 * nh * span.div_ceil(chunk) * 256 * 4) as u64;
    assert_eq!(
        nonfa_refused_split_chunk(130_560, 1024, 16, 256, RANGE),
        512
    );
    assert_eq!(nonfa_refused_split_chunk(87_040, 1024, 24, 256, RANGE), 512);
    assert_eq!(nonfa_refused_split_chunk(65_536, 1024, 16, 256, RANGE), 512);
    for (span, nh) in [(130_561, 16), (130_816, 16), (87_041, 24), (87_296, 24)] {
        assert!(partials(span, nh, 512) > RANGE, "{span}: 512 overflows");
        let chunk = nonfa_refused_split_chunk(span, 1024, nh, 256, RANGE);
        assert_eq!(chunk, 1024, "{span}");
        assert!(partials(span, nh, chunk) <= RANGE, "{span}");
    }
    // Past what the largest chunk binds there is nothing larger to take.
    assert_eq!(
        nonfa_refused_split_chunk(300_000, 1024, 16, 256, RANGE),
        ATTN_PARTIAL_MAX_CHUNK
    );
}

/// Band 1: 1024 rows of 16 heads at head dim 512, 130,049 to 130,816 keys. The f32 tile and
/// split-K's partials (largest chunk 1024) both overflow a 4 GiB binding, the f16 tile binds,
/// and main ran it, so it takes the f16 tile.
#[test]
fn the_hd512_band_that_split_k_cannot_bind_takes_the_f16_tile() {
    const RANGE: u64 = u32::MAX as u64;
    let route = |kv| nonfa_route(16, 1024, kv, 512, kv, false, RANGE);
    for kv in [130_049, 130_500, 130_816] {
        assert_eq!(route(kv), NonfaRoute::NonfaF16, "{kv}");
    }
    // Either side of the band: split-K binds below it, nothing binds above it.
    assert_eq!(route(70_000), NonfaRoute::SplitK);
    assert_eq!(route(130_817), NonfaRoute::AttnKv);
}

/// Band 2: a refused 64-row chunk of 16 heads past 1,048,576 keys, where the chunk count cap
/// leaves split-K no chunk it can stage, up to the f16 tile's ceiling (2,096,896 keys), takes
/// the f16 tile. A span within one chunk (a sliding window on a full-context cache), which
/// split-K declines, takes it too; the rest keep their routes.
#[test]
fn the_chunks_past_a_million_keys_take_the_f16_tile() {
    const RANGE: u64 = u32::MAX as u64;
    let route = |rows, kv, span| nonfa_route(16, rows, kv, 256, span, false, RANGE);
    for kv in [1_048_577, 1_500_000, 2_096_896] {
        assert_eq!(route(64, kv, kv), NonfaRoute::NonfaF16, "{kv}");
    }
    assert_eq!(route(64, 1_048_576, 1_048_576), NonfaRoute::SplitK);
    assert_eq!(route(64, 2_097_152, 2_097_152), NonfaRoute::AttnKv);
    assert_eq!(route(64, 1_100_000, 512), NonfaRoute::NonfaF16);
    // The 4-byte tile where it binds, split-K where only it does.
    assert_eq!(route(1024, 65_280, 65_280), NonfaRoute::Nonfa);
    assert_eq!(route(1024, 65_536, 65_536), NonfaRoute::SplitK);
    assert_eq!(route(1024, 130_816, 130_816), NonfaRoute::SplitK);
    // The rows-batched tier's fixed chunk is what split-K takes there.
    assert_eq!(
        nonfa_route(16, 1024, 65_536, 128, 65_536, true, RANGE),
        NonfaRoute::SplitK
    );
}

/// Past both caps (the f16 tile does not bind and split-K's chunk count cap leaves it no chunk
/// it can stage: 64 rows of 16 heads past 2,096,896 keys) the chunk is an error, as on main;
/// any route that runs, or a split-K decline within the chunk bound, is not.
#[test]
fn a_chunk_no_tile_or_split_k_can_take_is_an_error() {
    const RANGE: u64 = u32::MAX as u64;
    let kv = 2_097_152;
    let route = nonfa_route(16, 64, kv, 256, kv, false, RANGE);
    assert_eq!(route, NonfaRoute::AttnKv);
    let chunk = split_k_chunk_count_cap(kv, nonfa_refused_split_chunk(kv, 64, 16, 256, RANGE));
    assert!(chunk > ATTN_PARTIAL_MAX_CHUNK);
    assert!(nonfa_unserved(Some(route), chunk, ATTN_PARTIAL_MAX_CHUNK));
    // Within split-K's chunk bound the scalar tier stays, as before.
    assert!(!nonfa_unserved(Some(route), 512, ATTN_PARTIAL_MAX_CHUNK));
    for ran in [NonfaRoute::Nonfa, NonfaRoute::SplitK, NonfaRoute::NonfaF16] {
        assert!(!nonfa_unserved(Some(ran), chunk, ATTN_PARTIAL_MAX_CHUNK));
    }
    assert!(!nonfa_unserved(None, chunk, ATTN_PARTIAL_MAX_CHUNK));
}

/// A tall hd256 chunk the non-FA tier refuses (no ring, no short cache, no canvas) takes the
/// split-K tier with the fixed chunk, at every row count; a chunk it takes does not.
#[test]
fn a_refused_tall_nonfa_shape_takes_split_k_not_attn_kv() {
    const RANGE: u64 = u32::MAX as u64;
    let too_big = !nonfa_scratch_fits(16, 1024, 65_536, 256, 4, RANGE);
    assert!(too_big);
    assert!(split_k_forced(1024, false, false, false, too_big));
    assert!(split_k_fixed_chunk(1024, false, false, too_big));
    let too_big = !nonfa_scratch_fits(16, 1024, 65_280, 256, 4, RANGE);
    assert!(!too_big);
    assert!(!split_k_forced(1024, false, false, false, too_big));
    assert!(!split_k_fixed_chunk(1024, false, false, too_big));
    // Few rows keep split-K with the adaptive chunk, as before.
    assert!(split_k_forced(8, false, false, false, false));
    assert!(!split_k_fixed_chunk(8, false, false, true));
}

/// The measured flash-prefill boundary at a 32k depth (`attn_flash.min_head_rows` = 64,
/// `attn_flash.min_kv_deep` = 8192): 8 query rows of an 8-KV-head model take the flash tier
/// and win 8-10% on it, the same rows of a 4-KV-head one (32 tiles) stay on the split-K
/// partial because flash loses 11% there, and 16 rows of that model take it and win 12%. A
/// 24-row floor (`attn_flash.min_rows`' old default) would refuse all four of the first three
/// cases, which is what the depth sweep found. Overriding `attn_flash.min_head_rows` and
/// `attn_flash.min_kv_deep` shifts the respective thresholds.
#[test]
fn the_flash_prefill_tier_turns_over_with_kv_head_parallelism() {
    let mut t = crate::tuning::tests::fixture_tuning("unknown");
    // Dense: 8 KV heads.
    assert!(flash_prefill_covers(8, 8, 32_008, &t));
    assert!(flash_prefill_covers(16, 8, 32_000, &t));
    // Few KV heads: 8 rows are 32 tiles, short of the floor; 16 rows are 64.
    assert!(!flash_prefill_covers(8, 4, 32_000, &t));
    assert!(flash_prefill_covers(16, 4, 32_000, &t));
    // The shallow cache keeps the split-K partial whatever the row count.
    assert!(!flash_prefill_covers(16, 8, 8_191, &t));
    assert!(flash_prefill_covers(16, 8, 8_192, &t));
    // 64+ rows always take flash (the historical rule), and the row floor still applies.
    assert!(flash_prefill_covers(64, 4, 1_024, &t));
    assert!(!flash_prefill_covers(7, 32, 32_000, &t));
    // A tuning file that raises the row floor overrides it.
    t.flash_min_rows = 24;
    assert!(!flash_prefill_covers(16, 8, 32_000, &t));
    assert!(flash_prefill_covers(24, 8, 32_000, &t));
    // Tuning `attn_flash.min_head_rows` shifts the `rows * nkv` tile floor.
    t.flash_min_rows = 8;
    t.flash_min_head_rows = 32;
    assert!(flash_prefill_covers(8, 4, 32_000, &t));
    assert!(!flash_prefill_covers(8, 2, 32_000, &t));
    t.flash_min_head_rows = 128;
    assert!(!flash_prefill_covers(8, 8, 32_000, &t));
    assert!(flash_prefill_covers(16, 8, 32_000, &t));
    // Tuning `attn_flash.min_kv_deep` shifts the deep-kv floor (64+ rows remain unaffected).
    t.flash_min_head_rows = 64;
    t.flash_min_kv_deep = 4_096;
    assert!(!flash_prefill_covers(16, 8, 4_095, &t));
    assert!(flash_prefill_covers(16, 8, 4_096, &t));
    t.flash_min_kv_deep = 16_384;
    assert!(!flash_prefill_covers(16, 8, 8_192, &t));
    assert!(flash_prefill_covers(16, 8, 16_384, &t));
    assert!(flash_prefill_covers(64, 4, 1_024, &t));
}

/// An MTP-verify batch below the split-K row limit is never admitted to the coopmat flash
/// prefill, at any depth or floor: its rows have to bit-match the decode step's split-K
/// scoring. From the limit up (the MTP prime over a whole prompt) the route is unchanged.
#[test]
fn an_mtp_verify_batch_is_not_admitted_to_flash_prefill() {
    let mut t = crate::tuning::tests::fixture_tuning("unknown");
    // Lowered floors admit the few-row shapes too; verify is refused in every case.
    for (rows, min_rows) in [(16, 8), (8, 8), (4, 2)] {
        t.flash_min_rows = min_rows;
        t.flash_min_head_rows = 16;
        assert!(
            flash_prefill_admits(rows, 8, 32_000, false, &t),
            "{rows} rows"
        );
        assert!(
            !flash_prefill_admits(rows, 8, 32_000, true, &t),
            "{rows} rows, verify"
        );
    }
    let last = SPLIT_K_END_ROWS - 1;
    assert!(flash_prefill_admits(last, 8, 32_000, false, &t));
    assert!(!flash_prefill_admits(last, 8, 32_000, true, &t));
    // From the limit up flash admits at any depth, a verify batch included.
    assert!(flash_prefill_admits(SPLIT_K_END_ROWS, 8, 1_024, false, &t));
    assert!(flash_prefill_admits(SPLIT_K_END_ROWS, 8, 1_024, true, &t));
}

/// The non-coopmat flash tier (`attn_nc_fa`) refuses an MTP-verify batch below the split-K row
/// limit on the same terms as the coopmat one, and keeps one of `SPLIT_K_END_ROWS` rows or
/// more.
#[test]
fn an_mtp_verify_batch_is_not_admitted_to_nc_fa() {
    let t = crate::tuning::tests::fixture_tuning("unknown");
    let admits =
        |rows, mtp_verify| nc_fa_admits(rows, 8, 128, 32_000, false, false, false, mtp_verify, &t);
    let last = SPLIT_K_END_ROWS - 1;
    assert!(admits(16, false));
    assert!(!admits(16, true));
    assert!(admits(last, false));
    assert!(!admits(last, true));
    assert!(admits(SPLIT_K_END_ROWS, true));
}

/// `attn_nc_fa` takes the flash row floor with its own `attn_nc_fa.min_head_rows`: below
/// `SPLIT_K_END_ROWS` rows a shape stays on the split-K tier until `rows * nkv` clears it,
/// whatever the coopmat floor `attn_flash.min_head_rows` says, while that many rows or more
/// are admitted at any depth.
#[test]
fn nc_fa_admits_honors_its_own_min_head_rows() {
    let mut t = crate::tuning::tests::fixture_tuning("unknown");
    assert_eq!(t.flash_min_rows, 8);
    assert_eq!(t.attn_nc_fa_min_head_rows, 24);
    assert_eq!(t.flash_min_kv_deep, 8_192);

    // Default 24: one KV head is refused at 8, 16 and 23 rows and admitted from 24, and 8
    // rows of 4 KV heads are admitted.
    assert!(!nc_fa_admits(
        8, 1, 128, 8_192, false, false, false, false, &t
    ));
    assert!(!nc_fa_admits(
        16, 1, 128, 8_192, false, false, false, false, &t
    ));
    assert!(!nc_fa_admits(
        23, 1, 128, 8_192, false, false, false, false, &t
    ));
    assert!(nc_fa_admits(
        24, 1, 128, 8_192, false, false, false, false, &t
    ));
    assert!(nc_fa_admits(
        8, 4, 128, 8_192, false, false, false, false, &t
    ));
    // 64+ rows are admitted regardless of `nkv` or depth.
    assert!(nc_fa_admits(
        64, 1, 128, 1_024, false, false, false, false, &t
    ));

    // The coopmat floor does not move it either way.
    t.flash_min_head_rows = 1;
    assert!(!nc_fa_admits(
        16, 1, 128, 8_192, false, false, false, false, &t
    ));
    t.flash_min_head_rows = 128;
    assert!(nc_fa_admits(
        24, 1, 128, 8_192, false, false, false, false, &t
    ));

    // Lowered to 16: one KV head is admitted at 16 rows on a deep cache, still refused at 8
    // rows and below `attn_flash.min_kv_deep`.
    t.attn_nc_fa_min_head_rows = 16;
    assert!(nc_fa_admits(
        16, 1, 128, 8_192, false, false, false, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 1, 128, 8_192, false, false, false, false, &t
    ));
    assert!(!nc_fa_admits(
        16, 1, 128, 8_191, false, false, false, false, &t
    ));

    // Every other term refuses on its own: a canvas mask, a q8 KV cache, a head size that is
    // not a multiple of 4 or is past 512.
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, false, true, false, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 130, 8_192, false, false, false, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 516, 8_192, false, false, false, false, &t
    ));
    assert!(nc_fa_admits(
        8, 8, 512, 8_192, false, false, false, false, &t
    ));

    // Coopmat capability and explicit disable still refuse `nc_fa`.
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, true, false, false, false, &t
    ));
    t.attn_nc_fa_enabled = false;
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, false, false, false, false, &t
    ));
}

/// The `-DMLA_SG` tier is capability-gated at the point of use, not just by the backend's
/// device-level subgroup gate: a device whose subgroup range excludes the pinned width must
/// get the scalar two-pass builds, whose eight-way selector must in turn never hand a `sg`
/// name a scalar build's SPIR-V (kernels are cached by NAME, so a mismatch would poison the
/// cache entry for the whole process).
#[test]
fn mla_sg_tier_degrades_without_the_pinnable_width() {
    let mut caps = infr_core::backend::Capabilities::default();
    let t = crate::tuning::tests::fixture_tuning("unknown");
    assert!(t.mla_sg_enabled, "mla.sg_enabled defaults on");

    for (lo, hi) in [(32, 64), (64, 64), (8, 16)] {
        caps.subgroup_min = lo;
        caps.subgroup_max = hi;
        assert!(
            crate::kernels::mla_sg_tier(&t, &caps),
            "subgroup range [{lo}, {hi}] must take the parameterized subgroup tier"
        );
    }

    // Subgroup-size control absent (`(0, 0)`) degrades to the scalar builds.
    caps.subgroup_min = 0;
    caps.subgroup_max = 0;
    assert!(
        !crate::kernels::mla_sg_tier(&t, &caps),
        "subgroup range [0, 0] must degrade to the scalar builds"
    );

    // And the tuning parameter overrides a capable device.
    caps.subgroup_min = 32;
    caps.subgroup_max = 64;
    let t_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.sg_enabled=false")],
    );
    assert!(
        !crate::kernels::mla_sg_tier(&t_off, &caps),
        "mla.sg_enabled = false must force the scalar builds"
    );

    // Every (tier, rope, bias, sinks) build is distinct, and the `sg` axis only ever moves the name
    // onto an `mla_sg` one.
    let mut names = std::collections::HashSet::new();
    let mut modules = std::collections::HashSet::new();
    for sg in [false, true] {
        for rope in [
            crate::kernels::MlaRope::Plain,
            crate::kernels::MlaRope::FreqFactors,
            crate::kernels::MlaRope::NoRope,
        ] {
            for bias in [false, true] {
                for sinks in [false, true] {
                    let (name, spv) = crate::kernels::mla_kernel(sg, rope, bias, sinks);
                    assert_eq!(
                        name.starts_with("mla_sg"),
                        sg,
                        "{name} does not name the tier it was asked for"
                    );
                    assert!(!spv.is_empty(), "{name} has no SPIR-V");
                    assert!(names.insert(name), "duplicate MLA kernel name {name}");
                    assert!(
                        modules.insert(spv),
                        "{name} shares another build's SPIR-V — the -D variants collapsed"
                    );
                }
            }
        }
    }

    // Both `mla_sg` and `mla_sg_abs` specialize `P_SG` / `P_WARPS` to a 128-lane workgroup across
    // all valid `mla.sg_width` values (`4, 8, 16, 32, 64`).
    for (_, spv) in [
        crate::kernels::mla_kernel(true, crate::kernels::MlaRope::Plain, false, false),
        crate::kernels::mla_absorbed_kernel(true, false, false),
    ] {
        for sg in [4u32, 8, 16, 32, 64] {
            let params = crate::spec::KernelParams::multi(sg, 128 / sg);
            let constants = crate::spec::Shape::Params(params).constants(spv);
            crate::spec::check_constants_supplied(spv, &constants).unwrap();
            assert_eq!(
                crate::spirv::local_size_with(spv, &constants),
                Some([128, 1, 1]),
                "mla_sg specialized at sg={sg} must keep a 128-lane workgroup"
            );
        }
    }

    // `check_workgroup_size` refuses narrow `mla_sg` shapes whose `128 / sg` subgroups exceed
    // `maxComputeWorkgroupSubgroups` rather than silently shrinking `P_WG_X` below 128.
    let (_, mla_spv) =
        crate::kernels::mla_kernel(true, crate::kernels::MlaRope::Plain, false, false);
    let limits_16 = crate::caps::KernelLimits {
        push_constants: 128,
        workgroup_invocations: 1024,
        workgroup_size: [1024, 1024, 64],
        workgroup_count: [65_535; 3],
        workgroup_subgroups: 16,
        unrequired_subgroup_size: None,
    };
    assert!(
        !limits_16.admits(
            mla_spv,
            crate::spec::Shape::Params(crate::spec::KernelParams::multi(4, 128 / 4)),
            false,
        ),
        "(sg=4, warps=32) must be refused when workgroup_subgroups == 16"
    );
    assert!(
        limits_16.admits(
            mla_spv,
            crate::spec::Shape::Params(crate::spec::KernelParams::multi(8, 128 / 8)),
            false,
        ),
        "(sg=8, warps=16) fits workgroup_subgroups == 16"
    );
}

/// `mla.route` defaults to `single`, and `three_step` engages only for `Q8_0` `wk_b`/`wv_b`,
/// 16×16×16 f16 cooperative matrix support, a pinnable subgroup width of 32, and 32-aligned
/// `qk_nope_dim`/`kv_lora_rank`; any other dtype or capability falls back cleanly to `single`.
#[test]
fn mla_three_step_route_gates_on_tuning_dtype_and_caps() {
    use infr_core::DType;
    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        subgroup_min: 32,
        subgroup_max: 64,
        ..Default::default()
    };

    let t_default = crate::tuning::tests::fixture_tuning("unknown");
    assert_eq!(t_default.mla_route, crate::tuning::MlaRoute::Single);
    assert!(
        !crate::adapter::lower::attention_mla::mla_uses_three_step(
            &t_default,
            &caps,
            65_535,
            DType::Q8_0,
            DType::Q8_0,
            64,
            20,
            512,
            192,
            256,
        ),
        "default mla.route = single must not take three_step"
    );

    let t_three = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.route=three_step")],
    );
    assert_eq!(t_three.mla_route, crate::tuning::MlaRoute::ThreeStep);
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_three_step(
            &t_three,
            &caps,
            65_535,
            DType::Q8_0,
            DType::Q8_0,
            64,
            20,
            512,
            192,
            256,
        ),
        "three_step with Q8_0 weights and 16x16x16 f16 coopmat must engage"
    );

    // Non-Q8_0 weights fall back cleanly to single.
    for (wk, wv) in [
        (DType::F32, DType::F32),
        (DType::Q8_0, DType::F32),
        (DType::Q5_0, DType::Q4K),
    ] {
        assert!(
            !crate::adapter::lower::attention_mla::mla_uses_three_step(
                &t_three, &caps, 65_535, wk, wv, 64, 20, 512, 192, 256,
            ),
            "non-Q8_0 weights ({wk:?}, {wv:?}) must fall back to single"
        );
    }

    // Missing coopmat or wave64-only subgroup range still engages three_step through the
    // non-coopmat FMA batched-heads Q8_0 GEMM (not the coopmat warp GEMM).
    let mut no_cm = caps.clone();
    no_cm.coopmat_f16 = None;
    assert!(!crate::adapter::lower::attention_mla::mla_three_step_uses_coopmat(&no_cm));
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_three_step(
            &t_three,
            &no_cm,
            65_535,
            DType::Q8_0,
            DType::Q8_0,
            64,
            20,
            512,
            192,
            256,
        ),
        "no f16 coopmat engages three_step via the non-coopmat FMA GEMM"
    );

    let mut wave64 = caps.clone();
    wave64.subgroup_min = 64;
    wave64.subgroup_max = 64;
    assert!(!crate::adapter::lower::attention_mla::mla_three_step_uses_coopmat(&wave64));
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_three_step(
            &t_three,
            &wave64,
            65_535,
            DType::Q8_0,
            DType::Q8_0,
            64,
            20,
            512,
            192,
            256,
        ),
        "wave64-only subgroup range engages three_step via the non-coopmat FMA GEMM"
    );

    // Unaligned K dims fall back cleanly.
    assert!(
        !crate::adapter::lower::attention_mla::mla_uses_three_step(
            &t_three,
            &caps,
            65_535,
            DType::Q8_0,
            DType::Q8_0,
            64,
            20,
            512,
            100,
            256,
        ),
        "non-32-aligned qk_nope_dim must fall back to single"
    );

    // Every absorbed-core, q_rope, and batched-heads SPIR-V module loads and is distinct.
    let mut names = std::collections::HashSet::new();
    let mut modules = std::collections::HashSet::new();
    for sg in [false, true] {
        for bias in [false, true] {
            for sinks in [false, true] {
                let (name, spv) = crate::kernels::mla_absorbed_kernel(sg, bias, sinks);
                assert!(!spv.is_empty(), "{name} has no SPIR-V");
                assert!(names.insert(name), "duplicate name {name}");
                assert!(modules.insert(spv), "{name} collapsed SPIR-V");
            }
        }
    }
    for rope in [
        crate::kernels::MlaRope::Plain,
        crate::kernels::MlaRope::FreqFactors,
        crate::kernels::MlaRope::NoRope,
    ] {
        let (name, spv) = crate::kernels::mla_q_rope_kernel(rope);
        assert!(!spv.is_empty(), "{name} has no SPIR-V");
        assert!(names.insert(name), "duplicate name {name}");
        assert!(modules.insert(spv), "{name} collapsed SPIR-V");
    }
    for (rows, want_bm) in [(1, 16), (16, 16), (17, 32), (32, 32), (33, 64), (512, 64)] {
        let (name, spv, bm) = crate::kernels::native_gemm_warp_q8_batched_heads_spv(rows);
        assert_eq!(bm, want_bm, "rows={rows} picked wrong BM");
        assert!(!spv.is_empty(), "{name} has no SPIR-V");
    }
    let (fma_name, fma_spv, fma_bm) = crate::kernels::native_gemm_fma_q8_batched_heads_spv();
    assert_eq!(fma_name, "native_gemm_fma_q8_0_bh");
    assert_eq!(fma_bm, 64);
    assert!(!fma_spv.is_empty());
}

/// `arena_scratch` books zero scratch for `Op::Mla` under `mla.route=single` (or non-Q8_0
/// weights), and books `mla_q_abs` and `mla_lat_out` under `mla.route=three_step` with `Q8_0`
/// weights and coopmat.
#[test]
fn mla_three_step_arena_scratch_is_zero_on_single_and_sized_on_three_step() {
    use infr_core::DType;
    use infr_core::graph::{AttnMask, Graph, Op};
    use infr_core::tensor::TensorDesc;
    use std::collections::{HashMap, HashSet};

    let build_graph = |w_dt: DType| {
        let mut g = Graph::new();
        let (rows, kv, nh, nope, rope, lora, vhd) = (64usize, 128usize, 8usize, 64, 32, 128, 128);
        let q = g.input(TensorDesc::new(vec![rows * nh * (nope + rope)], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv * (lora + rope)], DType::F16));
        let wk = g.weight(TensorDesc::new(vec![nh * lora * nope], w_dt));
        let wv = g.weight(TensorDesc::new(vec![nh * vhd * lora], w_dt));
        let dst = g.output(TensorDesc::new(vec![rows * nh * vhd], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache: kc,
            wk_b: wk,
            wv_b: wv,
            dst,
            rows: rows as u32,
            kv_len: kv as u32,
            n_head: nh as u32,
            q_head_dim: (nope + rope) as u32,
            kv_lora_rank: lora as u32,
            qk_nope_dim: nope as u32,
            qk_rope_dim: rope as u32,
            v_head_dim: vhd as u32,
            scale: 1.0 / ((nope + rope) as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: 64,
            theta: 10_000.0,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        g
    };

    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        subgroup_min: 32,
        subgroup_max: 64,
        ..Default::default()
    };
    let vk = infr_core::config::VulkanCfg::default();
    let empty_add = HashMap::new();
    let empty_norm = HashMap::new();
    let empty_idx = HashMap::new();
    let empty_skip = HashSet::new();

    let run = |t: &crate::tuning::Tuning, g: &Graph| {
        let folds = crate::adapter::exl3_linear::Exl3Folds::plan(g, false, false, &empty_norm);
        let env = crate::adapter::arena_scratch::ArenaScratchEnv {
            caps: &caps,
            vk: &vk,
            tuning: t,
            max_shared: 65_536,
            max_x: 65_535,
            i8_coopmat_ready: false,
            i8cm_kq_ready: false,
            rmsnorm_q8_ok: false,
            rmsnorm_wide_q8_ok: false,
            rmsnorm_gate_q8_ok: false,
            add_rmsnorm_q8_ok: false,
            add_rmsnorm_wide_q8_ok: false,
            hadamard_q8_ok: false,
            hadamard_narrow_q8_ok: false,
            hadamard_s512_q8_ok: false,
            hadamard_s1024_q8_ok: false,
            deltanet_q8_ok: false,
            deltanet_q8_512_ok: false,
        };
        crate::adapter::arena_scratch::collect_extra_scratch_with(
            env,
            g,
            &folds,
            &empty_add,
            &empty_norm,
            &empty_idx,
            &empty_skip,
            false,
            |_| false,
            |_| false,
        )
    };

    let g_q8 = build_graph(DType::Q8_0);
    let g_f32 = build_graph(DType::F32);
    let t_single = crate::tuning::tests::fixture_tuning("unknown");
    let t_three = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.route=three_step")],
    );

    assert!(
        run(&t_single, &g_q8).extra.is_empty(),
        "single route must book zero MLA scratch"
    );
    assert!(
        run(&t_three, &g_f32).extra.is_empty(),
        "three_step with F32 weights must fall back to single with zero scratch"
    );
    let plan = run(&t_three, &g_q8);
    assert_eq!(
        plan.extra.len(),
        2,
        "three_step must book q_abs and lat_out"
    );
    let sizes: Vec<usize> = plan.extra.iter().map(|e| e.size).collect();
    assert_eq!(sizes, vec![64 * 8 * (128 + 32) * 4, 64 * 8 * 128 * 4]);
}

/// `mla.route=flash` engages the 576/512 cooperative-matrix flash core only for causal, unmasked,
/// non-wrapped 576/512 latent attention with enough shared memory, and falls back cleanly to the
/// absorbed `mla.comp` core on any other shape or feature; `arena_scratch` books the exact
/// single-split or multi-split flash buffers when engaged.
#[test]
fn mla_flash_core_gates_and_arena_scratch() {
    use infr_core::DType;
    use infr_core::graph::{AttnMask, Graph, Op};
    use infr_core::tensor::TensorDesc;
    use std::collections::{HashMap, HashSet};

    let t_flash = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.route=flash,attn_flash.splits=1")],
    );
    let t_flash_multi = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.route=flash,attn_flash.splits=4")],
    );
    let t_three = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.route=three_step")],
    );
    assert_eq!(t_flash.mla_route, crate::tuning::MlaRoute::Flash);

    let (name, spv) = crate::kernels::attn_flash_own_hd576_512_spv();
    assert_eq!(name, "attn_flash_own_bm16_hd576_512");
    assert!(!spv.is_empty());
    let (hf_name, hf_spv) = crate::kernels::attn_flash_own_hd576_512_hfold_spv();
    assert_eq!(hf_name, "attn_flash_own_bm16_hd576_512_hfold");
    assert!(!hf_spv.is_empty());
    for (gqa, sinks, want) in [
        (1, false, "attn_nc_fa_hd576_512"),
        (2, false, "attn_nc_fa_hd576_512_g2"),
        (4, false, "attn_nc_fa_hd576_512_g4"),
        (1, true, "attn_nc_fa_hd576_512_sinks"),
    ] {
        let (nc_name, nc_spv, bm) = crate::kernels::attn_nc_fa_hd576_512_spv(gqa, sinks);
        assert_eq!(nc_name, want);
        assert_eq!(bm, 16);
        assert!(!nc_spv.is_empty());
    }

    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        subgroup_min: 32,
        subgroup_max: 64,
        compute_units: 64,
        ..Default::default()
    };
    let mut no_cm = caps.clone();
    no_cm.coopmat_f16 = None;

    // Engaged for causal 576/512 with 64-row-padded cache capacity and >= 12,480 B shared.
    // At rows=19, nh=20: row_wg = 40 < hfold_wg = 38? No: 19*2 = 38 < 2*20 = 40 -> head_fold!
    // At rows=32, nh=20: row_wg = 40 < hfold_wg = 64 -> row-tiled!
    assert_eq!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            crate::recorder::MLA_FLASH_SHARED_BYTES,
            65_535,
            32,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::Causal,
            false,
            false,
        ),
        Some(crate::adapter::lower::attention_mla::MlaFlashCore {
            n_splits: 1,
            head_fold: false,
        })
    );
    assert_eq!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash_multi,
            &caps,
            crate::recorder::MLA_FLASH_SHARED_BYTES,
            65_535,
            32,
            512,
            20,
            512,
            64,
            512,
            &AttnMask::Causal,
            false,
            false,
        ),
        Some(crate::adapter::lower::attention_mla::MlaFlashCore {
            n_splits: 4,
            head_fold: false,
        })
    );
    // Low-row decode (rows=1, nh=20): head_fold engages (2 tiles vs 20) and raises splits via
    // fold_count at deep KV.
    let decode_deep = crate::adapter::lower::attention_mla::mla_uses_flash_core(
        &crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "mla.route=flash")]),
        &caps,
        crate::recorder::MLA_FLASH_SHARED_BYTES,
        65_535,
        1,
        16_384,
        20,
        512,
        64,
        16_384,
        &AttnMask::Causal,
        false,
        false,
    )
    .expect("decode 576/512 must engage head-folded flash");
    assert!(decode_deep.head_fold);
    assert!(
        decode_deep.n_splits > 8,
        "head-folded decode should raise splits past the 8-split prefill cap, got {}",
        decode_deep.n_splits
    );
    // Without coopmat, coopmat flash core is refused and non-coopmat attn_nc_fa takes over.
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &no_cm,
            65_536,
            65_535,
            32,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::Causal,
            false,
            false,
        )
        .is_none()
    );
    assert!(!crate::adapter::lower::attention_mla::mla_uses_nc_fa_core(
        &t_flash,
        &caps,
        crate::kernels::MLA_NC_FA_SHARED_BYTES,
        65_535,
        32,
        128,
        20,
        512,
        64,
        128,
        &AttnMask::Causal,
        false,
        false,
    ));
    assert!(crate::adapter::lower::attention_mla::mla_uses_nc_fa_core(
        &t_flash,
        &no_cm,
        crate::kernels::MLA_NC_FA_SHARED_BYTES,
        65_535,
        32,
        128,
        20,
        512,
        64,
        128,
        &AttnMask::Causal,
        false,
        false,
    ));
    assert!(crate::adapter::lower::attention_mla::mla_uses_nc_fa_core(
        &t_flash,
        &no_cm,
        crate::kernels::MLA_NC_FA_SHARED_BYTES,
        65_535,
        19,
        100,
        20,
        512,
        64,
        100,
        &AttnMask::SlidingWindow(64),
        false,
        true,
    ));
    assert!(!crate::adapter::lower::attention_mla::mla_uses_nc_fa_core(
        &t_flash,
        &no_cm,
        crate::kernels::MLA_NC_FA_SHARED_BYTES,
        65_535,
        19,
        128,
        20,
        512,
        64,
        128,
        &AttnMask::Causal,
        true,
        false,
    ));
    // Refused on three_step, wrong dims, non-causal mask, key_bias, sinks, wrapped/unpadded cache,
    // or insufficient shared memory.
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_three,
            &caps,
            65_536,
            65_535,
            16,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::Causal,
            false,
            false,
        )
        .is_none()
    );
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            65_536,
            65_535,
            16,
            128,
            20,
            256,
            64,
            128,
            &AttnMask::Causal,
            false,
            false,
        )
        .is_none()
    );
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            65_536,
            65_535,
            16,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::SlidingWindow(64),
            false,
            false,
        )
        .is_none()
    );
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            65_536,
            65_535,
            16,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::Causal,
            true,
            false,
        )
        .is_none()
    );
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            65_536,
            65_535,
            16,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::Causal,
            false,
            true,
        )
        .is_none()
    );
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            65_536,
            65_535,
            16,
            100,
            20,
            512,
            64,
            100, // kv_len=100 needs cache_cap_rows >= 128
            &AttnMask::Causal,
            false,
            false,
        )
        .is_none()
    );
    assert!(
        crate::adapter::lower::attention_mla::mla_uses_flash_core(
            &t_flash,
            &caps,
            crate::recorder::MLA_FLASH_SHARED_BYTES - 1,
            65_535,
            16,
            128,
            20,
            512,
            64,
            128,
            &AttnMask::Causal,
            false,
            false,
        )
        .is_none()
    );

    // Arena scratch: 5 buffers for single split (no po), 6 buffers for multi split (with po).
    // rows=35, nh=20 takes row-tiled (3*20=60 < 35*2=70) with mpad=48; rows=1 takes head_fold
    // with unpadded lat_rows=1; non-coopmat takes nc_fa with 3 buffers (q_abs, lat_out, q_abs_f16).
    let build_576_graph = |rows: usize, kv: usize| {
        let mut g = Graph::new();
        let (nh, nope, rope, lora, vhd) = (20usize, 192, 64, 512, 256);
        let q = g.input(TensorDesc::new(vec![rows * nh * (nope + rope)], DType::F32));
        let kc = g.input(TensorDesc::new(vec![kv * (lora + rope)], DType::F16));
        let wk = g.weight(TensorDesc::new(vec![nh * lora * nope], DType::Q8_0));
        let wv = g.weight(TensorDesc::new(vec![nh * vhd * lora], DType::Q8_0));
        let dst = g.output(TensorDesc::new(vec![rows * nh * vhd], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache: kc,
            wk_b: wk,
            wv_b: wv,
            dst,
            rows: rows as u32,
            kv_len: kv as u32,
            n_head: nh as u32,
            q_head_dim: (nope + rope) as u32,
            kv_lora_rank: lora as u32,
            qk_nope_dim: nope as u32,
            qk_rope_dim: rope as u32,
            v_head_dim: vhd as u32,
            scale: 1.0 / ((nope + rope) as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: (kv - rows) as u32,
            theta: 10_000.0,
            freq_factors: None,
            key_bias: None,
            sinks: None,
        });
        g
    };
    let vk = infr_core::config::VulkanCfg::default();
    let (empty_add, empty_norm, empty_idx, empty_skip) = (
        HashMap::new(),
        HashMap::new(),
        HashMap::new(),
        HashSet::new(),
    );
    let run = |t: &crate::tuning::Tuning, c: &infr_core::backend::Capabilities, g: &Graph| {
        let folds = crate::adapter::exl3_linear::Exl3Folds::plan(g, false, false, &empty_norm);
        let env = crate::adapter::arena_scratch::ArenaScratchEnv {
            caps: c,
            vk: &vk,
            tuning: t,
            max_shared: 65_536,
            max_x: 65_535,
            i8_coopmat_ready: false,
            i8cm_kq_ready: false,
            rmsnorm_q8_ok: false,
            rmsnorm_wide_q8_ok: false,
            rmsnorm_gate_q8_ok: false,
            add_rmsnorm_q8_ok: false,
            add_rmsnorm_wide_q8_ok: false,
            hadamard_q8_ok: false,
            hadamard_narrow_q8_ok: false,
            hadamard_s512_q8_ok: false,
            hadamard_s1024_q8_ok: false,
            deltanet_q8_ok: false,
            deltanet_q8_512_ok: false,
        };
        crate::adapter::arena_scratch::collect_extra_scratch_with(
            env,
            g,
            &folds,
            &empty_add,
            &empty_norm,
            &empty_idx,
            &empty_skip,
            false,
            |_| false,
            |_| false,
        )
    };
    let (rows, nh) = (35usize, 20usize);
    let g_row = build_576_graph(rows, 512);
    let mpad = rows.div_ceil(16) * 16; // 48
    let p1 = run(&t_flash, &caps, &g_row);
    assert_eq!(p1.extra.len(), 5);
    assert_eq!(
        p1.extra.iter().map(|e| e.size).collect::<Vec<_>>(),
        vec![
            rows * nh * 576 * 4,
            mpad * nh * 512 * 4,
            mpad * nh * 576 * 2,
            mpad * nh * 4,
            mpad * nh * 4,
        ]
    );
    let p4 = run(&t_flash_multi, &caps, &g_row);
    assert_eq!(p4.extra.len(), 6);
    assert_eq!(
        p4.extra.iter().map(|e| e.size).collect::<Vec<_>>(),
        vec![
            rows * nh * 576 * 4,
            mpad * nh * 512 * 4,
            mpad * nh * 576 * 2,
            4 * mpad * nh * 4,
            4 * mpad * nh * 4,
            4 * mpad * nh * 512 * 4,
        ]
    );
    // Head-folded decode (rows=1): unpadded lat_rows=1.
    let g_dec = build_576_graph(1, 512);
    let p_dec = run(&t_flash_multi, &caps, &g_dec);
    assert_eq!(p_dec.extra.len(), 6);
    assert_eq!(
        p_dec.extra.iter().map(|e| e.size).collect::<Vec<_>>(),
        vec![
            nh * 576 * 4,
            nh * 512 * 4,
            nh * 576 * 2,
            4 * nh * 4,
            4 * nh * 4,
            4 * nh * 512 * 4,
        ]
    );
    // Non-coopmat card: nc_fa books 3 buffers (q_abs, lat_out, q_abs_f16), unpadded.
    let p_nc = run(&t_flash, &no_cm, &g_row);
    assert_eq!(p_nc.extra.len(), 3);
    assert_eq!(
        p_nc.extra.iter().map(|e| e.size).collect::<Vec<_>>(),
        vec![
            rows * nh * 576 * 4,
            rows * nh * 512 * 4,
            rows * nh * 576 * 2
        ]
    );
}

/// `attn_flash.dequant`, `attn_flash.stage` and `attn_flash.kv_bda` are off by default (the
/// direct bound read), and each tuning parameter turns its mode on where the geometry, formats
/// and device shared-memory limit allow it; dequant wins over the stage, a 32 KB device rejects
/// staged/dequant builds (33,152 B at `BM=32`) and falls back to `Off`, and the BDA read only
/// takes the direct-read stage.
#[test]
fn flash_stage_modes_follow_tuning() {
    use crate::recorder::{FlashStage, flash_tile_shared_bytes};
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    let (q4, f16) = (DType::Q4_0, DType::F16);
    let (k32, k64) = (32 * 1024, 64 * 1024);
    let staged_bm32 = flash_tile_shared_bytes(32, true);
    assert_eq!(staged_bm32, 33_152);

    assert_eq!(flash_dequant_fmt(&def, true, k64, 128, q4, q4), None);
    assert_eq!(flash_stage_mode(&def, true, k64, None), FlashStage::Off);
    assert!(!flash_kv_bda(&def, FlashStage::Off));

    let on = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "attn_flash.dequant=true,attn_flash.stage=true,attn_flash.kv_bda=true",
        )],
    );
    assert_eq!(flash_dequant_fmt(&on, true, k64, 128, q4, q4), Some(q4));
    assert_eq!(flash_dequant_fmt(&on, false, k64, 128, q4, q4), None);
    assert_eq!(
        flash_dequant_fmt(&on, true, k64, 128, q4, DType::Q4_1),
        None
    );
    assert_eq!(
        flash_dequant_fmt(&on, true, k64, 128, DType::Q8_0, DType::Q8_0),
        Some(DType::Q8_0)
    );
    assert_eq!(
        flash_dequant_fmt(&on, true, k64, 128, DType::Iq4Nl, DType::Iq4Nl),
        Some(DType::Iq4Nl)
    );
    assert_eq!(
        flash_dequant_fmt(&on, true, k32, 256, DType::Q8_0, DType::Q8_0),
        Some(DType::Q8_0)
    );
    assert_eq!(
        flash_dequant_fmt(&on, true, k32, 256, DType::Iq4Nl, DType::Iq4Nl),
        Some(DType::Iq4Nl)
    );
    assert_eq!(
        flash_dequant_fmt(&on, true, k64, 128, DType::Bf16, DType::Bf16),
        None
    );
    assert_eq!(flash_dequant_fmt(&on, true, k64, 128, f16, f16), None);
    assert_eq!(
        flash_stage_mode(&on, true, k64, Some(q4)),
        FlashStage::Dequant(q4)
    );
    assert_eq!(flash_stage_mode(&on, true, k64, None), FlashStage::Stage);
    assert_eq!(flash_stage_mode(&on, false, k64, None), FlashStage::Off);
    // On a 32 KB device (and one byte below the 33,152 B staged BM=32 need), both
    // dequant-in-flash and f16 staging are rejected for hd=128 so the adapter runs the f16
    // prepass and unstaged BM=32 (31,104 B). At exactly 33,152 B they are admitted.
    for small in [k32, staged_bm32 - 1] {
        assert_eq!(flash_dequant_fmt(&on, true, small, 128, q4, q4), None);
        assert_eq!(flash_stage_mode(&on, true, small, None), FlashStage::Off);
    }
    assert_eq!(
        flash_dequant_fmt(&on, true, staged_bm32, 128, q4, q4),
        Some(q4)
    );
    // hd=256 dequant-in-flash needs 12,480 B (fits 32 KB devices).
    let hd256_deq = crate::recorder::flash_hd256_deq_shared_bytes();
    assert_eq!(hd256_deq, 12_480);
    assert_eq!(
        flash_dequant_fmt(&on, true, hd256_deq - 1, 256, q4, q4),
        None
    );
    assert_eq!(
        flash_dequant_fmt(&on, true, hd256_deq, 256, q4, q4),
        Some(q4)
    );
    assert_eq!(flash_dequant_fmt(&on, true, k32, 256, q4, q4), Some(q4));
    assert_eq!(
        flash_stage_mode(&on, true, staged_bm32, None),
        FlashStage::Stage
    );
    assert!(flash_kv_bda(&on, FlashStage::Off));
    assert!(!flash_kv_bda(&on, FlashStage::Stage));
    assert!(!flash_kv_bda(&on, FlashStage::Dequant(q4)));
}

/// `attn_flash_cm8` runs only at the head dims it is built for, and only where the device's shared
/// memory holds the build: a byte less, or the 16 KiB Vulkan guarantees, leaves the prefill to
/// `attn_nc_fa`.
#[test]
fn flash_cm8_needs_its_head_dim_and_its_shared_memory() {
    for hd in [128, 256] {
        let need = crate::kernels::flash_cm8_shared_bytes(hd).expect("a build");
        assert!(crate::kernels::flash_cm8_admits(hd, need), "hd {hd}");
        assert!(crate::kernels::flash_cm8_admits(hd, 64 * 1024), "hd {hd}");
        assert!(!crate::kernels::flash_cm8_admits(hd, need - 1), "hd {hd}");
        assert!(!crate::kernels::flash_cm8_admits(hd, 16 * 1024), "hd {hd}");
    }
    for hd in [64, 192, 512] {
        assert!(!crate::kernels::flash_cm8_admits(hd, u32::MAX), "hd {hd}");
    }
}

/// The adapter's shared-memory gate (`flash_shared_admits`) skips coopmat flash cleanly when
/// even the smallest tile for the head dim does not fit: hd<=128 needs `BM=32`'s 31,104 B, while
/// hd=256's `BM=16` accumulator-O build needs 9,408 B (inside every 32 KB device).
#[test]
fn flash_shared_memory_gate_skips_tiny_devices() {
    let min = crate::recorder::flash_min_shared_bytes();
    assert_eq!(min, 31_104);
    assert!(!flash_shared_admits(128, 16 * 1024));
    assert!(!flash_shared_admits(128, min - 1));
    assert!(flash_shared_admits(128, min));
    assert!(flash_shared_admits(128, 32 * 1024));
    assert!(flash_shared_admits(128, 64 * 1024));
    let hd256 = crate::recorder::flash_hd256_tile_shared_bytes();
    assert_eq!(hd256, 9_408);
    assert!(!flash_shared_admits(256, 8 * 1024));
    assert!(!flash_shared_admits(256, hd256 - 1));
    assert!(flash_shared_admits(256, hd256));
    assert!(flash_shared_admits(256, 32 * 1024));
    assert!(flash_shared_admits(256, 64 * 1024));
}

/// The OLD static split-K chunk formula, spelled out inline (the else-branch decode/prefill
/// policy, before the count cap and before it moved to `infr_core::tier`). Kept as the
/// byte-identity reference for BOTH the shared `adaptive_chunk` policy and the count cap: a
/// re-tune of `ATTN_SPLIT` must face this literal.
fn old_static_chunk(span: usize) -> usize {
    (span / 32).clamp(64, 512)
}

/// #2 regression guard: the chunk-COUNT cap must NOT change `chunk` (and thus `n_chunks`, the
/// recorded dispatch) for any realistic span — it may only kick in above ~524k keys. AND it
/// must actually bound `n_chunks <= 1024` for the huge spans reachable under INFR_KV_OVERFLOW,
/// across every static branch's base chunk (the else formula, the ring/cap 512, the batched
/// 256). attn_combine.comp indexes `shared float wexp[1024]` by chunk, so >1024 is an OOB write.
#[test]
fn split_k_chunk_count_cap_is_identity_for_realistic_spans() {
    // The chunk follows span/32 from the 64 floor up to the kernel's stage bound (1024), so a
    // 32k span takes 1000-key chunks instead of saturating at 512 and doubling the partial
    // count (docs/backlog/short-turns-at-depth.md). The count cap stays identity for every
    // realistic span — it may only kick in past `ATTN_PARTIAL_MAX_CHUNK * 1024` keys — and
    // `n_chunks` must never exceed the 1024 `wexp[]` attn_combine indexes.
    let boundary = ATTN_PARTIAL_MAX_CHUNK * 1024;
    let mut spans: Vec<usize> = (1..=boundary).step_by(997).collect();
    spans.extend([
        1,
        2,
        63,
        64,
        2047,
        2048,
        16383,
        16384,
        // The old 512 ceiling's boundary: above this the chunk used to saturate.
        512 * 32 + 1,
        32000,
        32768,
        boundary - 1,
        boundary,
    ]);
    for span in spans {
        let chunk = infr_core::tier::adaptive_chunk(span, &ATTN_SPLIT);
        assert!(
            chunk <= ATTN_PARTIAL_MAX_CHUNK,
            "chunk {chunk} past the kernel's stage bound at span {span}"
        );
        // Below the cap the policy is the historical formula; at and above it the chunk keeps
        // growing instead of saturating at 512.
        let want = (span / 32).clamp(64, ATTN_PARTIAL_MAX_CHUNK);
        assert_eq!(chunk, want, "chunk policy drifted at span {span}");
        if span <= 512 * 32 {
            assert_eq!(
                chunk,
                (span / 32).clamp(64, 512),
                "span {span} moved below the old ceiling"
            );
        }
        let capped = split_k_chunk_count_cap(span, chunk);
        assert_eq!(
            chunk, capped,
            "cap changed chunk for realistic span {span}: {chunk} -> {capped}"
        );
        assert!(
            span.div_ceil(capped) <= 1024,
            "n_chunks OOB at span {span}: {}",
            span.div_ceil(capped)
        );
    }
}

/// An MTP-verify batch (`Graph::mtp_verify`) below the split-K row limit leaves the
/// rows-batched tier for the split-K path with the decode chunk floor, under every
/// `attn_mrows.mode`, at the row counts and depths where the tier admits an ordinary prefill.
#[test]
fn an_mtp_verify_batch_is_not_admitted_to_the_batched_attention_tier() {
    use crate::tuning::AttnMrowsMode as Mode;
    let t = crate::tuning::tests::fixture_tuning("unknown");
    for mode in [Mode::Auto, Mode::Force] {
        let tm = crate::tuning::Tuning {
            attn_mrows_mode: mode,
            ..t.clone()
        };
        let admits = |mtp_verify| {
            batched_attn_ok(
                tm.attn_mrows_min_rows,
                8,
                128,
                tm.attn_mrows_min_kv,
                usize::MAX,
                false,
                false,
                mtp_verify,
                &tm,
            )
        };
        assert!(admits(false), "{mode:?}: an ordinary prefill is admitted");
        assert!(!admits(true), "{mode:?}: a verify batch is not");
    }
    // From the split-K row limit up the batch keeps its route.
    assert!(batched_attn_ok(
        SPLIT_K_END_ROWS,
        8,
        128,
        t.attn_mrows_min_kv,
        usize::MAX,
        false,
        false,
        true,
        &t,
    ));
}

/// The rows-batched tier covers at most `ATTN_MROWS_CHUNK * ATTN_MAX_CHUNKS` keys; one key
/// more leaves it (to per-row split-K), under `attn_mrows.mode` `auto` and `force` alike, while
/// every other condition is held where it admits the tier.
#[test]
fn batched_attn_stops_at_its_chunk_count_bound() {
    use crate::tuning::AttnMrowsMode as Mode;
    let t = crate::tuning::tests::fixture_tuning("unknown");
    let bound = ATTN_MROWS_CHUNK * ATTN_MAX_CHUNKS;
    for mode in [Mode::Auto, Mode::Force] {
        let tm = crate::tuning::Tuning {
            attn_mrows_mode: mode,
            ..t.clone()
        };
        let ok = |kv_len| batched_attn_ok(16, 8, 128, kv_len, usize::MAX, false, false, false, &tm);
        assert!(ok(bound), "{mode:?}: at the bound");
        assert!(!ok(bound + 1), "{mode:?}: past the bound");
    }
    let off = crate::tuning::Tuning {
        attn_mrows_mode: Mode::Off,
        ..t.clone()
    };
    assert!(!batched_attn_ok(
        16,
        8,
        128,
        8192,
        usize::MAX,
        false,
        false,
        false,
        &off,
    ));
}

/// The rows-batched tier's floor widens to 8 rows exactly where the flash prefill refuses for
/// want of row-head tiles (`rows * nkv < attn_flash.min_head_rows`) and the head size is its
/// own: measured on Qwen3-30B-A3B (4 KV heads) at d=32000, 8 rows run 113.8 t/s on the per-row
/// split-K grid and 139.5 on this tier. Everything else keeps the `attn_mrows.min_rows`
/// (default 12) floor, so a model whose flash refusal has another cause (another head size, a
/// shallow cache) is untouched. Tuning `attn_mrows.{mode,min_rows,min_kv}` and
/// `attn_flash.min_head_rows` shifts those gates while `attn_mrows.mode` `off` / `force` remain
/// the explicit off/on escapes.
#[test]
fn batched_attn_admits_eight_rows_below_the_flash_head_floor() {
    use crate::tuning::AttnMrowsMode as Mode;
    let mut t = crate::tuning::tests::fixture_tuning("unknown");
    let force = crate::tuning::Tuning {
        attn_mrows_mode: Mode::Force,
        ..t.clone()
    };
    let off = crate::tuning::Tuning {
        attn_mrows_mode: Mode::Off,
        ..t.clone()
    };
    // The measured shape: 4 KV heads, hd 128, deep.
    assert!(batched_attn_ok(
        8,
        4,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    // 8 KV heads at 8 rows reach the flash floor (64 tiles): that tier takes them, so this one
    // keeps its 12-row floor and does not take a shape flash already won.
    assert!(!batched_attn_ok(
        8,
        8,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(batched_attn_ok(
        12,
        8,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    // Below 8 rows, at a shallow cache, or at another head size: unchanged.
    assert!(!batched_attn_ok(
        4,
        4,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(!batched_attn_ok(
        8,
        4,
        128,
        8_191,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(!batched_attn_ok(
        8,
        4,
        64,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    // 16 rows and 2 KV heads is 32 tiles too, and its row count already clears the old floor.
    assert!(batched_attn_ok(
        16,
        2,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));

    // `attn_mrows.mode = off` turns the tier off, `force` bypasses the heuristic.
    t.attn_mrows_mode = Mode::Off;
    assert!(!batched_attn_ok(
        16,
        8,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(!batched_attn_ok(
        8,
        4,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(batched_attn_ok(
        4,
        8,
        128,
        1_024,
        usize::MAX,
        false,
        false,
        false,
        &force,
    ));
    assert!(!batched_attn_ok(
        16,
        8,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &off,
    ));
    t.attn_mrows_mode = Mode::Auto;

    // `attn_mrows.min_rows` shifts the general row floor.
    t.attn_mrows_min_rows = 4;
    assert!(batched_attn_ok(
        4,
        8,
        64,
        8_192,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(!batched_attn_ok(
        3,
        8,
        64,
        8_192,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    t.attn_mrows_min_rows = 12;

    // `attn_mrows.min_kv` gates both the `rows >= min_rows` arm and the 8-row `hd == 128` arm.
    t.attn_mrows_min_kv = 4_096;
    assert!(batched_attn_ok(
        12,
        8,
        64,
        4_096,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(!batched_attn_ok(
        12,
        8,
        64,
        4_095,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(batched_attn_ok(
        8,
        4,
        128,
        4_096,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(!batched_attn_ok(
        8,
        4,
        128,
        4_095,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    t.attn_mrows_min_kv = 8_192;

    // Lowering `attn_flash.min_head_rows` to 32 lets flash cover 8 rows x 4 KV heads, so
    // `batched_attn_ok`'s 8-row window closes there.
    t.flash_min_head_rows = 32;
    assert!(!batched_attn_ok(
        8,
        4,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
    assert!(batched_attn_ok(
        8,
        2,
        128,
        32_000,
        usize::MAX,
        false,
        false,
        false,
        &t,
    ));
}

/// The canvas chunk never passes the partial kernel's score array, so a long canvas splits
/// into more chunks instead (the old `kv_len / 3` reached a 1025-key chunk at kv_len 3073 and
/// wrote past `sc[]`); below that point it is the old chunk exactly, and the count stays within
/// the combine's cap up to the span where both caps meet.
#[test]
fn canvas_chunk_stays_within_the_partial_kernel() {
    let old = |kv_len: usize, n: usize| kv_len.div_ceil(n).min(kv_len - 1).max(1);
    let n = crate::tuning::tests::fixture_tuning("unknown").canvas_chunks;
    for kv_len in (2..=ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS).step_by(997) {
        let chunk = canvas_chunk(kv_len, n);
        assert!(
            chunk <= ATTN_PARTIAL_MAX_CHUNK,
            "kv_len {kv_len}: chunk {chunk}"
        );
        assert!(kv_len.div_ceil(chunk) <= ATTN_MAX_CHUNKS, "kv_len {kv_len}");
        assert_eq!(
            split_k_chunk_count_cap(kv_len, chunk),
            chunk,
            "kv_len {kv_len}: the count cap must not raise it back"
        );
        if old(kv_len, n) <= ATTN_PARTIAL_MAX_CHUNK {
            assert_eq!(chunk, old(kv_len, n), "kv_len {kv_len} moved");
        }
    }
    let first = ATTN_PARTIAL_MAX_CHUNK * n + 1;
    assert!(old(first, n) > ATTN_PARTIAL_MAX_CHUNK);
    assert_eq!(canvas_chunk(first, n), ATTN_PARTIAL_MAX_CHUNK);
}

#[test]
fn split_k_chunk_count_cap_bounds_huge_spans() {
    // Past the boundary the cap must engage: n_chunks stays <= 1024 for every static base
    // chunk (else formula, ring/cap 512, batched 256) up to a few million keys.
    for span in (1..=8_000_000).step_by(7919) {
        for base in [old_static_chunk(span), 512usize, 256usize] {
            let capped = split_k_chunk_count_cap(span, base);
            let n_chunks = span.div_ceil(capped);
            assert!(
                n_chunks <= 1024,
                "n_chunks {n_chunks} > 1024 at span {span}, base {base}"
            );
        }
    }
}

/// The tier knobs' shipping numbers, asserted on the tables and on `Config::default()` — the
/// two spellings of the same default, which MUST agree (the value now arrives from the config,
/// the clamp range from the table). A default/ceiling edit has to face this.
#[test]
fn tier_knob_defaults_and_clamps() {
    let d = infr_core::config::Config::default();
    // `moe.small_m`: measured crossover 8, hard ceiling 64 (past it a prefill chunk becomes
    // one multi-second dispatch and trips the amdgpu watchdog). `attn_canvas.chunks`: a
    // divisor, so it floors at 1.
    let t = crate::tuning::tests::fixture_tuning("unknown");
    assert_eq!(t.moe_small_m, 8);
    assert_eq!(t.canvas_chunks, 3);
    let range = |key: &str| {
        crate::tuning::families::find(key)
            .expect("a parameter")
            .ty
            .describe()
    };
    assert_eq!(range("moe.small_m"), "0..=64");
    assert_eq!(range("attn_canvas.chunks"), "1..=max");
    // The fusion hatch is a POSITIVE field: fused by default, `INFR_FUSE_ADD=0` clears it.
    assert!(d.kernels.vulkan.fuse_add);
    // The split-K policy the attention lowering is configured with.
    assert_eq!(ATTN_SPLIT.target_chunks, 32);
    // The chunk ceiling is the partial kernel's stage bound, not a smaller policy cap: past a
    // 16k span a 512 ceiling saturated and doubled the partial count
    // (docs/backlog/short-turns-at-depth.md).
    assert_eq!(
        (ATTN_SPLIT.min_chunk, ATTN_SPLIT.max_chunk),
        (64, ATTN_PARTIAL_MAX_CHUNK)
    );
    assert_eq!(ATTN_SPLIT.rounding, infr_core::tier::ChunkRounding::Down);
    assert_eq!(ATTN_MAX_CHUNKS, 1024); // attn_combine.comp's shared wexp[1024]
}

/// `attn_nc_fa.pv_unroll8` is on by default on every fixture device, so the non-coopmat flash
/// prefill takes its P·V-unrolled-by-8 build at every head-dim ceiling; set off, it takes the
/// `_pvfull` twin of the same ceiling, with the same row tile; set on, the default again.
#[test]
fn attn_nc_fa_pv_unroll8_default_and_overrides() {
    use crate::tuning::tests::{fixture_tuning_env, fixtures};
    const OFF: &[(&str, &str)] = &[("INFR_TUNE", "attn_nc_fa.pv_unroll8=false")];
    const ON: &[(&str, &str)] = &[("INFR_TUNE", "attn_nc_fa.pv_unroll8=true")];
    // (head dim, the build it takes with the parameter on)
    let heads = [
        (64, "attn_nc_fa_hd128"),
        (128, "attn_nc_fa_hd128"),
        (192, "attn_nc_fa_hd256"),
        (256, "attn_nc_fa_hd256"),
        (512, "attn_nc_fa_hd512"),
    ];
    let devices = fixtures();
    assert!(!devices.is_empty(), "no fixture device was checked");
    for (id, _) in &devices {
        for (env, want) in [(&[][..], true), (OFF, false), (ON, true)] {
            let t = fixture_tuning_env(id, env);
            assert_eq!(
                t.attn_nc_fa_pv_unroll8, want,
                "{id} {env:?}: resolved parameter"
            );
            for (hd, unroll8) in heads {
                let pick =
                    |on| crate::kernels::attn_nc_fa_spv(hd, on, 1, 32).map(|(n, _, bm)| (n, bm));
                let (name, bm) = pick(t.attn_nc_fa_pv_unroll8).expect("hd <= 512 has a build");
                let want_name = if want {
                    unroll8.to_string()
                } else {
                    format!("{unroll8}_pvfull")
                };
                assert_eq!(name, want_name, "{id} {env:?} hd={hd}: selected build");
                assert_eq!(
                    Some(bm),
                    pick(true).map(|(_, bm)| bm),
                    "{id} {env:?} hd={hd}: the twin changed the row tile"
                );
            }
        }
    }
    assert_eq!(
        crate::kernels::attn_nc_fa_spv(513, true, 1, 32).map(|(n, _, _)| n),
        None
    );
    assert_eq!(
        crate::kernels::attn_nc_fa_spv(513, false, 1, 32).map(|(n, _, _)| n),
        None
    );
}

/// Through the adapter, an MTP-verify batch below the split-K row limit takes the per-row
/// split-K kernel where the same shape in an ordinary prefill takes the coopmat flash tier,
/// the non-coopmat flash tier or the rows-batched tier. The helpers' tests do not see a call
/// site that passes the wrong flag; this one reads the dispatched pass-1 kernels (not the
/// chunk they run at). The coopmat arms are skipped on a device without f16 cooperative
/// matrices, where an ordinary prefill takes `attn_nc_fa`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn an_mtp_verify_graph_dispatches_the_per_row_split_k_kernel() {
    use infr_core::AttnMask;
    use infr_core::graph::Op;
    let (rows, kv_len, nh, nkv, hd) = (16usize, 8192usize, 32usize, 8usize, 128usize);
    let cap = kv_len + 64;
    struct Arm {
        name: &'static str,
        coopmat: bool,
        pins: &'static [(&'static str, &'static str)],
        /// The pass-1 kernel prefix an ordinary prefill of the shape dispatches.
        ordinary: &'static str,
    }
    let arms = [
        Arm {
            name: "coopmat flash",
            coopmat: true,
            pins: &[],
            ordinary: "attn_flash",
        },
        // A row floor past this shape closes flash, leaving the rows-batched tier.
        Arm {
            name: "rows-batched",
            coopmat: true,
            pins: &[("attn_flash.min_rows", "1000")],
            ordinary: "attn_partial_mrows",
        },
        Arm {
            name: "nc_fa",
            coopmat: false,
            pins: &[],
            ordinary: "attn_nc_fa",
        },
    ];
    for Arm {
        name: arm,
        coopmat,
        pins,
        ordinary,
    } in arms
    {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels.vulkan.coopmat = coopmat;
        for (key, value) in pins {
            cfg.kernels.vulkan.tune.pin(key, value);
        }
        let Some(be) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        if coopmat && !be.caps().f16_coopmat() {
            // The flag cannot add cooperative matrices: an ordinary prefill takes `attn_nc_fa`.
            infr_testkit::note_skip(&format_args!(
                "the {arm} arm needs f16 cooperative matrices"
            ));
            continue;
        }
        let kernels = |mtp_verify: bool| -> Vec<&'static str> {
            let n = rows * nh * hd;
            let mut g = Graph::new();
            g.mtp_verify = mtp_verify;
            let qin = g.input(TensorDesc::new(vec![n], DType::F32));
            let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
            let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
            let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
            let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
            let out = g.output(TensorDesc::new(vec![n], DType::F32));
            let copy = |src, dst| Op::Copy {
                src,
                src_off: 0,
                dst,
                dst_off: 0,
                n: n as u32,
            };
            g.push(copy(qin, q));
            g.push(Op::Attention {
                q,
                k_cache: kc,
                v_cache: vc,
                dst,
                rows: rows as u32,
                kv_len: kv_len as u32,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: (kv_len - rows) as u32,
                sinks: None,
                key_bias: None,
                comp: None,
            });
            g.push(copy(dst, out));
            let zeros = |len: usize| vec![0.0f32; len];
            let (_, grids) = crate::recorder::capture_test_grids(|| {
                infr_testkit::run_graph(
                    &be,
                    &g,
                    &[
                        (qin, infr_testkit::f32_bytes(&zeros(n))),
                        (kc, infr_testkit::f16_bytes(&zeros(cap * nkv * hd))),
                        (vc, infr_testkit::f16_bytes(&zeros(cap * nkv * hd))),
                    ],
                    out,
                    n,
                )
            });
            grids.into_iter().map(|(name, _)| name).collect()
        };
        let plain = kernels(false);
        assert!(
            plain.iter().any(|k| k.starts_with(ordinary)),
            "{arm}: an ordinary prefill dispatched {plain:?}, not {ordinary}*"
        );
        let verify = kernels(true);
        let attention: Vec<_> = verify
            .iter()
            .filter(|k| k.starts_with("attn_"))
            .copied()
            .collect();
        assert!(
            attention
                .iter()
                .any(|k| k.starts_with("attn_partial") && !k.starts_with("attn_partial_mrows"))
                && !attention.iter().any(|k| {
                    k.starts_with("attn_flash")
                        || k.starts_with("attn_nc_fa")
                        || k.starts_with("attn_partial_mrows")
                }),
            "{arm}: a verify batch dispatched {attention:?}"
        );
    }
}

/// Non-64-aligned prefill (`rows = 139`) with a 64-aligned row width (`nh * hd`): a 2-D
/// `[rows, nh * hd]` `Internal` tensor gets 64-row padding from `alloc_scratch_bytes` and
/// satisfies `flash_gate` / `nonfa_gate`, whereas a 1-D `[rows * nh * hd]` `Internal` tensor
/// stays unpadded (`rows * nh * hd` elements) and must be refused by both gates instead of
/// letting the coopmat kernels panic or overrun.
#[test]
fn non_aligned_prefill_requires_padded_internal_scratch_for_flash_and_nonfa() {
    use infr_core::AttnMask;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let (rows, kv_len, nh, nkv, cap) = (139usize, 139usize, 16usize, 4usize, 256usize);
    let mpad = rows.div_ceil(64) * 64;
    assert_eq!(mpad, 192);

    let caps = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        compute_units: 64,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let tuning = crate::tuning::tests::fixture_tuning("unknown");
    let env = AttnRouteEnv {
        caps: &caps,
        tuning: &tuning,
        max_shared: caps.max_shared_memory_bytes,
    };

    let route_for = |hd: usize, q_shape: Vec<usize>, dst_shape: Vec<usize>| {
        let mut g = Graph::new();
        let q = g.internal(TensorDesc::new(q_shape, DType::F16));
        let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
        let dst = g.internal(TensorDesc::new(dst_shape, DType::F32));
        let scale = 1.0 / (hd as f32).sqrt();
        let mask = AttnMask::Causal;
        let call = AttnCall {
            q: &q,
            k_cache: &kc,
            v_cache: &vc,
            dst: &dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos: 0,
            scale: &scale,
            mask: &mask,
            k_q8: false,
            v_q8: false,
            cap: cap * nkv * hd,
            att_cap_rows: cap,
            fuse_q8: false,
            sinks: None,
            key_bias: None,
        };
        let q_bytes = alloc_scratch_bytes(g.desc(q)).expect("q bytes");
        let dst_bytes = alloc_scratch_bytes(g.desc(dst)).expect("dst bytes");
        (static_route_with(env, &g, &call), q_bytes, dst_bytes)
    };

    // Flash (hd = 128): 2-D [139, nh * hd] pads to 192 rows and takes Tier::Flash; 1-D
    // [139 * nh * hd] stays unpadded and is refused.
    let cols = nh * 128;
    let (route_2d, q_2d_bytes, dst_2d_bytes) = route_for(128, vec![rows, cols], vec![rows, cols]);
    assert!(q_2d_bytes >= mpad * cols * 2);
    assert!(dst_2d_bytes >= mpad * cols * 4);
    assert!(
        matches!(route_2d.tier, Tier::Flash(_)),
        "expected Tier::Flash for 2-D [139, {cols}] scratch"
    );

    let (route_1d, q_1d_bytes, dst_1d_bytes) = route_for(128, vec![rows * cols], vec![rows * cols]);
    assert_eq!(q_1d_bytes, rows * cols * 2);
    assert_eq!(dst_1d_bytes, rows * cols * 4);
    assert!(
        !matches!(route_1d.tier, Tier::Flash(_) | Tier::Nonfa { .. }),
        "unpadded 1-D [139 * {cols}] scratch must be refused by flash_gate"
    );

    let (route_bad_q, _, _) = route_for(128, vec![rows * cols], vec![rows, cols]);
    assert!(
        !matches!(route_bad_q.tier, Tier::Flash(_) | Tier::Nonfa { .. }),
        "unpadded 1-D q must be refused by flash_gate"
    );
    let (route_bad_dst, _, _) = route_for(128, vec![rows, cols], vec![rows * cols]);
    assert!(
        !matches!(route_bad_dst.tier, Tier::Flash(_) | Tier::Nonfa { .. }),
        "unpadded 1-D dst must be refused by flash_gate"
    );

    // hd=256 now takes the dedicated BM=16 accumulator-O flash build on the 2-D padded scratch;
    // the 1-D tensor stays unpadded and flash refuses it (it falls past both coopmat tiers).
    let cols_256 = nh * 256;
    let (flash_2d, q256_bytes, dst256_bytes) =
        route_for(256, vec![rows, cols_256], vec![rows, cols_256]);
    assert!(q256_bytes >= mpad * cols_256 * 2);
    assert!(dst256_bytes >= mpad * cols_256 * 4);
    assert!(
        matches!(flash_2d.tier, Tier::Flash(_)),
        "expected Tier::Flash (hd=256 BM=16 build) for 2-D [139, {cols_256}] scratch"
    );

    let (unpadded_1d_256, _, _) = route_for(256, vec![rows * cols_256], vec![rows * cols_256]);
    assert!(
        !matches!(unpadded_1d_256.tier, Tier::Flash(_) | Tier::Nonfa { .. }),
        "unpadded 1-D [139 * {cols_256}] scratch must be refused by flash_gate and nonfa_gate"
    );
}

/// hd=256 takes the dedicated `BM=16` accumulator-O flash build when coopmat, f16 K/V, a causal
/// mask, padded scratch and the 9,408 B tile's shared memory admit it — and falls back cleanly to
/// `Nonfa`, `SplitK` or `NcFa` when any of those is missing.
#[test]
fn hd256_flash_admits_bm16_and_falls_back_cleanly() {
    use crate::recorder::FlashStage;
    use infr_core::AttnMask;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let (rows, kv_len, nh, nkv, hd, cap) = (64usize, 256usize, 8usize, 2usize, 256usize, 512usize);
    // The head dim and `attn_flash.hd256` of the next `route` call.
    let head_dim = std::cell::Cell::new(hd);
    let hd256_on = std::cell::Cell::new(true);
    let route = |rows: usize,
                 kv_len: usize,
                 cap: usize,
                 mask: AttnMask,
                 f16_coopmat: bool,
                 max_shared: u32,
                 kdt: DType,
                 vdt: DType| {
        let caps = Capabilities {
            coopmat_f16: f16_coopmat.then_some(COOPMAT_TILE_16),
            compute_units: 64,
            max_shared_memory_bytes: max_shared,
            ..Default::default()
        };
        let mut tuning = crate::tuning::tests::fixture_tuning("unknown");
        tuning.flash_hd256 = hd256_on.get();
        let hd = head_dim.get();
        let env = AttnRouteEnv {
            caps: &caps,
            tuning: &tuning,
            max_shared,
        };
        let mut g = Graph::new();
        let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], kdt));
        let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], vdt));
        let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let scale = 1.0 / (hd as f32).sqrt();
        let call = AttnCall {
            q: &q,
            k_cache: &kc,
            v_cache: &vc,
            dst: &dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos: 0,
            scale: &scale,
            mask: &mask,
            k_q8: kdt == DType::Q8_0,
            v_q8: vdt == DType::Q8_0,
            cap: cap * nkv * hd,
            att_cap_rows: cap,
            fuse_q8: false,
            sinks: None,
            key_bias: None,
        };
        static_route_with(env, &g, &call)
    };
    let (k64, k32) = (64 * 1024, 32 * 1024);

    // Admitted: Tier::Flash on the bound Off hd=256 path (no fold, no staging, no BDA).
    let admitted = route(
        rows,
        kv_len,
        cap,
        AttnMask::Causal,
        true,
        k64,
        DType::F16,
        DType::F16,
    );
    match admitted.tier {
        Tier::Flash(f) => {
            assert!(f.flash_fold.is_none(), "hd=256 has no folded tile");
            assert_eq!(f.flash_stage, FlashStage::Off);
            assert!(!f.kv_coopmat_bda, "hd=256 has no BDA build");
        }
        _ => panic!("hd=256 causal f16 coopmat prefill must take Tier::Flash"),
    }
    assert!(!admitted.deq_k && !admitted.deq_v);
    assert_eq!(admitted.ne, kv_len * nkv * hd);
    // The BM=16 tile at 9,408 B fits a 32 KB device (the hd<=128 path needs 31,104 B).
    assert!(matches!(
        route(
            rows,
            kv_len,
            cap,
            AttnMask::Causal,
            true,
            k32,
            DType::F16,
            DType::F16
        )
        .tier,
        Tier::Flash(_)
    ));
    // A quantized K/V cache dequants into the f16 scratch on the same bound Off path.
    assert!(matches!(
        route(
            rows,
            kv_len,
            cap,
            AttnMask::Causal,
            true,
            k64,
            DType::Q4_0,
            DType::Q4_0
        )
        .tier,
        Tier::Flash(_)
    ));

    // Few rows at a shallow depth miss the flash row floor and fall to split-K.
    let shallow = route(
        16,
        200,
        512,
        AttnMask::Causal,
        true,
        k64,
        DType::F16,
        DType::F16,
    );
    assert!(matches!(shallow.tier, Tier::SplitK(_)));
    // A sliding-window mask is not the causal-only flash shape: the non-FA coopmat tier takes it.
    let swa = route(
        rows,
        kv_len,
        cap,
        AttnMask::SlidingWindow(64),
        true,
        k64,
        DType::F16,
        DType::F16,
    );
    assert!(matches!(swa.tier, Tier::Nonfa { .. }));
    // No f16 coopmat: the non-coopmat flash tier takes the shape.
    let no_coopmat = route(
        rows,
        kv_len,
        cap,
        AttnMask::Causal,
        false,
        k64,
        DType::F16,
        DType::F16,
    );
    assert!(matches!(no_coopmat.tier, Tier::NcFa));
    // Shared memory under the hd=256 tile's 9,408 B refuses flash; non-FA takes the padded shape.
    let tiny_shared = route(
        rows,
        kv_len,
        cap,
        AttnMask::Causal,
        true,
        8 * 1024,
        DType::F16,
        DType::F16,
    );
    assert!(matches!(tiny_shared.tier, Tier::Nonfa { .. }));
    // A cache that holds kv_len (600) but not the 64-key tile-padded K read (640) refuses
    // flash; split-K carries it (the non-FA tier's 256-key padding is 768).
    let short_cache = route(
        rows,
        600,
        600,
        AttnMask::Causal,
        true,
        k64,
        DType::F16,
        DType::F16,
    );
    assert!(matches!(short_cache.tier, Tier::SplitK(_)));

    // `attn_flash.hd256` off: the admitted shape takes the non-FA tier, and head dim 128 keeps
    // flash.
    hd256_on.set(false);
    let admitted_shape = || {
        route(
            rows,
            kv_len,
            cap,
            AttnMask::Causal,
            true,
            k64,
            DType::F16,
            DType::F16,
        )
        .tier
    };
    assert!(
        matches!(admitted_shape(), Tier::Nonfa { .. }),
        "attn_flash.hd256 off: hd=256 must not take Tier::Flash"
    );
    head_dim.set(128);
    assert!(
        matches!(admitted_shape(), Tier::Flash(_)),
        "attn_flash.hd256 off: hd=128 must still take Tier::Flash"
    );
}

/// `attn_flash.hd256` decides which kernels a head-dim-256 prefill of a full query tile or more
/// dispatches: `attn_flash_own_bm16_hd256` on, the non-FA coopmat tier's off. Both outputs are
/// held to the f64 host attention.
#[test]
#[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
fn hd256_prefill_dispatches_flash_only_while_attn_flash_hd256_is_on() {
    use infr_core::AttnMask;
    const NAME: &str = "hd256_prefill_dispatches_flash_only_while_attn_flash_hd256_is_on";
    /// Relative L2 of an output against the f64 host attention: a budget of two roundings to
    /// f16, each a relative 2^-11 at most for a normal value rounded to nearest, for the P both
    /// tiers round and the scaled Q the non-FA one rounds too. A budget, not a proven bound.
    const REL_L2_MAX: f64 = 2.0 / 2048.0;
    let (rows, kv_len, nh, nkv, hd, cap) =
        (180usize, 700usize, 8usize, 2usize, 256usize, 1024usize);
    let (q, k, v) = crate::attn_mrows_tests::tests::noisy_inputs(rows, kv_len, nh, nkv, hd, 1);
    let want = crate::attn_mrows_tests::tests::reference((&q, &k, &v), rows, kv_len, nh, nkv, hd).o;
    let cached = |x: &[f32]| {
        let mut p = x.to_vec();
        p.resize(cap * nkv * hd, 0.0);
        p
    };
    let (kp, vp) = (cached(&k), cached(&v));
    let n = rows * nh * hd;
    for on in [true, false] {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels
            .vulkan
            .tune
            .pin("attn_flash.hd256", if on { "true" } else { "false" });
        // The non-FA tier's builds, so the off arm's kernel names do not depend on the
        // device's tuning rows.
        cfg.kernels.vulkan.tune.pin("attn_nonfa.qk_warp", "true");
        cfg.kernels.vulkan.tune.pin("attn_nonfa.pv_warp", "true");
        // One split, so a tuned split count adds no combine kernel to either list.
        cfg.kernels.vulkan.tune.pin("attn_flash.splits", "1");
        cfg.kernels.vulkan.tune.pin("attn_pv.splits", "1");
        let Some(be) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        if !crate::test_has_f16_coopmat(&be, NAME) {
            return;
        }
        if !flash_shared_admits(hd, be.max_shared_memory_bytes()) {
            infr_testkit::note_skip(&format_args!(
                "{NAME} needs the hd=256 flash tile's shared memory, the device has {} B",
                be.max_shared_memory_bytes()
            ));
            return;
        }
        let mut g = Graph::new();
        let qin = g.input(TensorDesc::new(vec![n], DType::F32));
        let qt = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let out = g.output(TensorDesc::new(vec![n], DType::F32));
        let copy = |src, dst| Op::Copy {
            src,
            src_off: 0,
            dst,
            dst_off: 0,
            n: n as u32,
        };
        g.push(copy(qin, qt));
        g.push(Op::Attention {
            q: qt,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: (kv_len - rows) as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(copy(dst, out));
        let (got, grids) = crate::recorder::capture_test_grids(|| {
            infr_testkit::run_graph(
                &be,
                &g,
                &[
                    (qin, infr_testkit::f32_bytes(&q)),
                    (kc, infr_testkit::f16_bytes(&kp)),
                    (vc, infr_testkit::f16_bytes(&vp)),
                ],
                out,
                n,
            )
        });
        let attention: Vec<_> = grids
            .into_iter()
            .map(|(name, _)| name)
            .filter(|name| name.starts_with("attn_"))
            .collect();
        if on {
            assert_eq!(
                attention,
                ["attn_flash_own_bm16_hd256"],
                "attn_flash.hd256 on"
            );
        } else {
            assert_eq!(
                attention,
                ["attn_qk_warp", "attn_softmax", "attn_pv_warp"],
                "attn_flash.hd256 off"
            );
        }
        let (mut diff, mut norm) = (0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            diff += (f64::from(*g) - w).powi(2);
            norm += w * w;
        }
        let rel = (diff / norm).sqrt();
        println!("attn_flash.hd256={on} {attention:?}: relative L2 {rel:e}");
        assert!(
            rel < REL_L2_MAX,
            "attn_flash.hd256={on}: relative L2 {rel:e} against the f64 host attention"
        );
    }
}

/// A `cap_short` or `ring_past` prefill with `rows >= SPLIT_K_END_ROWS` and `64 < span <= 512`
/// (e.g. an SWA layer on a tight `< 256`-row cache) must fall back to adaptive split-K
/// (`chunk = 64`, `Tier::SplitK`) rather than forcing `chunk = 512`, which would fail
/// `span > chunk` and drop into the scalar `attn_kv` fallback.
#[test]
fn cap_short_shallow_swa_prefill_takes_split_k_not_scalar() {
    use infr_core::AttnMask;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let (rows, kv_len, nh, nkv, hd, cap) = (71usize, 71usize, 4usize, 2usize, 128usize, 128usize);
    let caps = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        compute_units: 64,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let tuning = crate::tuning::tests::fixture_tuning("unknown");
    let env = AttnRouteEnv {
        caps: &caps,
        tuning: &tuning,
        max_shared: 64 * 1024,
    };
    let mut g = Graph::new();
    let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
    let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
    let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let scale = 1.0 / (hd as f32).sqrt();
    let mask = AttnMask::SlidingWindow(96);
    let call = AttnCall {
        q: &q,
        k_cache: &kc,
        v_cache: &vc,
        dst: &dst,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        pos: 0,
        scale: &scale,
        mask: &mask,
        k_q8: false,
        v_q8: false,
        cap: cap * nkv * hd,
        att_cap_rows: cap,
        fuse_q8: false,
        sinks: None,
        key_bias: None,
    };
    let route = static_route_with(env, &g, &call);
    match route.tier {
        Tier::SplitK(split) => {
            assert_eq!(split.chunk, 64);
            assert_eq!(split.span, 71);
        }
        _ => panic!("cap_short SWA prefill at 71 tokens must take Tier::SplitK, not Scalar"),
    }
}

/// Deep causal prefill at `hd = 64` with per-head sinks (e.g. `gpt-oss-20b` `pp4096@d16384`,
/// `rows = 1024, kv_len = 20480, nh = 64, nkv = 8, hd = 64, sinks = Some(_)`) must take
/// `Tier::Flash` on the bound `Off` path rather than falling through `Nonfa` (whose score tile
/// exceeds 4 GiB) into `Tier::SplitK` / `attn_partial_mrows`.
#[test]
fn hd64_deep_causal_prefill_with_sinks_takes_flash_not_split_k() {
    use infr_core::AttnMask;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let (rows, kv_len, nh, nkv, hd, cap) = (
        1024usize,
        20_480usize,
        64usize,
        8usize,
        64usize,
        24_576usize,
    );
    let caps = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        compute_units: 96,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let tuning = crate::tuning::tests::fixture_tuning("unknown");
    let env = AttnRouteEnv {
        caps: &caps,
        tuning: &tuning,
        max_shared: 64 * 1024,
    };
    let mut g = Graph::new();
    let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
    let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
    let sinks = g.input(TensorDesc::new(vec![nh], DType::F32));
    let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let scale = 1.0 / (hd as f32).sqrt();
    let mask = AttnMask::Causal;
    let call = AttnCall {
        q: &q,
        k_cache: &kc,
        v_cache: &vc,
        dst: &dst,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        pos: kv_len - rows,
        scale: &scale,
        mask: &mask,
        k_q8: false,
        v_q8: false,
        cap: cap * nkv * hd,
        att_cap_rows: cap,
        fuse_q8: false,
        sinks: Some(sinks),
        key_bias: None,
    };
    let route = static_route_with(env, &g, &call);
    match route.tier {
        Tier::Flash(flash) => {
            assert!(flash.flash_fold.is_none());
            assert!(matches!(
                flash.flash_stage,
                crate::recorder::FlashStage::Off
            ));
            assert!(!flash.kv_coopmat_bda);
        }
        _ => panic!("hd=64 deep causal prefill with sinks must take Tier::Flash, not Nonfa/SplitK"),
    }
}

/// `hd == 256` routing: GQA-folded small-M prefills (`flash_fold`), in-flash KV dequantization
/// (`attn_flash.dequant` for Q4_0/Q4_1/Q5_0/Q5_1, skipping the f16 prepass while keeping Q8_0 on
/// the prepass), and `attn_partial_mrows` (admitted under `Mode::Force`, kept off in `Mode::Auto`
/// so RDNA3 avoids the `hd == 256` `mrows` register-spill regression).
#[test]
fn hd256_routes_flash_fold_dequant_and_forced_mrows() {
    use super::super::lower::attention::{
        AttnCall,
        route::{AttnRouteEnv, Tier, static_route_with},
    };
    use infr_core::{
        AttnMask, DType,
        backend::{COOPMAT_TILE_16, Capabilities},
        graph::Graph,
        tensor::TensorDesc,
    };

    let caps = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        compute_units: 96,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let route_one = |tuning: &crate::tuning::Tuning,
                     rows: usize,
                     kv_len: usize,
                     nh: usize,
                     nkv: usize,
                     hd: usize,
                     kdt: DType,
                     vdt: DType,
                     mask: AttnMask| {
        let cap = kv_len + 256;
        let mut g = Graph::new();
        let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], kdt));
        let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], vdt));
        let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let scale = 1.0 / (hd as f32).sqrt();
        let env = AttnRouteEnv {
            caps: &caps,
            tuning,
            max_shared: 64 * 1024,
        };
        let call = AttnCall {
            q: &q,
            k_cache: &kc,
            v_cache: &vc,
            dst: &dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos: kv_len - rows,
            scale: &scale,
            mask: &mask,
            k_q8: kdt == DType::Q8_0,
            v_q8: vdt == DType::Q8_0,
            cap: cap * nkv * hd,
            att_cap_rows: cap,
            fuse_q8: false,
            sinks: None,
            key_bias: None,
        };
        static_route_with(env, &g, &call)
    };

    // 1. GQA-folded flash prefill at hd=256 (rows = 4/8/16, nh = 16, nkv = 4, g = 4).
    let mut fold_t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    fold_t.flash_gqa_fold = true;
    fold_t.flash_hd256 = true;
    for (rows, want_bm) in [(4usize, 16u32), (8, 32), (16, 64)] {
        let r = route_one(
            &fold_t,
            rows,
            16_384,
            16,
            4,
            256,
            DType::F16,
            DType::F16,
            AttnMask::Causal,
        );
        match r.tier {
            Tier::Flash(f) => {
                let (bm, splits) = f
                    .flash_fold
                    .expect("hd=256 small-M GQA must activate flash_fold");
                assert_eq!(bm, want_bm, "rows={rows}");
                assert!(splits >= 1);
            }
            _ => panic!("rows={rows}: expected Tier::Flash with flash_fold"),
        }
    }
    // With attn_flash.hd256=false, hd=256 must not take Tier::Flash.
    fold_t.flash_hd256 = false;
    let r_off = route_one(
        &fold_t,
        16,
        16_384,
        16,
        2,
        256,
        DType::F16,
        DType::F16,
        AttnMask::Causal,
    );
    assert!(!matches!(r_off.tier, Tier::Flash(_)));

    // 2. In-flash KV dequantization at hd=256 (Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/Q8_0 skip f16 prepass;
    // BF16 keeps it).
    let mut deq_t = crate::tuning::tests::fixture_tuning("unknown");
    deq_t.flash_dequant = true;
    deq_t.flash_hd256 = true;
    for dt in [
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Iq4Nl,
        DType::Q8_0,
    ] {
        let r = route_one(&deq_t, 128, 1024, 8, 2, 256, dt, dt, AttnMask::Causal);
        assert!(!r.deq_k && !r.deq_v, "{dt:?}: must skip f16 prepass");
        match r.tier {
            Tier::Flash(f) => assert_eq!(f.flash_stage, crate::recorder::FlashStage::Dequant(dt)),
            _ => panic!("{dt:?}: expected Tier::Flash Dequant"),
        }
    }
    let r_bf16 = route_one(
        &deq_t,
        128,
        1024,
        8,
        2,
        256,
        DType::Bf16,
        DType::Bf16,
        AttnMask::Causal,
    );
    assert!(r_bf16.deq_k && r_bf16.deq_v, "BF16 keeps f16 prepass");
    match r_bf16.tier {
        Tier::Flash(f) => assert_eq!(f.flash_stage, crate::recorder::FlashStage::Off),
        _ => panic!("BF16 prepass at hd=256 still takes Tier::Flash Off"),
    }

    // 3. attn_partial_mrows at hd=256: Auto keeps hd<=128, Force admits hd=256 (and refuses hd=512).
    let auto_t = crate::tuning::tests::fixture_tuning("unknown");
    assert!(!batched_attn_ok(
        16,
        2,
        256,
        16_384,
        usize::MAX,
        false,
        false,
        false,
        &auto_t
    ));
    let mut force_t = auto_t.clone();
    force_t.attn_mrows_mode = crate::tuning::AttnMrowsMode::Force;
    assert!(batched_attn_ok(
        16,
        2,
        256,
        16_384,
        usize::MAX,
        false,
        false,
        false,
        &force_t
    ));
    assert!(!batched_attn_ok(
        16,
        2,
        512,
        16_384,
        usize::MAX,
        false,
        false,
        false,
        &force_t
    ));
    assert!(!batched_attn_ok(
        16,
        2,
        256,
        16_384,
        usize::MAX,
        true,
        false,
        false,
        &force_t
    ));
    assert!(!batched_attn_ok(
        16,
        2,
        256,
        16_384,
        usize::MAX,
        false,
        true,
        false,
        &force_t
    ));
    assert!(!batched_attn_ok(
        16,
        2,
        256,
        16_384,
        usize::MAX,
        false,
        false,
        true,
        &force_t
    ));
}

/// `hd == 64` GQA-folded short turns (`rows = 2, 4, 8` with `nh = 64, nkv = 8, g = 8` at deep
/// context) take `Tier::Flash` with `flash_fold = Some((bm, splits))` (`bm = 16, 32, 64`),
/// while `hd == 128` at `rows = 2` (below `attn_flash.min_rows = 4`) and MTP-verify batches stay
/// on `Tier::SplitK`.
#[test]
fn hd64_gqa_fold_admits_short_turns_at_depth() {
    use infr_core::AttnMask;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let caps = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        compute_units: 96,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let mut tuning = crate::tuning::tests::fixture_tuning("unknown");
    tuning.flash_gqa_fold = true;
    tuning.flash_min_rows = 4;
    tuning.flash_min_head_rows = 16;
    let env = AttnRouteEnv {
        caps: &caps,
        tuning: &tuning,
        max_shared: caps.max_shared_memory_bytes,
    };

    let route = |rows: usize, nh: usize, nkv: usize, hd: usize, kv_len: usize, mtp_verify: bool| {
        let cap = kv_len + 64;
        let mut g = Graph::new();
        g.mtp_verify = mtp_verify;
        let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let scale = 1.0 / (hd as f32).sqrt();
        let mask = AttnMask::Causal;
        let call = AttnCall {
            q: &q,
            k_cache: &kc,
            v_cache: &vc,
            dst: &dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos: kv_len - rows,
            scale: &scale,
            mask: &mask,
            k_q8: false,
            v_q8: false,
            cap: cap * nkv * hd,
            att_cap_rows: cap,
            fuse_q8: false,
            sinks: None,
            key_bias: None,
        };
        static_route_with(env, &g, &call)
    };

    for (rows, want_bm) in [(2usize, 16u32), (4, 32), (8, 64)] {
        match route(rows, 64, 8, 64, 16_384, false).tier {
            Tier::Flash(f) => {
                assert_eq!(
                    f.flash_fold.map(|(bm, _)| bm),
                    Some(want_bm),
                    "hd=64 rows={rows} must fold to BM={want_bm}"
                );
            }
            _ => panic!("hd=64 rows={rows} at d=16384 must take Tier::Flash"),
        }
    }
    assert!(
        matches!(route(2, 32, 8, 128, 16_384, false).tier, Tier::SplitK(_)),
        "hd=128 rows=2 below min_rows=4 must stay on Tier::SplitK"
    );
    assert!(
        matches!(route(2, 64, 8, 64, 16_384, true).tier, Tier::SplitK(_)),
        "MTP verify rows=2 must stay on Tier::SplitK"
    );
}

/// Bidirectional masks (`Canvas`, `BidirectionalSwa`, `BidirectionalLeftWindow`,
/// `BidirectionalAlibi`) combined with `sinks` or `key_bias` must never route to `Tier::NcFa` or
/// `Tier::SplitK` (whose `-DBIDIR` builds do not bind `sinks`/`key_bias`); they fall through to
/// `Tier::Scalar`, which returns an explicit refusal.
#[test]
fn bidirectional_masks_with_sinks_or_key_bias_do_not_route_to_bidir_fast_paths() {
    use infr_core::AttnMask;
    use infr_core::backend::{COOPMAT_TILE_16, Capabilities};
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let caps = Capabilities {
        coopmat_f16: Some(COOPMAT_TILE_16),
        compute_units: 96,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let tuning = crate::tuning::tests::fixture_tuning("unknown");
    let env = AttnRouteEnv {
        caps: &caps,
        tuning: &tuning,
        max_shared: caps.max_shared_memory_bytes,
    };

    let (rows, kv_len, nh, nkv, hd) = (8usize, 8usize, 4usize, 2usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let mut g = Graph::new();
    let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
    let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    let sk = g.weight(TensorDesc::new(vec![nh], DType::F32));
    let kb = g.input(TensorDesc::new(vec![rows * kv_len], DType::F32));

    for mask in [
        AttnMask::Canvas { lo: 0 },
        AttnMask::BidirectionalSwa(4),
        AttnMask::BidirectionalLeftWindow(4),
        AttnMask::BidirectionalAlibi {
            max_bias_bits: 8.0f32.to_bits(),
        },
    ] {
        // Plain bidirectional takes `Tier::NcFa`.
        let plain = AttnCall {
            q: &q,
            k_cache: &kc,
            v_cache: &vc,
            dst: &dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos: 0,
            scale: &scale,
            mask: &mask,
            k_q8: false,
            v_q8: false,
            cap: kv_len * nkv * hd,
            att_cap_rows: kv_len,
            fuse_q8: false,
            sinks: None,
            key_bias: None,
        };
        assert!(
            matches!(static_route_with(env, &g, &plain).tier, Tier::NcFa),
            "{mask:?} without sinks/key_bias should take Tier::NcFa"
        );
        // With sinks or key_bias, must fall through to `Tier::Scalar` (which refuses it).
        for (sinks, key_bias) in [(Some(sk), None), (None, Some(kb)), (Some(sk), Some(kb))] {
            let call = AttnCall {
                sinks,
                key_bias,
                ..plain
            };
            assert!(
                matches!(static_route_with(env, &g, &call).tier, Tier::Scalar),
                "{mask:?} with sinks={sinks:?} key_bias={key_bias:?} must not take a fast tier"
            );
        }
    }
}

/// Turning `attn_nc_fa.enabled` off skips `Tier::NcFa` on both causal non-coopmat prefills
/// (falling through to `Tier::SplitK` below `SPLIT_K_END_ROWS` and `Tier::Scalar` at 64+ rows)
/// and bidirectional masks (falling through to `Tier::SplitK` for `Canvas` and `Tier::Scalar` for
/// the others).
#[test]
fn attn_nc_fa_enabled_false_disables_nc_fa_for_causal_and_bidir() {
    use infr_core::AttnMask;
    use infr_core::backend::Capabilities;
    use lower::attention::AttnCall;
    use lower::attention::route::{AttnRouteEnv, Tier, static_route_with};

    let caps = Capabilities {
        coopmat_f16: None,
        compute_units: 32,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    };
    let mut on = crate::tuning::tests::fixture_tuning("unknown");
    let mut off = on.clone();
    off.attn_nc_fa_enabled = false;
    on.attn_nc_fa_enabled = true;

    let (nh, nkv, hd) = (8usize, 4usize, 128usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let env_on = AttnRouteEnv {
        caps: &caps,
        tuning: &on,
        max_shared: caps.max_shared_memory_bytes,
    };
    let env_off = AttnRouteEnv {
        tuning: &off,
        ..env_on
    };

    let route_for = |env: AttnRouteEnv<'_>, rows: usize, kv_len: usize, mask: &AttnMask| {
        let mut g = Graph::new();
        let q = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        let call = AttnCall {
            q: &q,
            k_cache: &kc,
            v_cache: &vc,
            dst: &dst,
            rows,
            kv_len,
            nh,
            nkv,
            hd,
            pos: 0,
            scale: &scale,
            mask,
            k_q8: false,
            v_q8: false,
            cap: kv_len * nkv * hd,
            att_cap_rows: kv_len,
            fuse_q8: false,
            sinks: None,
            key_bias: None,
        };
        static_route_with(env, &g, &call)
    };

    assert!(matches!(
        route_for(env_on, 16, 8192, &AttnMask::Causal).tier,
        Tier::NcFa
    ));
    assert!(matches!(
        route_for(env_off, 16, 8192, &AttnMask::Causal).tier,
        Tier::SplitK(_)
    ));

    assert!(matches!(
        route_for(env_on, 64, 4096, &AttnMask::Causal).tier,
        Tier::NcFa
    ));
    assert!(matches!(
        route_for(env_off, 64, 4096, &AttnMask::Causal).tier,
        Tier::Scalar
    ));

    assert!(matches!(
        route_for(env_on, 64, 4096, &AttnMask::Canvas { lo: 0 }).tier,
        Tier::NcFa
    ));
    assert!(matches!(
        route_for(env_off, 64, 4096, &AttnMask::Canvas { lo: 0 }).tier,
        Tier::SplitK(_)
    ));

    assert!(matches!(
        route_for(env_on, 64, 4096, &AttnMask::BidirectionalSwa(64)).tier,
        Tier::NcFa
    ));
    assert!(matches!(
        route_for(env_off, 64, 4096, &AttnMask::BidirectionalSwa(64)).tier,
        Tier::Scalar
    ));
}
