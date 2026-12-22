use super::*;
use infr_core::graph::Graph;
use infr_core::tensor::TensorDesc;
use infr_core::DType;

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
    let last = SPLIT_K_ROW_LIMIT - 1;
    assert!(flash_prefill_admits(last, 8, 32_000, false, &t));
    assert!(!flash_prefill_admits(last, 8, 32_000, true, &t));
    // From the limit up flash admits at any depth, a verify batch included.
    assert!(flash_prefill_admits(SPLIT_K_ROW_LIMIT, 8, 1_024, false, &t));
    assert!(flash_prefill_admits(SPLIT_K_ROW_LIMIT, 8, 1_024, true, &t));
}

/// The non-coopmat flash tier (`attn_nc_fa`) refuses an MTP-verify batch below the split-K row
/// limit on the same terms as the coopmat one, and keeps one of `SPLIT_K_ROW_LIMIT` rows or
/// more.
#[test]
fn an_mtp_verify_batch_is_not_admitted_to_nc_fa() {
    let t = crate::tuning::tests::fixture_tuning("unknown");
    let admits = |rows, mtp_verify| {
        nc_fa_admits(
            rows, 8, 128, 32_000, false, false, false, true, mtp_verify, &t,
        )
    };
    let last = SPLIT_K_ROW_LIMIT - 1;
    assert!(admits(16, false));
    assert!(!admits(16, true));
    assert!(admits(last, false));
    assert!(!admits(last, true));
    assert!(admits(SPLIT_K_ROW_LIMIT, true));
}

/// `attn_nc_fa` takes the flash row floor with its own `attn_nc_fa.min_head_rows`: below
/// `SPLIT_K_ROW_LIMIT` rows a shape stays on the split-K tier until `rows * nkv` clears it,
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
        8, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        16, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        23, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    assert!(nc_fa_admits(
        24, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    assert!(nc_fa_admits(
        8, 4, 128, 8_192, false, false, false, true, false, &t
    ));
    // 64+ rows are admitted regardless of `nkv` or depth.
    assert!(nc_fa_admits(
        64, 1, 128, 1_024, false, false, false, true, false, &t
    ));

    // The coopmat floor does not move it either way.
    t.flash_min_head_rows = 1;
    assert!(!nc_fa_admits(
        16, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    t.flash_min_head_rows = 128;
    assert!(nc_fa_admits(
        24, 1, 128, 8_192, false, false, false, true, false, &t
    ));

    // Lowered to 16: one KV head is admitted at 16 rows on a deep cache, still refused at 8
    // rows and below `attn_flash.min_kv_deep`.
    t.attn_nc_fa_min_head_rows = 16;
    assert!(nc_fa_admits(
        16, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 1, 128, 8_192, false, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        16, 1, 128, 8_191, false, false, false, true, false, &t
    ));

    // Every other term refuses on its own: a canvas mask, a q8 KV cache, a head size that is
    // not a multiple of 4 or is past 512.
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, false, true, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, false, false, true, true, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 130, 8_192, false, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 516, 8_192, false, false, false, true, false, &t
    ));
    assert!(nc_fa_admits(
        8, 8, 512, 8_192, false, false, false, true, false, &t
    ));

    // Coopmat capability and explicit disable still refuse `nc_fa`.
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, true, false, false, true, false, &t
    ));
    assert!(!nc_fa_admits(
        8, 8, 128, 8_192, false, false, false, false, false, &t
    ));
}

/// The paged early-submit cadence starts at the configured count, doubles at every cut it
/// opened the next recorder for, starts over when the paging paths opened the recorder (a
/// paged MoE drain or a ring rotation), and never cuts when configured off.
#[test]
fn early_submit_doubles_and_restarts_after_a_foreign_recorder() {
    let mut e = EarlySubmit::new(8);
    assert_eq!(e.threshold(10), 8);
    e.cut(11);
    assert_eq!(e.threshold(11), 16);
    e.cut(12);
    assert_eq!(e.threshold(12), 32);
    // `sync_stream` or `rotate_stream` replaced the open recorder: back to the configured count.
    assert_eq!(e.threshold(40), 8);
    e.cut(41);
    assert_eq!(e.threshold(41), 16);

    let mut off = EarlySubmit::new(0);
    assert_eq!(off.threshold(1), 0);
    off.cut(2);
    assert_eq!(off.threshold(2), 0);
    assert_eq!(
        crate::segment_cut(1_000_000, 0, 0, 0, off.threshold(2)),
        None
    );

    let mut big = EarlySubmit::new(usize::MAX / 2 + 1);
    big.cut(3);
    assert_eq!(big.threshold(3), usize::MAX, "the doubling saturates");
}

/// Read a `#define <name> <integer>` back out of GLSL source, with or without GLSL's `u`
/// suffix. Panics when the define is gone — a shader that no longer states its bound is exactly
/// the drift this guards.
fn glsl_define_u32(src: &str, name: &str) -> u32 {
    for line in src.lines() {
        let Some(rest) = line.trim_start().strip_prefix("#define ") else {
            continue;
        };
        let mut it = rest.split_whitespace();
        if it.next() == Some(name) {
            let v = it
                .next()
                .unwrap_or_else(|| panic!("`#define {name}` has no value"));
            return v
                .strip_suffix('u')
                .unwrap_or(v)
                .parse()
                .unwrap_or_else(|e| panic!("`#define {name} {v}` is not a u32: {e}"));
        }
    }
    panic!("`#define {name}` not found in the shader source");
}

/// `MLA_MAX_KEY_LEN` / `MLA_MAX_KV_LORA_RANK` are the host's copy of `mla.comp`'s shared-array
/// sizes, and nothing in the toolchain ties the two together — the shader could be re-sized
/// and the `Op::Mla` guard would go on enforcing the old number (rejecting work the kernel now
/// fits, or, the dangerous direction, admitting dims that overrun `sq`/`sv`). Read the numbers
/// back out of the shader text and compare, and check the arrays are still declared THROUGH the
/// defines rather than with bare literals that this test could not see.
#[test]
fn mla_shader_bounds_match_host() {
    let src = include_str!("../../shaders/mla.comp");
    assert_eq!(
        glsl_define_u32(src, "MLA_MAX_KEY_LEN"),
        MLA_MAX_KEY_LEN,
        "mla.comp's sq[] capacity drifted from the host guard"
    );
    assert_eq!(
        glsl_define_u32(src, "MLA_MAX_KV_LORA_RANK"),
        MLA_MAX_KV_LORA_RANK,
        "mla.comp's sv[] capacity drifted from the host guard"
    );
    assert!(
        src.contains("shared float sq[MLA_MAX_KEY_LEN];"),
        "mla.comp's sq[] is no longer sized by MLA_MAX_KEY_LEN"
    );
    assert!(
        src.contains("shared float sv[MLA_MAX_KV_LORA_RANK];"),
        "mla.comp's sv[] is no longer sized by MLA_MAX_KV_LORA_RANK"
    );
}

/// `hyper_mix.comp` holds a token's whole `hc x hc` Sinkhorn matrix in a private array of
/// `HC_MAX * HC_MAX` floats and cannot bounds-check it; `hyper_check_hc` admits every `hc` up to
/// `HYPER_CONNECT_MAX_MULT`. Raise the host bound without the shader's and the widest admitted
/// streams write past the array — undefined, not an error.
#[test]
fn hyper_mix_bound_matches_host() {
    let src = include_str!("../../shaders/hyper_mix.comp");
    assert_eq!(
        glsl_define_u32(src, "HC_MAX"),
        infr_core::graph::HYPER_CONNECT_MAX_MULT,
        "hyper_mix.comp's HC_MAX drifted from HYPER_CONNECT_MAX_MULT"
    );
    assert!(
        src.contains("float m[HC_MAX*HC_MAX];"),
        "hyper_mix.comp's matrix is no longer sized by HC_MAX"
    );
}

/// Same drift guard, one axis over: the `-DMLA_SG` builds size their cross-subgroup scratch as
/// `128 / MLA_SG_WIDTH` and sum exactly that many slots, while the HOST is what actually pins
/// the pipeline's `requiredSubgroupSize` (`gemm::MLA_SG_WIDTH`, passed to `kernel_sg` by
/// `Recorder::mla`). Let the two drift apart and every score comes out summed over the wrong
/// number of subgroups — a wrong number, not a crash, and every shape check still passes.
#[test]
fn mla_sg_width_matches_host() {
    let src = include_str!("../../shaders/mla.comp");
    assert_eq!(
        glsl_define_u32(src, "MLA_SG_WIDTH"),
        crate::gemm::MLA_SG_WIDTH,
        "mla.comp's MLA_SG_WIDTH drifted from the width Recorder::mla pins"
    );
    assert!(
        src.contains("shared float sgred[2 * MLA_SG_KB * MLA_NSG];")
            && src.contains("#define MLA_NSG (128 / MLA_SG_WIDTH)"),
        "mla.comp's sgred[] is no longer sized through MLA_SG_WIDTH"
    );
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

    caps.subgroup_min = 32;
    caps.subgroup_max = 64;
    assert!(
        crate::gemm::mla_sg_tier(&t, &caps),
        "a device that can pin 32 must take the subgroup tier"
    );

    // Subgroup-size control absent (`(0, 0)`), and a range that simply excludes the width.
    for (lo, hi) in [(0, 0), (64, 64), (8, 16)] {
        caps.subgroup_min = lo;
        caps.subgroup_max = hi;
        assert!(
            !crate::gemm::mla_sg_tier(&t, &caps),
            "subgroup range [{lo}, {hi}] excludes {} — must degrade to the scalar builds",
            crate::gemm::MLA_SG_WIDTH
        );
    }

    // And the tuning parameter overrides a capable device.
    caps.subgroup_min = 32;
    caps.subgroup_max = 64;
    let t_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mla.sg_enabled=false")],
    );
    assert!(
        !crate::gemm::mla_sg_tier(&t_off, &caps),
        "mla.sg_enabled = false must force the scalar builds"
    );

    // Every (tier, ff, bias) build is distinct, and the `sg` axis only ever moves the name
    // onto an `mla_sg` one.
    let mut names = std::collections::HashSet::new();
    let mut modules = std::collections::HashSet::new();
    for sg in [false, true] {
        for ff in [false, true] {
            for bias in [false, true] {
                let (name, spv) = crate::gemm::mla_kernel(sg, ff, bias);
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

/// `attn_flash.dequant`, `attn_flash.stage` and `attn_flash.kv_bda` are off by default (the
/// direct bound read), and each tuning parameter turns its mode on where the geometry and
/// formats allow it; dequant wins over the stage, and the BDA read only takes the direct-read
/// stage.
#[test]
fn flash_stage_modes_follow_tuning() {
    use crate::recorder::FlashStage;
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    let (q4, f16) = (DType::Q4_0, DType::F16);

    assert_eq!(flash_dequant_fmt(&def, true, q4, q4), None);
    assert_eq!(flash_stage_mode(&def, true, None), FlashStage::Off);
    assert!(!flash_kv_bda(&def, FlashStage::Off));

    let on = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "attn_flash.dequant=true,attn_flash.stage=true,attn_flash.kv_bda=true",
        )],
    );
    assert_eq!(flash_dequant_fmt(&on, true, q4, q4), Some(q4));
    assert_eq!(flash_dequant_fmt(&on, false, q4, q4), None);
    assert_eq!(flash_dequant_fmt(&on, true, q4, DType::Q4_1), None);
    assert_eq!(flash_dequant_fmt(&on, true, DType::Q8_0, DType::Q8_0), None);
    assert_eq!(flash_dequant_fmt(&on, true, f16, f16), None);
    assert_eq!(
        flash_stage_mode(&on, true, Some(q4)),
        FlashStage::Dequant(q4)
    );
    assert_eq!(flash_stage_mode(&on, true, None), FlashStage::Stage);
    assert_eq!(flash_stage_mode(&on, false, None), FlashStage::Off);
    assert!(flash_kv_bda(&on, FlashStage::Off));
    assert!(!flash_kv_bda(&on, FlashStage::Stage));
    assert!(!flash_kv_bda(&on, FlashStage::Dequant(q4)));
}

/// `mmv_mw.fuse_quant` and `gemm.i8_coopmat_q8` default off and take an override, and
/// `mmv_mrow.prefill_int8` reaches the ordinary-prefill arm of the int8 multi-row gate without
/// moving the verify arm.
#[test]
fn int8_gemv_and_gemm_switches_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    assert!(!def.mmv_mw_fuse_quant);
    assert!(!def.gemm_i8_coopmat_q8);
    assert!(mrow_int8_dtype_ok(&def, DType::Q4K, false));

    let on = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mw.fuse_quant=true,gemm.i8_coopmat_q8=true,mmv_mrow.prefill_int8@q4_k=false",
        )],
    );
    assert!(on.mmv_mw_fuse_quant);
    assert!(on.gemm_i8_coopmat_q8);
    assert!(!mrow_int8_dtype_ok(&on, DType::Q4K, false));
    assert!(mrow_int8_dtype_ok(&on, DType::Q6K, false));
    // Verify batches follow `mmv_mw.decode_int8`, not this parameter.
    assert!(mrow_int8_dtype_ok(&on, DType::Q4K, true));
}

/// A record-once decode replay freezes the caller's buffers into its descriptors. Executing the
/// plan with a different buffer bound must not replay onto the old one: `execute_chain`
/// declines without running a step, and `execute` rebuilds the recording, writing the result
/// a fresh plan computes into the newly bound buffer.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn replay_follows_rebound_buffers() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (2usize, 1usize, 128usize);
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let dst = g.output(f32d(nh * hd));
    g.push(Op::QkNormRope {
        x,
        weight: qw,
        positions: pos,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
    });
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );
    // Rows the self-advancing replay reaches across the executes below.
    const ROWS: usize = 4;
    let buf = |bytes: usize, usage| be_.alloc(bytes, usage).unwrap();
    let up = |b: &dyn Buffer, bytes: &[u8]| be_.upload(b, bytes).unwrap();
    let data = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + salt) % 13) as f32 * 0.1 - 0.6)
            .collect()
    };
    let f16s = |v: Vec<f32>| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let xb = buf(nh * hd * 4, BufferUsage::Activations);
    up(xb.as_ref(), bytemuck::cast_slice(&data(nh * hd, 1)));
    let wb = buf(hd * 4, BufferUsage::Weights);
    up(wb.as_ref(), bytemuck::cast_slice(&data(hd, 2)));
    let pb = buf(4, BufferUsage::Staging);
    let kb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(kb.as_ref(), &f16s(data(ROWS * nkv * hd, 3)));
    let vb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(vb.as_ref(), &f16s(data(ROWS * nkv * hd, 4)));
    let sentinel = vec![0xA5u8; nh * hd * 4];
    let out = || {
        let b = buf(nh * hd * 4, BufferUsage::Activations);
        up(b.as_ref(), &sentinel);
        b
    };
    let (ob, other, want) = (out(), out(), out());
    let bind = |out| {
        let mut b = Bindings::new();
        b.bind(x, xb.as_ref())
            .bind(qw, wb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(kc, kb.as_ref())
            .bind(vc, vb.as_ref())
            .bind(dst, out);
        b
    };
    let read = |b: &dyn Buffer| {
        let mut v = vec![0u8; nh * hd * 4];
        be_.download(b, &mut v).unwrap();
        v
    };
    let at = |p: i32| up(pb.as_ref(), bytemuck::cast_slice(&[p]));
    let (recorded, rebound) = (bind(ob.as_ref()), bind(other.as_ref()));
    at(0);
    be_.execute(plan.as_ref(), &recorded).unwrap();
    assert_eq!(
        be_.execute_chain(plan.as_ref(), &rebound, 1).unwrap(),
        None,
        "a chain over rebound buffers must decline"
    );
    assert_eq!(
        read(other.as_ref()),
        sentinel,
        "a declined chain ran a step"
    );
    let p = (ROWS - 1) as i32;
    at(p);
    be_.execute(plan.as_ref(), &rebound).unwrap();
    // The reference: a fresh plan's first execute at the same position.
    let fresh = be_.compile(&g).unwrap();
    at(p);
    be_.execute(fresh.as_ref(), &bind(want.as_ref())).unwrap();
    let got = read(other.as_ref());
    assert_ne!(got, sentinel, "the rebound output was never written");
    assert_eq!(
        got,
        read(want.as_ref()),
        "the rebuilt replay disagrees with a fresh plan"
    );
}

/// S2's grouped decode tape keeps one group decision per grouped attention op, and a live
/// depth that crosses a band of `attn_split.decode_gqa_heads`'s ladder drops the tape and
/// records it again at the new depth — the decision follows the live count, not the figure it
/// was recorded at.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_grouped_decode_tape_records_one_decision_per_op_and_re_records_across_a_band() {
    let mut cfg = crate::test_config();
    // A ladder over a pinned figure: the depth alone picks the band, and no sweep can run.
    cfg.kernels.vulkan.tune.pin("device.llc_bytes", "1048576");
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_gqa_heads", "1@0;2@1;4@4");
    // A fixed chunk floor too, so every device bakes the same chunk plan.
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.decode_min_chunk", "512");
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (4usize, 1usize, 128usize);
    // A cache deeper than both depths below, so one baked chunk plan serves them.
    const ROWS: usize = 16384;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![ROWS * nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let (d1, d2) = (g.output(f32d(nh * hd)), g.output(f32d(nh * hd)));
    g.push(Op::QkNormRope {
        x,
        weight: qw,
        positions: pos,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
    });
    // Two layers of one shape: same prologue and scratch, still one decision each.
    for dst in [d1, d2] {
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
    }
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );
    let buf = |bytes: usize, usage| be_.alloc(bytes, usage).unwrap();
    let up = |b: &dyn Buffer, bytes: &[u8]| be_.upload(b, bytes).unwrap();
    let data = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + salt) % 13) as f32 * 0.1 - 0.6)
            .collect()
    };
    let f16s = |v: Vec<f32>| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let xb = buf(nh * hd * 4, BufferUsage::Activations);
    up(xb.as_ref(), bytemuck::cast_slice(&data(nh * hd, 1)));
    let wb = buf(hd * 4, BufferUsage::Weights);
    up(wb.as_ref(), bytemuck::cast_slice(&data(hd, 2)));
    let pb = buf(4, BufferUsage::Staging);
    let kb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(kb.as_ref(), &f16s(data(ROWS * nkv * hd, 3)));
    let vb = buf(ROWS * nkv * hd * 2, BufferUsage::KvCache);
    up(vb.as_ref(), &f16s(data(ROWS * nkv * hd, 4)));
    let (ob1, ob2) = (
        buf(nh * hd * 4, BufferUsage::Activations),
        buf(nh * hd * 4, BufferUsage::Activations),
    );
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref())
        .bind(qw, wb.as_ref())
        .bind(pos, pb.as_ref())
        .bind(kc, kb.as_ref())
        .bind(vc, vb.as_ref())
        .bind(d1, ob1.as_ref())
        .bind(d2, ob2.as_ref());
    let at = |p: i32| up(pb.as_ref(), bytemuck::cast_slice(&[p]));
    // The heads each grouped op's decision chose, in tape order.
    let heads = || -> Vec<usize> {
        let guard = vk_plan.replay.lock().unwrap();
        guard
            .as_ref()
            .expect("a recorded decode tape")
            .gqa
            .iter()
            .map(|d| d.heads)
            .collect()
    };
    // 4096 rows: two caches' worth of K/V a layer, the ladder's 2-head band.
    at(4095);
    be_.execute(plan.as_ref(), &b).unwrap();
    assert_eq!(
        heads(),
        [2, 2],
        "one decision per grouped attention op, in the 2-head band"
    );
    assert_eq!(be_.decode_recordings(), 1);
    // 16384 rows: eight caches' worth, past the 4-cache G=4 step.
    at(16383);
    be_.execute(plan.as_ref(), &b).unwrap();
    assert_eq!(
        heads(),
        [4, 4],
        "the crossing depth must record the tape again in the 4-head band"
    );
    assert_eq!(
        be_.decode_recordings(),
        2,
        "the band crossing must drop the tape and record it again"
    );
}

/// B45 guard: `mla.comp` keeps its whole working state in FIXED-size shared arrays, so an
/// `Op::Mla` whose latent does not fit must be refused BEFORE dispatch — a shared-memory
/// overrun has no diagnostic (corrupted neighbours or a lost device, not a fault). Both halves
/// of the condition get a case, and the boundary dims — `key_len` exactly `MLA_MAX_KEY_LEN` —
/// must still RUN: a guard that rejected everything would satisfy the negative cases alone.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn mla_oversized_dims_are_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    // One token, one head, a 2-wide nope/value part so only the latent dims vary.
    let (rows, n_head, qk_nope, v_head_dim) = (1usize, 1usize, 2usize, 2usize);
    let run = |kv_lora: usize, qk_rope: usize| -> Result<()> {
        let key_len = kv_lora + qk_rope;
        let q_head_dim = qk_nope + qk_rope;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows, n_head, q_head_dim], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![rows, key_len], DType::F16));
        let wk_b = g.weight(TensorDesc::new(vec![n_head, kv_lora, qk_nope], DType::F32));
        let wv_b = g.weight(TensorDesc::new(
            vec![n_head, kv_lora, v_head_dim],
            DType::F32,
        ));
        let dst = g.output(TensorDesc::new(vec![rows, n_head, v_head_dim], DType::F32));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: n_head as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: v_head_dim as u32,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            theta: 10000.0,
            freq_factors: None,
            key_bias: None,
        });
        // Zeroed buffers of the exact shapes — the boundary case really dispatches over them.
        let qb = be_.alloc(rows * n_head * q_head_dim * 4, BufferUsage::Activations)?;
        let kb = be_.alloc(rows * key_len * 2, BufferUsage::Activations)?;
        let wkb = be_.alloc(n_head * kv_lora * qk_nope * 4, BufferUsage::Weights)?;
        let wvb = be_.alloc(n_head * kv_lora * v_head_dim * 4, BufferUsage::Weights)?;
        let db = be_.alloc(rows * n_head * v_head_dim * 4, BufferUsage::Activations)?;
        let plan = be_.compile(&g)?;
        let mut bind = Bindings::new();
        bind.bind(q, qb.as_ref());
        bind.bind(k_cache, kb.as_ref());
        bind.bind(wk_b, wkb.as_ref());
        bind.bind(wv_b, wvb.as_ref());
        bind.bind(dst, db.as_ref());
        be_.execute(plan.as_ref(), &bind)
    };
    // Positive control at the exact boundary: kv_lora_rank fills `sv[]` and key_len fills
    // `sq[]` to the last element.
    let rope = (MLA_MAX_KEY_LEN - MLA_MAX_KV_LORA_RANK) as usize;
    run(MLA_MAX_KV_LORA_RANK as usize, rope).expect("boundary dims must still dispatch");
    // kv_lora_rank past `sv[]` (and, with it, key_len past `sq[]`).
    let e = run(1024, 64).unwrap_err().to_string();
    assert!(
        e.contains("kv_lora_rank 1024") && e.contains("key_len 1088"),
        "oversized kv_lora_rank: unexpected error text: {e}"
    );
    // key_len past `sq[]` while kv_lora_rank alone still fits `sv[]`.
    let e = run(MLA_MAX_KV_LORA_RANK as usize, 128)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("key_len 640"),
        "oversized key_len: unexpected error text: {e}"
    );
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
    // count (B-SHORT-TURN-DEPTH). The count cap stays identity for every realistic span — it
    // may only kick in past `ATTN_PARTIAL_MAX_CHUNK * 1024` keys — and `n_chunks` must never
    // exceed the 1024 `wexp[]` attn_combine indexes.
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

/// The partial kernels' score arrays are sized by a define the host copies; read both back
/// out of their sources (the rows-batched build's from its `build.rs` define).
#[test]
fn attn_partial_chunk_bound_matches_host() {
    let src = include_str!("../../shaders/attn_partial.comp");
    assert_eq!(
        glsl_define_u32(src, "ATTN_PARTIAL_MAX_CHUNK") as usize,
        ATTN_PARTIAL_MAX_CHUNK,
        "attn_partial.comp's ATTN_PARTIAL_MAX_CHUNK drifted from the host cap"
    );
    assert!(
        src.contains("shared float sc[ATTN_PARTIAL_MAX_CHUNK];"),
        "attn_partial.comp's sc[] is no longer sized by ATTN_PARTIAL_MAX_CHUNK"
    );
    assert!(
        include_str!("../../build.rs").contains(&format!("\"-DSC_MAX={ATTN_MROWS_CHUNK}u\"")),
        "attn_partial_mrows_c256's SC_MAX drifted from ATTN_MROWS_CHUNK"
    );
}

/// The fp32 K-quant GEMV is chosen for decode and for an MTP verify batch by ONE predicate,
/// so a verify row and the decode row at its position cannot land on different numerics:
/// wherever the decode row takes the fp32 kernel, a verify batch of every row count up to the
/// multi-row bands' takes the twin, at every output width; and where decode does not, neither
/// does verify. An ordinary prefill batch, a verify batch past the bands and a device with
/// the parameter off take neither.
#[test]
fn kq_fma_decode_and_verify_share_one_choice() {
    use infr_core::DType::{Q4K, Q5K, Q6K, Q8_0};
    let max_verify = MROW_BANDS[MROW16_BAND].max_m;
    for dt in [Q4K, Q6K, Q5K, Q8_0] {
        for in_f in [256usize, 768, 2560, 100, 288] {
            for w_off in [0usize, 256, 96] {
                for breaches in [false, true] {
                    let decode = kq_fma_choice(true, dt, 1, in_f, w_off, false, breaches);
                    let takes = matches!(dt, Q4K | Q6K)
                        && in_f.is_multiple_of(256)
                        && w_off.is_multiple_of(256)
                        && !breaches;
                    let what = format!("{dt:?} in_f {in_f} w_off {w_off} breach {breaches}");
                    assert_eq!(decode, takes.then_some(KqFma::Decode), "{what}");
                    // The flag does not change what a decode row takes.
                    assert_eq!(
                        kq_fma_choice(true, dt, 1, in_f, w_off, true, breaches),
                        decode,
                        "{what}"
                    );
                    for m in 2..=max_verify + 2 {
                        let verify = kq_fma_choice(true, dt, m, in_f, w_off, true, breaches);
                        let want = (takes && m <= max_verify).then_some(KqFma::Verify);
                        assert_eq!(verify, want, "{what} m {m}");
                        assert_eq!(
                            kq_fma_choice(true, dt, m, in_f, w_off, false, breaches),
                            None,
                            "{what} m {m}: an ordinary batch took the verify kernel"
                        );
                    }
                    for m in 1..=max_verify {
                        for verify in [false, true] {
                            assert_eq!(
                                kq_fma_choice(false, dt, m, in_f, w_off, verify, breaches),
                                None,
                                "{what} m {m}: taken with the parameter off"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `gemv.kq_warp` / `gemv.kq_warp_rows` keeps the same decode+MTP-verify symmetry contract as
/// `kq_fma_choice`: decode and verify agree on every `(dt, nr, in_f, w_off, breaches)` tuple,
/// invalid `nr` values decline both, and turning the flag off declines both.
#[test]
fn kq_warp_decode_and_verify_share_one_choice() {
    use crate::gemm::KqWarpAct::F32;
    use infr_core::DType::{Q4K, Q5K, Q6K, Q8_0};
    let max_verify = MROW_BANDS[MROW16_BAND].max_m;
    for nr in [1usize, 2, 3, 4, 8] {
        for dt in [Q4K, Q6K, Q5K, Q8_0] {
            for in_f in [256usize, 768, 2560, 100, 288] {
                for w_off in [0usize, 256, 96] {
                    for breaches in [false, true] {
                        let decode =
                            kq_warp_choice(true, nr, F32, dt, 1, in_f, w_off, false, breaches);
                        let takes = matches!(nr, 2 | 4)
                            && matches!(dt, Q4K | Q6K)
                            && in_f.is_multiple_of(256)
                            && w_off.is_multiple_of(256)
                            && !breaches;
                        let what =
                            format!("{dt:?} nr {nr} in_f {in_f} w_off {w_off} breach {breaches}");
                        assert_eq!(decode, takes.then_some(KqFma::Decode), "{what}");
                        assert_eq!(
                            kq_warp_choice(true, nr, F32, dt, 1, in_f, w_off, true, breaches),
                            decode,
                            "{what}"
                        );
                        for m in 2..=max_verify + 2 {
                            let verify =
                                kq_warp_choice(true, nr, F32, dt, m, in_f, w_off, true, breaches);
                            let want = (takes && m <= max_verify).then_some(KqFma::Verify);
                            assert_eq!(verify, want, "{what} m {m}");
                            assert_eq!(
                                kq_warp_choice(true, nr, F32, dt, m, in_f, w_off, false, breaches),
                                None,
                                "{what} m {m}: an ordinary batch took the verify kernel"
                            );
                        }
                        for m in 1..=max_verify {
                            for verify in [false, true] {
                                assert_eq!(
                                    kq_warp_choice(
                                        false, nr, F32, dt, m, in_f, w_off, verify, breaches
                                    ),
                                    None,
                                    "{what} m {m}: taken with the parameter off"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// `gemv.kq_warp_act = exp_int8` resolves to int8 only where every int8 decode GEMV could run
/// (an accelerated int8 dot, `kernels.vulkan.mmv`, `mmv_mw.decode_int8` for the format, no
/// `moe_float` graph) and to f32 otherwise; `f32` is never changed. The one resolved format
/// then serves decode and verify alike, for both builds of every format and row count.
#[test]
fn kq_warp_int8_act_resolves_and_serves_decode_and_verify() {
    use crate::gemm::KqWarpAct::{ExpInt8, F32};
    use infr_core::DType::{Q4K, Q5K, Q6K};
    let dot = infr_core::backend::Capabilities {
        i8_dot: true,
        ..Default::default()
    };
    let no_dot = infr_core::backend::Capabilities::default();
    let vk = infr_core::config::VulkanCfg::default();
    let mut vk_no_mmv = vk.clone();
    vk_no_mmv.mmv = false;
    let tune = |s: &str| crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", s)]);
    let int8 =
        tune("gemv.kq_warp_act=exp_int8,mmv_mw.decode_int8@q4_k=true,mmv_mw.decode_int8@q6_k=true");
    let f32_act =
        tune("gemv.kq_warp_act=f32,mmv_mw.decode_int8@q4_k=true,mmv_mw.decode_int8@q6_k=true");
    let q4_off = tune(
        "gemv.kq_warp_act=exp_int8,mmv_mw.decode_int8@q4_k=false,mmv_mw.decode_int8@q6_k=true",
    );
    assert_eq!(int8.gemv_kq_warp_act, ExpInt8);
    assert_eq!(f32_act.gemv_kq_warp_act, F32);

    for dt in [Q4K, Q6K] {
        assert_eq!(
            kq_warp_act_for(&dot, &vk, &int8, dt, false),
            ExpInt8,
            "{dt:?}"
        );
        assert_eq!(
            kq_warp_act_for(&dot, &vk, &f32_act, dt, false),
            F32,
            "{dt:?}"
        );
        assert_eq!(
            kq_warp_act_for(&no_dot, &vk, &int8, dt, false),
            F32,
            "{dt:?}: no i8 dot"
        );
        assert_eq!(
            kq_warp_act_for(&dot, &vk_no_mmv, &int8, dt, false),
            F32,
            "{dt:?}: no mmv"
        );
        assert_eq!(
            kq_warp_act_for(&dot, &vk, &int8, dt, true),
            F32,
            "{dt:?}: moe_float"
        );
    }
    assert_eq!(
        kq_warp_act_for(&dot, &vk, &q4_off, Q4K, false),
        F32,
        "decode_int8@q4_k off"
    );
    assert_eq!(kq_warp_act_for(&dot, &vk, &q4_off, Q6K, false), ExpInt8);
    // A format `mmv_mw.decode_int8` has no qualifier for has no int8 decode arm.
    assert_eq!(
        kq_warp_act_for(&dot, &vk, &int8, infr_core::DType::F16, false),
        F32
    );
    // One it has (Q5_K) resolves to int8, but only Q4_K and Q6_K have a warp build, in either
    // format, so the choice declines it whichever way the activations go.
    assert_eq!(kq_warp_act_for(&dot, &vk, &int8, Q5K, false), ExpInt8);
    for act in [F32, ExpInt8] {
        assert_eq!(
            kq_warp_choice(true, 2, act, Q5K, 1, 256, 0, false, false),
            None
        );
    }

    let max_verify = MROW_BANDS[MROW16_BAND].max_m;
    for dt in [Q4K, Q6K] {
        for nr in [2usize, 4] {
            let decode = kq_warp_choice(true, nr, ExpInt8, dt, 1, 256, 0, false, false);
            assert_eq!(decode, Some(KqFma::Decode), "{dt:?} nr {nr}");
            assert_eq!(
                kq_warp_choice(true, nr, ExpInt8, dt, 1, 256, 0, true, false),
                decode
            );
            for m in 2..=max_verify + 2 {
                assert_eq!(
                    kq_warp_choice(true, nr, ExpInt8, dt, m, 256, 0, true, false),
                    (m <= max_verify).then_some(KqFma::Verify),
                    "{dt:?} nr {nr} m {m}"
                );
                assert_eq!(
                    kq_warp_choice(true, nr, ExpInt8, dt, m, 256, 0, false, false),
                    None,
                    "{dt:?} nr {nr} m {m}: an ordinary batch took the verify kernel"
                );
            }
        }
    }
}

/// `mmv_mw.q2_warp` shares one decode+MTP-verify predicate (`q2_warp_choice`) across every
/// mode (`off`/`nr2`/`k16_nr1`/`k16_nr2`), dtype, `decode_int8`, `moe_float`, `min_elems`,
/// 64-element `in_f`/`w_off` alignment, and `breaches` combination.
#[test]
fn q2_warp_decode_and_verify_share_one_choice() {
    use crate::gemm::Q2WarpMode;
    use infr_core::DType::{Pq2_0, Q2_0, Q4K, Q6K, Q8_0};
    let dot = infr_core::backend::Capabilities {
        i8_dot: true,
        ..Default::default()
    };
    let no_dot = infr_core::backend::Capabilities::default();
    let vk = infr_core::config::VulkanCfg::default();
    let mut vk_no_mmv = vk.clone();
    vk_no_mmv.mmv = false;
    let max_verify = MROW_BANDS[MROW16_BAND].max_m;

    for (mode_str, want_mode) in [
        ("off", Q2WarpMode::Off),
        ("nr2", Q2WarpMode::Nr2),
        ("k16_nr1", Q2WarpMode::K16Nr1),
        ("k16_nr2", Q2WarpMode::K16Nr2),
    ] {
        let t = crate::tuning::tests::fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                &format!("mmv_mw.q2_warp={mode_str},mmv_mw.min_elems=4096"),
            )],
        );
        assert_eq!(t.mmv_q2_warp, want_mode);

        for dt in [Q2_0, Pq2_0, Q4K, Q6K, Q8_0] {
            for (in_f, out_f) in [
                (64usize, 64usize),
                (128, 64),
                (64, 32),
                (96, 64),
                (192, 65),
                (256, 65),
            ] {
                for w_off in [0usize, 128, 64, 32] {
                    for moe_float in [false, true] {
                        for breaches in [false, true] {
                            let align = match dt {
                                Q2_0 => Some(64),
                                Pq2_0 => Some(128),
                                _ => None,
                            };
                            let takes = want_mode != Q2WarpMode::Off
                                && align.is_some_and(|a| {
                                    in_f.is_multiple_of(a) && w_off.is_multiple_of(a)
                                })
                                && in_f * out_f >= 4096
                                && !moe_float
                                && !breaches;
                            let what = format!(
                                "mode={mode_str} {dt:?} {in_f}x{out_f} w_off={w_off} \
                                 moe_float={moe_float} breaches={breaches}"
                            );
                            let decode = q2_warp_choice(
                                &dot, &vk, &t, dt, 1, in_f, out_f, w_off, false, moe_float,
                                breaches,
                            );
                            assert_eq!(
                                decode,
                                takes.then_some(Q2Warp::Decode(want_mode)),
                                "{what}"
                            );
                            assert_eq!(
                                q2_warp_choice(
                                    &dot, &vk, &t, dt, 1, in_f, out_f, w_off, true, moe_float,
                                    breaches,
                                ),
                                decode,
                                "{what}"
                            );
                            for m in 2..=max_verify + 2 {
                                let verify = q2_warp_choice(
                                    &dot, &vk, &t, dt, m, in_f, out_f, w_off, true, moe_float,
                                    breaches,
                                );
                                let want =
                                    (takes && m <= max_verify).then_some(Q2Warp::Verify(want_mode));
                                assert_eq!(verify, want, "{what} m={m}");
                                assert_eq!(
                                    q2_warp_choice(
                                        &dot, &vk, &t, dt, m, in_f, out_f, w_off, false, moe_float,
                                        breaches,
                                    ),
                                    None,
                                    "{what} m={m}: ordinary prefill took q2_warp verify"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // `decode_int8@q2_0=false`, `decode_int8@pq2_0=false`, `!caps.i8_dot`, and `!vk.mmv`
    // decline both decode and verify.
    let t_nr2 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mw.q2_warp=nr2,mmv_mw.min_elems=0")],
    );
    let t_q2_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mw.q2_warp=nr2,mmv_mw.min_elems=0,mmv_mw.decode_int8@q2_0=false",
        )],
    );
    let t_pq2_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mw.q2_warp=nr2,mmv_mw.min_elems=0,mmv_mw.decode_int8@pq2_0=false",
        )],
    );
    assert_eq!(t_nr2.mmv_q2_warp, Q2WarpMode::Nr2);
    for (m, mtp) in [(1usize, false), (4, true)] {
        for (dt, t_off) in [(Q2_0, &t_q2_off), (Pq2_0, &t_pq2_off)] {
            assert!(
                q2_warp_choice(&dot, &vk, &t_nr2, dt, m, 256, 64, 0, mtp, false, false).is_some()
            );
            assert_eq!(
                q2_warp_choice(&dot, &vk, t_off, dt, m, 256, 64, 0, mtp, false, false),
                None,
                "{dt:?} m={m}: decode_int8=false must decline q2_warp"
            );
            assert_eq!(
                q2_warp_choice(&no_dot, &vk, &t_nr2, dt, m, 256, 64, 0, mtp, false, false),
                None,
                "{dt:?} m={m}: !caps.i8_dot must decline q2_warp"
            );
            assert_eq!(
                q2_warp_choice(&dot, &vk_no_mmv, &t_nr2, dt, m, 256, 64, 0, mtp, false, false),
                None,
                "{dt:?} m={m}: !vk.mmv must decline q2_warp"
            );
        }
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
        SPLIT_K_ROW_LIMIT,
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

/// `lower_op` sends an F16/F32 `Op::Linear` to `float_linear` ahead of the multi-row GEMV, the
/// `_cm8` and int8 coopmat tiers and the native GEMV/GEMM arms. That order is only free while
/// none of them has a float build: a float build added to one of them would be skipped, not
/// taken, and this is where that shows.
#[test]
fn float_weights_skip_native_tiers() {
    use infr_core::DType::{F16, F32};
    for dt in [F16, F32] {
        assert!(!native_dense_supported(dt), "{dt:?}");
        assert!(crate::gemm::native_mrow_kernel_name(dt).is_none(), "{dt:?}");
        assert!(
            crate::gemm::native_mmv_mrow_kernel_name(dt).is_none(),
            "{dt:?}"
        );
        assert!(
            crate::gemm::native_gemm_warp_cm8_build_spv(dt).is_none(),
            "{dt:?}"
        );
        assert!(
            i8cm_kq_choice(dt, 512, 4096, 4096, 0, 96, 2).is_none(),
            "{dt:?}"
        );
        assert!(crate::linear::dense_stream_supported(dt), "{dt:?}");
    }
}

/// The int8 coopmat K-quant tile: the large tile once its own grid fills the device, the
/// medium one below that, and nothing for a dtype, k, weight offset or width off every tile
/// or a grid a 1-D workgroup id cannot reach.
#[test]
fn i8cm_kq_choice_picks_by_fill_and_shape() {
    use crate::gemm::I8cmTile::{L, M};
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Pq2_0, Q2K, Q2_0, Q3K, Q4K, Q4_0, Q4_1, Q5K, Q5_0, Q6K, Q8_0,
    };
    const CU: u32 = 96;
    // The large tile's fill per CU, as the 7900 XTX resolves it.
    let l = crate::tuning::tests::fixture_tuning("rx7900xtx-amdwin").i8cm_kq_l_fill_per_cu;
    // Qwen3-1.7B at pp512: the fused gate/up fills the device with the large tile; the
    // 2048-wide projections and the narrow K/V ones do not.
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 12288, 0, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2048, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Q6K, 512, 6144, 2048, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Q5K, 512, 2048, 1024, 0, CU, l), Some(M));
    for dt in [Q3K, Q2K, Iq4Xs] {
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 12288, 0, CU, l), Some(L));
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 2048, 0, CU, l), Some(M));
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 2048, 128, CU, l), None);
    }
    assert_eq!(i8cm_kq_choice(Q2_0, 512, 2048, 12288, 0, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Q2_0, 512, 2048, 2048, 0, CU, l), Some(M));
    // Q2_0 block alignment is 64: an odd 64-multiple of k (192) is off M's BK_STEP=4 (128),
    // so it falls back to L when out_f % 128 == 0 and returns None otherwise; w_off % 64 == 0
    // is accepted while 32 is rejected.
    assert_eq!(i8cm_kq_choice(Q2_0, 128, 192, 128, 64, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Q2_0, 128, 192, 64, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q2_0, 128, 256, 128, 32, CU, l), None);
    // PQ2_0 block alignment is 128: k and w_off must be multiples of 128; 64/192 are rejected.
    assert_eq!(i8cm_kq_choice(Pq2_0, 512, 2048, 12288, 0, CU, l), Some(L));
    assert_eq!(i8cm_kq_choice(Pq2_0, 512, 2048, 2048, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Pq2_0, 128, 256, 64, 128, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Pq2_0, 128, 192, 128, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Pq2_0, 128, 256, 128, 64, CU, l), None);
    // 32-element formats (Q8_0, Q4_0, Q4_1, IQ4_NL): 32-element block alignment accepts odd
    // 32-multiple w_off (32); odd 64-multiple k (192) falls back to L (BK_STEP=2); odd
    // 32-multiple k (96) is off both tiles and returns None.
    for dt in [Q8_0, Q4_0, Q4_1, Iq4Nl] {
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 12288, 0, CU, l), Some(L));
        assert_eq!(i8cm_kq_choice(dt, 512, 2048, 2048, 0, CU, l), Some(M));
        assert_eq!(i8cm_kq_choice(dt, 128, 256, 64, 32, CU, l), Some(M));
        assert_eq!(i8cm_kq_choice(dt, 128, 192, 128, 32, CU, l), Some(L));
        assert_eq!(i8cm_kq_choice(dt, 128, 192, 64, 0, CU, l), None);
        assert_eq!(i8cm_kq_choice(dt, 128, 96, 128, 0, CU, l), None);
    }
    // The threshold scales with the device.
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2048, 0, 32, l), Some(L));
    // A width the large tile cannot cover takes the medium one even when it would fill.
    assert_eq!(i8cm_kq_choice(Q4K, 4096, 2048, 64 * 401, 0, CU, l), Some(M));
    assert_eq!(i8cm_kq_choice(Q5_0, 512, 2048, 2048, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2080, 2048, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2048, 128, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 512, 2048, 2016, 0, CU, l), None);
    assert_eq!(i8cm_kq_choice(Q4K, 8192, 2048, 151_936, 0, CU, l), None);
}

/// The dp4a K-quant GEMM takes a K-quant Linear past one half token tile whose k, weight
/// offset and width fit its tile and whose grid a 1-D workgroup id reaches; everything else
/// keeps the per-dtype mmq tile, as does every shape with `gemm.dp4a_kq` off.
#[test]
fn dp4a_kq_ok_gates_dtype_shape_and_rows() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{Q4K, Q5K, Q6K, Q8_0};
    let on = fixture_tuning("unknown");
    assert!(dp4a_kq_ok(&on, Q4K, 128, 2048, 12288, 0));
    assert!(dp4a_kq_ok(&on, Q5K, 512, 2048, 1024, 0));
    assert!(dp4a_kq_ok(&on, Q6K, 128, 6144, 2048, 0));
    assert!(dp4a_kq_ok(&on, Q4K, 65, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 64, 2048, 2048, 0));
    let low = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.dp4a_kq_min_rows=32")]);
    assert!(dp4a_kq_ok(&low, Q4K, 33, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&low, Q4K, 32, 2048, 2048, 0));
    let high = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.dp4a_kq_min_rows=128")]);
    assert!(!dp4a_kq_ok(&high, Q4K, 128, 2048, 2048, 0));
    assert!(dp4a_kq_ok(&high, Q4K, 129, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q8_0, 128, 2048, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 128, 2080, 2048, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 128, 2048, 2048, 128));
    assert!(!dp4a_kq_ok(&on, Q4K, 128, 2048, 2016, 0));
    assert!(!dp4a_kq_ok(&on, Q4K, 128 * 1024, 2048, 151_936, 0));
    let off = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.dp4a_kq=false")]);
    assert!(!dp4a_kq_ok(&off, Q4K, 128, 2048, 12288, 0));
}

/// `mmq_wide_ok` gates on `gemm.mmq_wide` (`off` / `128x64` / `128x128`), `gemm.mmq_wide_min_m`,
/// supported dtypes, `in_f % 64`, `out_f % bn`, format-specific `w_off` alignment, and the
/// device's shared-memory budget (both plain and `lo`).
#[test]
fn mmq_wide_ok_gates_tile_min_m_dtype_shape_and_shared() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    use infr_core::DType::{Pq2_0, Q2_0, Q4K, Q5K, Q5_0, Q6K, Q8_0};
    const SH32K: usize = 32 * 1024;

    let off = fixture_tuning("unknown");
    assert!(!mmq_wide_ok(&off, SH32K, Q4K, false, 128, 2048, 2048, 0));

    let t64 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.mmq_wide=128x64")]);
    for dt in [Q4K, Q6K, Q5_0, Q8_0, Q2_0, Pq2_0] {
        for lo in [false, true] {
            assert!(mmq_wide_ok(&t64, SH32K, dt, lo, 65, 256, 64, 0));
            assert!(!mmq_wide_ok(&t64, SH32K, dt, lo, 64, 256, 64, 0));
        }
    }
    // Unsupported dtype, zero or unaligned k/n/w_off, and insufficient shared memory.
    assert!(!mmq_wide_ok(&t64, SH32K, Q5K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 0, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 256, 0, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q8_0, false, 128, 96, 128, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 256, 96, 0));
    assert!(!mmq_wide_ok(&t64, SH32K, Q4K, false, 128, 256, 128, 32));
    assert!(!mmq_wide_ok(&t64, SH32K, Q6K, false, 128, 256, 128, 128));
    assert!(mmq_wide_ok(&t64, SH32K, Q5_0, false, 128, 1152, 64, 32));
    assert!(mmq_wide_ok(&t64, SH32K, Q8_0, true, 128, 1152, 64, 32));
    assert!(!mmq_wide_ok(&t64, SH32K, Q5_0, false, 128, 1152, 64, 16));
    assert!(mmq_wide_ok(&t64, SH32K, Q2_0, false, 128, 1152, 64, 64));
    assert!(mmq_wide_ok(&t64, SH32K, Q2_0, true, 128, 1152, 64, 128));
    assert!(!mmq_wide_ok(&t64, SH32K, Q2_0, false, 128, 1152, 64, 32));
    assert!(!mmq_wide_ok(&t64, SH32K, Q2_0, true, 128, 96, 64, 0));
    assert!(mmq_wide_ok(&t64, SH32K, Pq2_0, false, 128, 1152, 64, 128));
    assert!(mmq_wide_ok(&t64, SH32K, Pq2_0, true, 128, 1152, 64, 256));
    assert!(!mmq_wide_ok(&t64, SH32K, Pq2_0, false, 128, 1152, 64, 64));
    assert!(!mmq_wide_ok(&t64, SH32K, Pq2_0, true, 128, 192, 64, 0));

    let t128 = fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "gemm.mmq_wide=128x128,gemm.mmq_wide_min_m=128")],
    );
    assert!(mmq_wide_ok(&t128, SH32K, Q4K, true, 128, 256, 128, 256));
    assert!(!mmq_wide_ok(&t128, SH32K, Q4K, true, 127, 256, 128, 256));
    assert!(!mmq_wide_ok(&t128, SH32K, Q4K, false, 128, 256, 64, 0));
    // Tight shared-memory cap allows plain 128x128 (20,480 B) but rejects lo (29,696 B).
    assert!(mmq_wide_ok(&t128, 24 * 1024, Q4K, false, 128, 256, 128, 0));
    assert!(!mmq_wide_ok(&t128, 24 * 1024, Q4K, true, 128, 256, 128, 0));
}

/// [`split_k_window`] for `cu` compute units at the defaults, with the CU scaling on (`true`,
/// as the `amd-proprietary-split-k` row sets it) or off (every other driver).
fn window(cu: u32, scale: bool) -> usize {
    let mut t = crate::tuning::tests::fixture_tuning("unknown");
    t.split_k_scale_by_cu = scale;
    split_k_window(&t, cu)
}

/// With the compute-unit count known, the window scales with it: on a 96-CU part the
/// 128-wg pp512 projections the fixed window left on the plain tile now split, and a filled
/// grid still does not.
#[test]
fn split_k_plan_scales_with_compute_units() {
    // (m, in_f, out_f) → splits on 96 CUs: Qwen3-30B-A3B attn_output, SmolLM3 ffn_down,
    // ERNIE-4.5 shared-expert up (192 wgs), and a filled 384-wg grid.
    assert_eq!(split_k_plan(512, 4096, 2048, window(96, true), 1024, 8), 8);
    assert_eq!(split_k_plan(512, 11008, 2048, window(96, true), 1024, 8), 8);
    assert_eq!(split_k_plan(512, 2560, 3072, window(96, true), 1024, 8), 4);
    assert_eq!(split_k_plan(512, 2048, 6144, window(96, true), 1024, 8), 1);
    // The fixed window leaves the 128-wg shape whole.
    assert_eq!(split_k_plan(512, 4096, 2048, window(0, true), 1024, 8), 1);
    // `split_k.min_k` and `split_k.max_splits` overrides change the floor and cap cleanly.
    let tuned_min_k = crate::tuning::tests::fixture_tuning_env(
        "rx7900xtx-amdwin",
        &[("INFR_TUNE", "split_k.min_k=4096,split_k.max_splits=16")],
    );
    assert_eq!(split_k_plan_for(&tuned_min_k, 96, 512, 2560, 2048), 1);
    assert_eq!(split_k_plan_for(&tuned_min_k, 96, 64, 4096, 1024), 16);
    let disabled = crate::tuning::tests::fixture_tuning_env(
        "rx7900xtx-amdwin",
        &[("INFR_TUNE", "split_k.max_splits=1")],
    );
    assert_eq!(split_k_plan_for(&disabled, 96, 512, 4096, 2048), 1);
}

/// A small or unknown CU count never narrows the window below the fixed one: every shape
/// splits exactly as the fixed window splits it (the 2-CU iGPU and the unknown-count case
/// behave as before the count was used).
#[test]
fn split_k_plan_small_or_unknown_cu_is_the_fixed_window() {
    for cu in [0u32, 1, 2, 16, 31, 32] {
        for &m in &[1usize, 16, 64, 256, 512, 1024] {
            for &(in_f, out_f) in &[(4096usize, 2048usize), (2048, 512), (262144, 2816)] {
                assert_eq!(
                    split_k_plan(m, in_f, out_f, window(cu, true), 1024, 8),
                    split_k_plan(m, in_f, out_f, window(0, true), 1024, 8),
                    "cu={cu} m={m} in_f={in_f} out_f={out_f}"
                );
            }
        }
    }
    // The DiffusionGemma soft-embedding shape (m=256, k=262144, n=2816 → 88 wgs) keeps its
    // split on 2 CUs — a narrower window would drop it to the slow `matmul_proj` tile.
    assert_eq!(split_k_plan(256, 262144, 2816, window(2, true), 1024, 8), 2);
}

/// Only the measured driver gets the scaled window: with `split_k.scale_by_cu` off (every
/// driver but the AMD proprietary one) the CU count is ignored, and the two local devices
/// resolve the scaling exactly as the old driver rule did.
#[test]
fn split_k_scaling_is_limited_to_the_measured_driver() {
    assert_eq!(window(96, true), 384);
    assert_eq!(window(96, false), 128);
    assert_eq!(
        split_k_plan(512, 4096, 2048, window(96, false), 1024, 8),
        1,
        "an unmeasured driver must keep the fixed window"
    );
    for (fixture, scaled) in [
        ("rx7900xtx-amdwin", true),
        ("raphael-igpu-amdwin", true),
        ("rx7900xtx-radv", false),
        ("nvidia-rtx2080ti", false),
        ("intel-arc-a770-anv", false),
        ("unknown", false),
    ] {
        let t = crate::tuning::tests::fixture_tuning(fixture);
        assert_eq!(t.split_k_scale_by_cu, scaled, "{fixture}");
    }
}

/// #6: the extracted `split_k_plan` must reproduce the copy-pasted narrow-grid/splits formula
/// exactly (it fed the resident native-quant arm, the F16 split-K arm, and the streamed route)
/// when the compute-unit count is unknown.
#[test]
fn split_k_plan_matches_inline_formula() {
    let inline = |m: usize, in_f: usize, out_f: usize| -> usize {
        let narrow_grid = m.div_ceil(64) * (out_f / 128).max(1);
        if out_f.is_multiple_of(128) && in_f >= 1024 && narrow_grid < 128 {
            (256 / narrow_grid).next_power_of_two().clamp(1, 8)
        } else {
            1
        }
    };
    for &m in &[1usize, 16, 17, 64, 128, 256, 512, 1024] {
        for &in_f in &[256usize, 512, 1024, 2048, 4096, 6144, 262144] {
            for &out_f in &[128usize, 256, 512, 1024, 1152, 2048, 2816, 4096, 6144, 8192] {
                assert_eq!(
                    split_k_plan(m, in_f, out_f, window(0, true), 1024, 8),
                    inline(m, in_f, out_f),
                    "split_k_plan mismatch at m={m} in_f={in_f} out_f={out_f}"
                );
            }
        }
    }
}

/// The fp32 K-quant tile's split-K plan fills the device at a small grid, and backs off to a
/// smaller slice count rather than cut k off a 256-element block boundary.
#[test]
fn kq_fma_split_plan_fills_the_grid_and_keeps_k_block_aligned() {
    // A grid that already fills the device takes no slices; a tiny one takes the maximum.
    assert_eq!(kq_fma_split_plan(4096, 4096, 8192, 64, 36, 8), 1);
    assert_eq!(kq_fma_split_plan(2, 4096, 256, 64, 36, 8), 8);
    // k must stay a whole number of 256-element blocks per slice: 768 is three blocks, which
    // cannot halve, so the plan backs all the way off to the direct tile.
    assert_eq!(kq_fma_split_plan(2, 768, 256, 64, 36, 8), 1);
    assert_eq!(kq_fma_split_plan(2, 1024, 256, 64, 36, 8), 4);
    // Below one full slice there is nothing to split.
    assert_eq!(kq_fma_split_plan(2, 256, 256, 64, 36, 8), 1);
    // The wide tile halves the grid, so it needs more slices to fill the same device.
    assert_eq!(kq_fma_split_plan(2, 4096, 512, 64, 1, 8), 1);
    assert_eq!(kq_fma_split_plan(2, 4096, 512, 128, 1, 8), 2);
}

/// The fp32 K-quant tile is planned against the device, so the tier never picks a build it
/// cannot create or a grid it cannot dispatch: the wide tile needs its own shared memory, the
/// narrow one its smaller budget, and a grid past `maxComputeWorkGroupCount[0]` declines the
/// kernel (the caller then takes the arms it had before), where recording it would fail.
#[test]
fn kq_fma_plan_fits_the_device() {
    use crate::gemm::native_gemm_kq_fma_shared_bytes as need;
    let def = crate::tuning::tests::fixture_tuning("unknown");
    let fill = KqFmaFill::of(&def);
    let spec_min = Recorder::MAX_GROUP_COUNT_X;
    let big = 64 * 1024;
    // A tall prefill of a wide output: the wide tile fills the device at one slice
    // (4 row tiles x 32 column tiles, 8 groups per compute unit).
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, big, spec_min, fill),
        Some((128, 1))
    );
    // Shared memory for the narrow tile only: the narrow one, still filling the device.
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, need(128) - 1, spec_min, fill),
        Some((64, 1))
    );
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, need(64), spec_min, fill),
        Some((64, 1))
    );
    // Below the narrow tile's budget no build can be created.
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, need(64) - 1, spec_min, fill),
        None
    );
    // A 262k-vocab head at a 4096-row chunk: 32 row tiles x 2048 column tiles is past the
    // guaranteed minimum, and fits a device that reports a wider limit.
    assert_eq!(
        kq_fma_plan(4096, 4096, 262_144, 16, big, spec_min, fill),
        None
    );
    assert_eq!(
        kq_fma_plan(4096, 4096, 262_144, 16, big, 65_536, fill),
        Some((128, 1))
    );
    // Without the wide tile's memory the same head needs twice the groups.
    assert_eq!(
        kq_fma_plan(4096, 4096, 262_144, 16, need(64), 65_536, fill),
        None
    );
    // The k slices count against the limit too, and are halved before the kernel is declined.
    // (One row tile x four column tiles x eight slices.)
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 32, fill), Some((64, 8)));
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 31, fill), Some((64, 4)));
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 4, fill), Some((64, 1)));
    assert_eq!(kq_fma_plan(2, 4096, 256, 16, big, 3, fill), None);
    // `gemm_kq_fma.wide_fill_per_cu` raises the wide tile's grid floor (its 128 groups no
    // longer give 16 CUs 17 each), and `gemm_kq_fma.split_k_per_cu` lowers the split aim.
    let tuned = |tune: &str| {
        KqFmaFill::of(&crate::tuning::tests::fixture_tuning_env(
            "unknown",
            &[("INFR_TUNE", tune)],
        ))
    };
    let wide17 = tuned("gemm_kq_fma.wide_fill_per_cu=17");
    assert_eq!(
        kq_fma_plan(512, 4096, 4096, 16, big, spec_min, wide17),
        Some((64, 1))
    );
    let split1 = tuned("gemm_kq_fma.split_k_per_cu=1");
    assert_eq!(
        kq_fma_plan(2, 4096, 256, 16, big, 32, split1),
        Some((64, 4))
    );
}

/// The non-coopmat prefill tier's choice over plain device facts, so a test needs no Vulkan
/// device: capability bits, kernel switches and tuning are values, not a backend.
fn nc_tier<'a>(
    caps: &'a infr_core::backend::Capabilities,
    vk: &'a infr_core::config::VulkanCfg,
    tuning: &'a crate::tuning::Tuning,
) -> NcTier<'a> {
    NcTier {
        caps,
        vk,
        tuning,
        max_x: Recorder::MAX_GROUP_COUNT_X,
        demote_int8_mrow: false,
    }
}

/// A device without cooperative matrices (the only kind that takes the non-coopmat tier), with
/// the packed int8 dot on or off.
fn nc_caps(i8_dot: bool) -> infr_core::backend::Capabilities {
    infr_core::backend::Capabilities {
        i8_dot,
        compute_units: 16,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    }
}

/// The tuning profile with `gemm.kq_fma` on and the host dispatch thresholds at their shipped
/// defaults (`Tuning::default()` leaves every field zeroed, so `gemm_float_coopmat` is off
/// here, unlike the resolved default), except `mmv_mw_min_elems` (`2 << 20`),
/// `mmv_mrow_min_elems` (`8 << 20`), and `mmv_mrow_min_m` (`3`), which stay pinned to the
/// legacy floors so the `kq_fma` tests continue exercising the below-floor and `m = 2`
/// branches.
fn kq_tuning() -> crate::tuning::Tuning {
    crate::tuning::Tuning {
        gemm_kq_fma: true,
        gemm_kq_fma_wide_fill_per_cu: 1,
        gemm_kq_fma_split_k_per_cu: 8,
        gemv_kq_fma_min_wg_per_cu: 4,
        gemm_proj_warp_min_m: 768,
        gemv_sg_rows: 2,
        gemv_sg_min_out: 2048,
        gemv_sg_max_out: 8192,
        gemv_id_sg_rows: 2,
        gemv_id_sg_min_out: 2048,
        gemv_id_sg_max_out: 8192,
        moe_small_m: 8,
        moe_int8_experts: true,
        gemm_mmq: true,
        mmv_mrow_enabled: true,
        mmv_decode_enabled: true,
        mmv_mw_min_elems: 2 << 20,
        mmv_mrow_min_elems: 8 << 20,
        mmv_mrow_min_m: 3,
        mmv_mrow_narrow_max_m: 4,
        mmv_mrow_max_m: 16,
        mmv_mrow_max_out_f: 65536,
        mmv_mrow_wide_out_f_max: 65536,
        mmv_mrow_m16_wide_out_f_max: 65536,
        mmv_mrow_prefill_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        ..Default::default()
    }
}

/// A graph holding one `Op::Linear` per `(dtype, m, in_f, out_f)`, in order.
fn prefill_graph(linears: &[(DType, usize, usize, usize)]) -> Graph {
    let mut g = Graph::new();
    for &(dt, m, in_f, out_f) in linears {
        let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let y = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst: y,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
    }
    g
}

/// The route a `dt` prefill Linear (64 x 256 x 256) takes on a coopmat device under the two
/// switches and the caller's coopmat flag: whether its capabilities lost f16 coopmat, and the
/// non-coopmat arm `nc_gemm_choice` then picks.
fn coopmat_switch_choice(
    dt: DType,
    float_coopmat: bool,
    quant_coopmat: bool,
    coopmat: bool,
) -> (bool, Option<NcGemm>) {
    let caps = infr_core::backend::Capabilities {
        coopmat_f16: Some(infr_core::backend::COOPMAT_TILE_16),
        ..nc_caps(true)
    };
    assert!(caps.f16_coopmat());
    let (vk, tuning) = (infr_core::config::VulkanCfg::default(), kq_tuning());
    let seen = gemm_route_caps(&caps, dt, float_coopmat, quant_coopmat, coopmat);
    let t = NcTier {
        caps: seen.as_ref().unwrap_or(&caps),
        ..nc_tier(&caps, &vk, &tuning)
    };
    let g = prefill_graph(&[(dt, 64, 256, 256)]);
    (
        seen.as_ref().is_some_and(|c| !c.f16_coopmat()),
        nc_gemm_choice(t, &g, dt, true, 64, 256, 256, 0),
    )
}

/// `gemm.float_coopmat` and the caller's coopmat flag decide the capabilities a Linear's route
/// choice sees: F16 and BF16 lose f16 coopmat only when the switch is off (and so resolve to
/// the fma GEMM on a coopmat device), K-quant and F32 weights never follow the switch, and a
/// caller that turned coopmat off drops it for every dtype.
#[test]
fn float_coopmat_off_sends_f16_and_bf16_to_the_fma_gemm() {
    for dt in [DType::F16, DType::Bf16] {
        assert_eq!(
            coopmat_switch_choice(dt, true, true, true),
            (false, None),
            "{dt:?} default"
        );
        assert_eq!(
            coopmat_switch_choice(dt, false, true, true),
            (true, Some(NcGemm::Fma)),
            "{dt:?} switch off"
        );
    }
    for dt in [DType::Q4K, DType::F32] {
        assert_eq!(
            coopmat_switch_choice(dt, false, true, true),
            (false, None),
            "{dt:?} switch off"
        );
    }
    for dt in [DType::F16, DType::Bf16, DType::Q4K, DType::F32] {
        assert!(
            coopmat_switch_choice(dt, true, true, false).0,
            "{dt:?} caller off"
        );
    }
}

/// `gemm.quant_coopmat` off drops f16 coopmat for every quantized weight (so the Linear takes
/// the non-coopmat tier: the dp4a mmq GEMM for the formats it covers, nothing for one it does
/// not, which then falls to the scalar GEMV), and leaves F16, BF16 and F32 alone; on is the
/// coopmat route.
#[test]
fn quant_coopmat_off_sends_quantized_weights_to_the_non_coopmat_tier() {
    // `kq_tuning` has `gemm.kq_fma` on, so the formats the fp32 K-quant tile covers take it
    // and the others the dp4a mmq GEMM.
    let kq = Some(NcGemm::KqFma { bn: 64, splits: 1 });
    for (dt, off) in [
        (DType::Q4K, kq),
        (DType::Q6K, kq),
        (DType::Q4_0, kq),
        (DType::Q5K, Some(NcGemm::Mmq)),
        (DType::Q8_0, Some(NcGemm::Mmq)),
    ] {
        assert_eq!(
            coopmat_switch_choice(dt, true, true, true),
            (false, None),
            "{dt:?} default"
        );
        assert_eq!(
            coopmat_switch_choice(dt, true, false, true),
            (true, off),
            "{dt:?} switch off"
        );
        // The float switch does not move a quantized weight.
        assert_eq!(
            coopmat_switch_choice(dt, false, true, true),
            (false, None),
            "{dt:?} float switch off"
        );
    }
    // No dp4a mmq build and no kq_fma tile: the tier has no GEMM for it.
    assert_eq!(
        coopmat_switch_choice(DType::Iq1S, true, false, true),
        (true, None)
    );
    for dt in [DType::F16, DType::Bf16, DType::F32] {
        assert_eq!(
            coopmat_switch_choice(dt, true, false, true),
            (false, None),
            "{dt:?} quant switch off"
        );
    }
}

/// `gemm.kq_fma` may be chosen only when the whole prefill is f32: a graph of Q4_K Linears the
/// fp32 tile covers takes the tile; the same graph with one Q5_0 Linear the tile cannot cover
/// (it falls to the int8 `mmq` tile) takes the int8 `mmq` for every Linear instead, the Q4_K
/// ones included. On a device without the packed int8 dot that Q5_0 Linear has no int8 arm, so
/// the phase stays f32 and the Q4_K Linears keep the tile.
#[test]
fn the_fp32_kq_tile_is_chosen_only_into_an_f32_prefill() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // Q4_K with in_f a multiple of 256: covered, so nothing here runs int8.
    let covered = prefill_graph(&[(DType::Q4K, 32, 1024, 1024)]);
    assert!(prefill_is_f32_only(t, &covered));
    assert!(matches!(
        nc_gemm_choice(t, &covered, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::KqFma { .. })
    ));
    // gemma-3-1b's mixture: Q5_0 with in_f = 1152 has no fp32 tile (in_f % 256 != 0), so it
    // takes the int8 `mmq` tile. The Q4_K Linear beside it must not take the fp32 tile into
    // the same phase.
    let mixed = prefill_graph(&[(DType::Q4K, 32, 1024, 1024), (DType::Q5_0, 32, 1152, 1152)]);
    assert!(!prefill_is_f32_only(t, &mixed));
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::Mmq)
    );
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Q5_0, true, 32, 1152, 1152, 0),
        Some(NcGemm::Mmq)
    );
    // Without the packed int8 dot Q5_0 has no int8 arm: the phase is f32 and the tile stays.
    let no_dot = nc_caps(false);
    let t = nc_tier(&no_dot, &vk, &tuning);
    assert!(prefill_is_f32_only(t, &mixed));
    assert!(matches!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::KqFma { .. })
    ));
    // `gemm.mmq` off is the same phase: no Linear takes the int8 mmq tile, so the prefill is
    // f32 and the Q4_K Linear takes the fp32 tile beside it. A weight that tile does not cover
    // (Q5_0) has no int8 arm and no fma tile, so it keeps the scalar GEMV.
    let mmq_off = crate::tuning::Tuning {
        gemm_mmq: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &mmq_off);
    assert!(prefill_is_f32_only(t, &mixed));
    assert!(matches!(
        nc_gemm_choice(t, &mixed, DType::Q4K, true, 32, 1024, 1024, 0),
        Some(NcGemm::KqFma { .. })
    ));
    assert_eq!(
        nc_gemm_choice(t, &mixed, DType::Q5_0, true, 32, 1152, 1152, 0),
        None
    );
}

/// An int8-activation multi-row GEMV is an int8 phase, which `prefill_is_f32_only` reports and
/// `mrow_arm` takes on its own: Q4_K at 4 rows, 4096x4096 (16.7M elements — past the int8
/// kernel's 8M floor) takes `native_mmv_mrow` on int8 activations. Where `gemm.kq_fma` asks
/// for the fp32 tile, `quant_linear` demotes that arm (`mrow_tier_of`): the f32 multi-row GEMV
/// runs at 4 rows, and the tile from 9 rows up; `gemm.kq_fma` off keeps the int8 phase and the
/// `mmq` tile. At 2 rows the int8 gate does not apply (`m >= 3` and the output-identical
/// verify rule), the f32 dequant mrow runs, and the phase stays f32.
#[test]
fn an_int8_multi_row_gemv_is_an_int8_phase_the_fp32_tile_demotes() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    let int8 = prefill_graph(&[(DType::Q4K, 4, 4096, 4096)]);
    assert_eq!(
        mrow_arm(t, &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert!(!prefill_is_f32_only(t, &int8));
    assert!(prefill_is_f32_only(t.demoting_int8_mrow(), &int8));
    assert!(kq_f32_prefill(t, &int8));
    assert_eq!(
        mrow_arm(mrow_tier_of(t, &int8, 4), &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert!(matches!(
        nc_gemm_choice(t, &int8, DType::Q4K, true, 4, 4096, 4096, 0),
        Some(NcGemm::KqFma { .. })
    ));
    let kq_off = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..kq_tuning()
    };
    let t_off = nc_tier(&caps, &vk, &kq_off);
    assert!(!kq_f32_prefill(t_off, &int8));
    assert_eq!(
        mrow_arm(
            mrow_tier_of(t_off, &int8, 4),
            &int8,
            DType::Q4K,
            4,
            4096,
            4096
        ),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        nc_gemm_choice(t_off, &int8, DType::Q4K, true, 4, 4096, 4096, 0),
        Some(NcGemm::Mmq)
    );
    let f32_row = prefill_graph(&[(DType::Q4K, 2, 4096, 4096)]);
    assert_eq!(
        mrow_arm(t, &f32_row, DType::Q4K, 2, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t, &f32_row));
    assert!(matches!(
        nc_gemm_choice(t, &f32_row, DType::Q4K, true, 2, 4096, 4096, 0),
        Some(NcGemm::KqFma { .. })
    ));
    // `mmv_mrow.enabled` off takes the int8 arm away and leaves the f32 one, so the same 4-row
    // prefill phase is f32 and the fp32 tile is chosen into it.
    let mrow_off = crate::tuning::Tuning {
        mmv_mrow_enabled: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &mrow_off);
    assert_eq!(
        mrow_arm(t, &int8, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t, &int8));
    assert!(matches!(
        nc_gemm_choice(t, &int8, DType::Q4K, true, 4, 4096, 4096, 0),
        Some(NcGemm::KqFma { .. })
    ));
}

/// The tuning an int8 prefill on a device without a tiled path for the weight runs: the int8
/// multi-row GEMV with no element floor and a `min_m` row floor.
fn untiled_tuning(untiled_int8: bool, min_m: usize) -> crate::tuning::Tuning {
    crate::tuning::Tuning {
        mmv_mrow_min_elems: 0,
        mmv_mrow_min_m: min_m,
        mmv_mrow_untiled_int8: untiled_int8,
        ..kq_tuning()
    }
}

/// A Q8_0 `Linear` of 16 outputs (Qwen3.5's `ssm_alpha`/`ssm_beta`) past the multi-row bands
/// takes the int8 multi-row GEMV in chunks of the band maximum, covering every row once; with
/// `mmv_mrow.untiled_int8` off it has no chunk, and a shape the tiled tier takes never does.
#[test]
fn an_untiled_linear_past_the_bands_takes_the_int8_gemv_in_chunks() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let (on, off) = (untiled_tuning(true, 2), untiled_tuning(false, 2));
    let (t_on, t_off) = (nc_tier(&caps, &vk, &on), nc_tier(&caps, &vk, &off));
    let g = prefill_graph(&[(DType::Q8_0, 64, 1024, 16)]);
    assert_eq!(
        untiled_int8_chunk(t_on, &g, DType::Q8_0, 64, 1024, 16),
        Some(16)
    );
    assert_eq!(
        untiled_int8_chunk(t_off, &g, DType::Q8_0, 64, 1024, 16),
        None
    );
    // The same Linear inside the bands is `mrow_arm`'s, and a tileable one is the tiled tier's.
    assert_eq!(
        untiled_int8_chunk(t_on, &g, DType::Q8_0, 12, 1024, 16),
        None
    );
    assert_eq!(
        untiled_int8_chunk(t_on, &g, DType::Q8_0, 64, 1024, 64),
        None
    );
    // Chunking covers every row once: a one-row tail (33), a full last chunk (64) and a four-row
    // tail (180).
    for (m, tail) in [(33, 1), (64, 16), (180, 4)] {
        assert_eq!(
            untiled_int8_chunk(t_on, &g, DType::Q8_0, m, 1024, 16),
            Some(16)
        );
        let chunks: Vec<_> = crate::recorder::row_chunks(m, 16).collect();
        assert_eq!(chunks.last().map(|c| c.1), Some(tail), "m = {m}");
        let mut next = 0;
        for (row0, rows) in chunks {
            assert_eq!(row0, next, "m = {m}: chunks leave a gap or overlap");
            assert!((1..=16).contains(&rows), "m = {m}");
            next += rows;
        }
        assert_eq!(next, m);
    }
    // The row floor binds the full chunk only: a tail below it (1 and 2 rows at 33 and 34)
    // still takes the int8 arm, and a floor past the chunk takes the route away.
    for min_m in [3, 8] {
        let tuning = untiled_tuning(true, min_m);
        let t = nc_tier(&caps, &vk, &tuning);
        for m in [33, 34] {
            assert_eq!(
                untiled_int8_chunk(t, &g, DType::Q8_0, m, 1024, 16),
                Some(16),
                "min_m = {min_m}, m = {m}"
            );
        }
    }
    let past_chunk = untiled_tuning(true, 17);
    let t = nc_tier(&caps, &vk, &past_chunk);
    assert_eq!(untiled_int8_chunk(t, &g, DType::Q8_0, 33, 1024, 16), None);
    // Chunk offsets that would break the offset alignment keep the per-row GEMV: `in_f = 96`
    // puts a chunk's scales at 16 * 3 * 2 = 96 bytes.
    assert_eq!(untiled_int8_chunk(t_on, &g, DType::Q8_0, 64, 96, 16), None);
}

/// An int8 prefill phase holding such a Linear is not f32-only, so the fp32 K-quant tile is
/// never chosen into it; with `mmv_mrow.untiled_int8` off, or with the int8 arm demoted, the
/// Linear is f32 and the phase stays f32.
#[test]
fn an_untiled_int8_linear_makes_its_prefill_phase_int8() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let (on, off) = (untiled_tuning(true, 2), untiled_tuning(false, 2));
    let (t_on, t_off) = (nc_tier(&caps, &vk, &on), nc_tier(&caps, &vk, &off));
    let g = prefill_graph(&[(DType::Q8_0, 64, 1024, 16)]);
    // With `gemm.kq_fma` on, this graph's only Linear is the one the phase's f32-ness turns
    // on, so the fp32 tile's demotion takes the route away; off, the chunks run.
    let no_kq = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..untiled_tuning(true, 2)
    };
    assert_eq!(
        prefill_route(nc_tier(&caps, &vk, &no_kq), &g, DType::Q8_0, 64, 1024, 16),
        PrefillRoute::MrowInt8Chunked
    );
    assert_eq!(
        prefill_route(t_off, &g, DType::Q8_0, 64, 1024, 16),
        PrefillRoute::Gemm(None)
    );
    assert_eq!(
        prefill_route(t_on, &g, DType::Q8_0, 64, 1024, 16),
        PrefillRoute::Gemm(None)
    );
    assert!(!prefill_is_f32_only(t_on, &g));
    assert!(prefill_is_f32_only(t_off, &g));
    assert!(prefill_is_f32_only(t_on.demoting_int8_mrow(), &g));
}

/// What `quant_linear` dispatches for a `dt` Linear of `m` rows on `t`'s device: the multi-row
/// GEMV arm `mrow_arm` gives it under `mrow_tier_of`, else the tiled GEMM `nc_gemm_choice`
/// picks.
#[derive(Debug, PartialEq, Eq)]
enum PrefillRoute {
    MrowInt8,
    /// `untiled_int8_chunk`'s chunked int8 multi-row GEMV, past the bands.
    MrowInt8Chunked,
    MrowF32,
    Gemm(Option<NcGemm>),
}

fn prefill_route(
    t: NcTier<'_>,
    graph: &Graph,
    dt: DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> PrefillRoute {
    let mrow_tier = mrow_tier_of(t, graph, m);
    match mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        Some(MrowArm::Int8) => PrefillRoute::MrowInt8,
        Some(MrowArm::F32) => PrefillRoute::MrowF32,
        None if untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f).is_some() => {
            PrefillRoute::MrowInt8Chunked
        }
        None => PrefillRoute::Gemm(nc_gemm_choice(
            t,
            graph,
            dt,
            m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32),
            m,
            in_f,
            out_f,
            0,
        )),
    }
}

/// With `gemm.kq_fma` on, no Linear of a prefill the fp32 tile covers runs int8 at any row
/// count: the rows the int8 multi-row GEMV took (`m = 3..=16` on a weight past
/// `mmv_mrow.min_elems`) take the f32 dequant multi-row GEMV up to the 2..=8 band and the tile
/// above it — the 12-token prompt that ran `mmvr_streamed` and `native_gemm_mmq_*_streamed`.
/// With the parameter off every route is today's. Any Linear still int8 after the demotion
/// keeps the whole graph on today's routes: a Q5_0 weight (`in_f = 1152`, past the 8M floor)
/// the tile cannot cover does so from 9 rows up, where it has no f32 multi-row arm; up to 8
/// rows it loses its int8 multi-row arm too and the graph is f32.
#[test]
fn kq_fma_takes_every_row_count_of_a_covered_prefill_off_the_int8_arms() {
    use PrefillRoute::{Gemm, MrowF32, MrowInt8};
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    let kq_on = kq_tuning();
    let kq_off = crate::tuning::Tuning {
        gemm_kq_fma: false,
        ..kq_tuning()
    };
    // A Linear past the int8 kernel's 8M-element floor, and two below it.
    const SHAPES: [(usize, usize); 3] = [(2048, 8192), (2048, 2048), (2048, 512)];
    // The tile's plan depends on the shape; the route is judged by its arm.
    let arm = |r: PrefillRoute| match r {
        Gemm(Some(NcGemm::KqFma { .. })) => Gemm(Some(NcGemm::KqFma { bn: 0, splits: 0 })),
        other => other,
    };
    for m in [1usize, 2, 3, 8, 9, 12, 16, 17, 64] {
        let covered = prefill_graph(&SHAPES.map(|(i, o)| (DType::Q4K, m, i, o)));
        let with_q5 = prefill_graph(
            &[(DType::Q5_0, m, 1152, 8192)]
                .into_iter()
                .chain(SHAPES.map(|(i, o)| (DType::Q4K, m, i, o)))
                .collect::<Vec<_>>(),
        );
        for (i, &(in_f, out_f)) in SHAPES.iter().enumerate() {
            let what = format!("m={m} {in_f}x{out_f}");
            let big = i == 0;
            // Today's route for this Linear.
            let today = match m {
                1 => Gemm(None),
                2 => MrowF32,
                3..=16 if big => MrowInt8,
                3..=8 => MrowF32,
                _ => Gemm(Some(NcGemm::Mmq)),
            };
            let route = |t: &crate::tuning::Tuning, g: &Graph| {
                arm(prefill_route(
                    nc_tier(&caps, &vk, t),
                    g,
                    DType::Q4K,
                    m,
                    in_f,
                    out_f,
                ))
            };
            assert_eq!(route(&kq_off, &covered), today, "kq_fma off, {what}");
            // Every row count the tile covers leaves the int8 arms.
            let on = match m {
                1 => Gemm(None),
                2..=8 => MrowF32,
                _ => Gemm(Some(NcGemm::KqFma { bn: 0, splits: 0 })),
            };
            assert_eq!(route(&kq_on, &covered), on, "kq_fma on, {what}");
            // One Linear the tile cannot cover and that runs int8: from 9 rows up, past the f32
            // multi-row band, every Linear keeps today's routes. Up to 8 rows that Linear has
            // an f32 multi-row arm too, so the whole graph is f32 there.
            let mixed = if m <= 8 { &on } else { &today };
            assert_eq!(&route(&kq_on, &with_q5), mixed, "uncovered Linear, {what}");
        }
        // The Q5_0 Linear's own route: today's int8 arms, which under `gemm.kq_fma` it loses
        // up to 8 rows (no int8 multi-row arm in an f32 graph) and keeps beyond them.
        let q5 = |t: &crate::tuning::Tuning| {
            prefill_route(nc_tier(&caps, &vk, t), &with_q5, DType::Q5_0, m, 1152, 8192)
        };
        let q5_today = match m {
            1 => Gemm(None),
            2 => MrowF32,
            3..=16 => MrowInt8,
            _ => Gemm(Some(NcGemm::Mmq)),
        };
        let q5_on = match m {
            2..=8 => MrowF32,
            1 => Gemm(None),
            9..=16 => MrowInt8,
            _ => Gemm(Some(NcGemm::Mmq)),
        };
        assert_eq!(q5(&kq_off), q5_today, "Q5_0 kq_fma off, m={m}");
        assert_eq!(q5(&kq_on), q5_on, "Q5_0 kq_fma on, m={m}");
    }
}

/// An MTP verify graph is never demoted: its Q4_K int8 multi-row GEMV is the arm m = 1 decode
/// runs on the same weight (`mrow_int8_dtype_ok`, the decode set), so verify keeps today's
/// routes whole under `gemm.kq_fma` — the big Linear stays `Int8` and the small ones beside it
/// stay on `mmq`, with no f32 Linear in the phase.
#[test]
fn kq_fma_leaves_an_mtp_verify_graph_on_its_int8_routes() {
    let (caps, vk) = (nc_caps(true), infr_core::config::VulkanCfg::default());
    // Q4_K takes the decode int8 arm, which verify follows (`mmv_mw.decode_int8`).
    let tuning = crate::tuning::Tuning {
        mmv_mw_decode_int8: [true; crate::tuning::MMV_MW_DTYPES.len()],
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &tuning);
    let mut g = prefill_graph(&[(DType::Q4K, 4, 4096, 4096), (DType::Q4K, 12, 1024, 1024)]);
    g.mtp_verify = true;
    assert_eq!(
        mrow_arm(t, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert!(!kq_f32_prefill(t, &g));
    assert_eq!(
        mrow_arm(mrow_tier_of(t, &g, 4), &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        nc_gemm_choice(t, &g, DType::Q4K, true, 12, 1024, 1024, 0),
        Some(NcGemm::Mmq)
    );
    // The same graph outside verify is demoted.
    g.mtp_verify = false;
    assert!(kq_f32_prefill(t, &g));
}

/// A routed-expert prefill past `moe.small_m` can run its batched expert GEMMs on int8
/// activations, so it is not an f32-only prefill; at or below the threshold the small-batch
/// path's dequantising GEMVs are f32, and on a device without the packed int8 dot no expert
/// arm is int8. Decode rows (`rows == 1`) are not a prefill phase.
#[test]
fn a_routed_expert_prefill_past_the_small_batch_threshold_is_not_f32_only() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // The threshold itself and every row down to decode's one is the small-m path.
    assert!(!moe_prefill_runs_int8(t, 8));
    assert!(!moe_prefill_runs_int8(t, 1));
    assert!(moe_prefill_runs_int8(t, 9));
    assert!(moe_prefill_runs_int8(t, 512));
    let no_dot = nc_caps(false);
    let t = nc_tier(&no_dot, &vk, &tuning);
    assert!(!moe_prefill_runs_int8(t, 512));
    // `moe.int8_experts` off keeps the small-batch path past the threshold, so the phase is not
    // an int8 one and the fp32 tile may be chosen into it.
    let experts_off = crate::tuning::Tuning {
        moe_int8_experts: false,
        ..kq_tuning()
    };
    let t = nc_tier(&caps, &vk, &experts_off);
    assert!(!moe_prefill_runs_int8(t, 512));
    assert!(prefill_is_f32_only(t, &routed_prefill_graph(512, 1024)));
}

/// A prefill graph holding one `Op::MoeFfn` over `rows` tokens of width `ne`, with `x` the
/// seam's FLAT `[rows * ne]` activation (the shape production builds — a 2-D `[rows, ne]`
/// would make `shape.first()` look like the row count and hide the bug this guards).
fn routed_prefill_graph(rows: usize, ne: usize) -> Graph {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows * ne], DType::F32));
    let y = g.output(TensorDesc::new(vec![rows * ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router: x,
        gate_exps: x,
        up_exps: x,
        down_exps: x,
        down_scale: None,
        fused_gate_up: false,
        dst: y,
        ne: ne as u32,
        n_expert: 128,
        n_used: 8,
        n_ff_exp: 256,
        scale: 1.0,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    g
}

/// The routed prefill's row count is its token count, not its flat activation width: four
/// tokens over 128 experts is the small-batch (f32) path even though the flat width is 512,
/// and 512 tokens is not. Reading `shape.first()` would call every real routed prefill int8.
#[test]
fn a_routed_prefill_is_judged_by_its_token_rows_not_its_flat_width() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    assert!(prefill_is_f32_only(t, &routed_prefill_graph(4, 128)));
    assert!(!prefill_is_f32_only(t, &routed_prefill_graph(512, 128)));
}

/// A graph PART of a routed forward can hold the Linears and not the `MoeFfn` (a multi-GPU
/// segment, a layer span), while the model's experts still run the batched int8 GEMM beside
/// it: past `moe.small_m` such a part is not an f32-only prefill either.
#[test]
fn a_linear_part_of_a_routed_forward_is_judged_by_its_own_rows() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // A Q4_K `[1000, 1152]` at 512 rows is f32 by itself: its weight is under the int8
    // multi-row floor and `out_f` is not a 64-multiple, so neither the mrow int8 arm nor the
    // mmq tile takes it. Only the routed-forward rule can refuse it here.
    let plain = prefill_graph(&[(DType::Q4K, 512, 1152, 1000)]);
    assert!(prefill_is_f32_only(t, &plain));
    let mut part = prefill_graph(&[(DType::Q4K, 512, 1152, 1000)]);
    part.part_of_routed = true;
    assert!(!prefill_is_f32_only(t, &part));
    // At or below `moe.small_m` the same part is the small-batch (f32) path.
    let mut small = prefill_graph(&[(DType::Q4K, 4, 1152, 1000)]);
    small.part_of_routed = true;
    assert!(prefill_is_f32_only(t, &small));
}

/// A multi-row `Linear` the routing sends to the f32 dequant GEMV (a weight under the int8
/// floor, or one the K-quant tile cannot cover) does not refuse the tile: the phase is f32.
#[test]
fn an_f32_multi_row_gemv_does_not_refuse_the_tile() {
    let (caps, vk, tuning) = (
        nc_caps(true),
        infr_core::config::VulkanCfg::default(),
        kq_tuning(),
    );
    let t = nc_tier(&caps, &vk, &tuning);
    // gemma-3's shape: a Q5_0 `[1152, 1152]` at m = 4 — under the int8 floor and not a
    // 256-multiple, so both the mrow arm and the mmq tile decline it.
    let g = prefill_graph(&[(DType::Q5_0, 4, 1152, 1152)]);
    assert_eq!(
        mrow_arm(t, &g, DType::Q5_0, 4, 1152, 1152),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t, &g));
}

/// `prefill_is_f32_only` must return `false` whenever `q2_warp_choice` routes a `Q2_0`
/// `mtp_verify` Linear to int8 `native_mmv_q2_warp_mrow`, even when `mrow_arm` returns `F32`
/// (`m = 2 < mmv_mrow.min_m`) or `None` (`m = 9..=16` past `m16_wide_out_f_max`), and return
/// `true` on the same graphs when `mmv_mw.q2_warp = off`.
#[test]
fn q2_warp_verify_refuses_f32_only_prefill() {
    let caps = nc_caps(true);
    let vk = infr_core::config::VulkanCfg::default();
    let off =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "mmv_mrow.min_m=3")]);
    let nr2 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mw.q2_warp=nr2,mmv_mrow.min_m=3")],
    );

    // Case 1: `mrow_arm` returns `Some(MrowArm::F32)` (`m = 2 < min_m = 3`), while
    // `q2_warp_choice` fires on `mtp_verify = true` (`4M >= mmv_mw.min_elems = 0`).
    let mut g_m2 = prefill_graph(&[(DType::Q2_0, 2, 2048, 2048)]);
    g_m2.mtp_verify = true;
    let t_off = nc_tier(&caps, &vk, &off);
    let t_nr2 = nc_tier(&caps, &vk, &nr2);
    assert_eq!(
        mrow_arm(t_off, &g_m2, DType::Q2_0, 2, 2048, 2048),
        Some(MrowArm::F32)
    );
    assert!(prefill_is_f32_only(t_off, &g_m2));
    assert_eq!(
        mrow_arm(t_nr2, &g_m2, DType::Q2_0, 2, 2048, 2048),
        Some(MrowArm::F32)
    );
    assert!(!prefill_is_f32_only(t_nr2, &g_m2));
    // Ordinary prefill (`mtp_verify = false`) never takes `q2_warp`.
    g_m2.mtp_verify = false;
    assert!(prefill_is_f32_only(t_nr2, &g_m2));

    // Case 2: `mrow_arm` returns `None` (`m = 12`, `out_f = 12288 > m16_wide_out_f_max = 8192`),
    // with `mmq_fallback = false` so only `q2_warp_choice` distinguishes int8 vs f32.
    let off_cap = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.m16_wide_out_f_max=8192")],
    );
    let k16_cap = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mw.q2_warp=k16_nr1,mmv_mrow.m16_wide_out_f_max=8192",
        )],
    );
    let mut vk_no_mmq = vk.clone();
    vk_no_mmq.mmq_fallback = false;
    let mut g_m12 = prefill_graph(&[(DType::Q2_0, 12, 2048, 12288)]);
    g_m12.mtp_verify = true;
    let t_off_nommq = nc_tier(&caps, &vk_no_mmq, &off_cap);
    let t_k16_nommq = nc_tier(&caps, &vk_no_mmq, &k16_cap);
    assert_eq!(
        mrow_arm(t_off_nommq, &g_m12, DType::Q2_0, 12, 2048, 12288),
        None
    );
    assert!(prefill_is_f32_only(t_off_nommq, &g_m12));
    assert_eq!(
        mrow_arm(t_k16_nommq, &g_m12, DType::Q2_0, 12, 2048, 12288),
        None
    );
    assert!(!prefill_is_f32_only(t_k16_nommq, &g_m12));
}

/// `prefill_is_f32_only` must return `false` whenever `kq_warp_choice` routes a `Q4_K` or `Q6_K`
/// `mtp_verify` Linear to the int8 `exp_native_gemv_kq_warp_mrow_i8_*` twin
/// (`gemv.kq_warp_act = exp_int8`), even when `mrow_arm` returns `F32` (`m = 2 < mmv_mrow.min_m`)
/// or `None` (`m = 9..=16` past `m16_wide_out_f_max`), and return `true` on the same graphs with
/// `gemv.kq_warp_act = f32` and on ordinary prefill.
#[test]
fn exp_int8_kq_warp_verify_refuses_f32_only_prefill() {
    let caps = nc_caps(true);
    let vk = infr_core::config::VulkanCfg::default();
    let tune = |act: &str, extra: &str| {
        crate::tuning::tests::fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                &format!("gemv.kq_warp=true,gemv.kq_warp_act={act},{extra}"),
            )],
        )
    };
    for dt in [DType::Q4K, DType::Q6K] {
        // Case 1: `mrow_arm` returns `Some(MrowArm::F32)` (`m = 2 < min_m = 3`).
        let f32_m2 = tune("f32", "mmv_mrow.min_m=3");
        let int8_m2 = tune("exp_int8", "mmv_mrow.min_m=3");
        let mut g_m2 = prefill_graph(&[(dt, 2, 2048, 2048)]);
        g_m2.mtp_verify = true;
        let t_f32 = nc_tier(&caps, &vk, &f32_m2);
        let t_int8 = nc_tier(&caps, &vk, &int8_m2);
        assert_eq!(
            mrow_arm(t_int8, &g_m2, dt, 2, 2048, 2048),
            Some(MrowArm::F32),
            "{dt:?}"
        );
        assert!(prefill_is_f32_only(t_f32, &g_m2), "{dt:?} f32 m=2");
        assert!(!prefill_is_f32_only(t_int8, &g_m2), "{dt:?} exp_int8 m=2");
        // Ordinary prefill (`mtp_verify = false`) never takes the verify twin.
        g_m2.mtp_verify = false;
        assert!(prefill_is_f32_only(t_int8, &g_m2), "{dt:?} prefill m=2");

        // Case 2: `mrow_arm` returns `None` (`m = 12`, `out_f = 12288 > m16_wide_out_f_max`),
        // with `mmq_fallback = false` so only the `exp_int8` branch tells int8 from f32.
        let cap = "mmv_mrow.m16_wide_out_f_max=8192";
        let f32_m12 = tune("f32", cap);
        let int8_m12 = tune("exp_int8", cap);
        let mut vk_no_mmq = vk.clone();
        vk_no_mmq.mmq_fallback = false;
        let mut g_m12 = prefill_graph(&[(dt, 12, 2048, 12288)]);
        g_m12.mtp_verify = true;
        let t_f32 = nc_tier(&caps, &vk_no_mmq, &f32_m12);
        let t_int8 = nc_tier(&caps, &vk_no_mmq, &int8_m12);
        assert_eq!(
            mrow_arm(t_int8, &g_m12, dt, 12, 2048, 12288),
            None,
            "{dt:?}"
        );
        assert!(prefill_is_f32_only(t_f32, &g_m12), "{dt:?} f32 m=12");
        assert!(!prefill_is_f32_only(t_int8, &g_m12), "{dt:?} exp_int8 m=12");
        g_m12.mtp_verify = false;
        assert!(prefill_is_f32_only(t_int8, &g_m12), "{dt:?} prefill m=12");
    }
}

/// `mrow_arm` honors `mmv_mrow.min_elems`, `mmv_mrow.min_m`, `mmv_mrow.max_out_f`,
/// `mmv_mrow.wide_out_f_max`, and `mmv_mrow.m16_wide_out_f_max`: shipped defaults are
/// `0`, `2`, `65536`, `65536`, `65536`; overrides admit or narrow `m = 2`, small
/// weights, wide outputs, and 5..=8 / 9..=16 wide projections independently to
/// `MrowArm::Int8` only when `caps.i8_dot` is true, `MROW16_BAND` falls through to `None` when
/// `m < mmv_mrow.min_m` or `out_f >= max_out_f`, and `Graph::mtp_verify` keeps its
/// decode-dtype and MoE-float symmetry invariants.
#[test]
fn mrow_arm_follows_mmv_mrow_threshold_tuning_params() {
    let vk = infr_core::config::VulkanCfg::default();
    let dot = nc_caps(true);
    let no_dot = nc_caps(false);
    let g = Graph::new();

    // Shipped defaults.
    let def = crate::tuning::tests::fixture_tuning("unknown");
    assert_eq!(
        (
            def.mmv_mrow_min_elems,
            def.mmv_mrow_min_m,
            def.mmv_mrow_max_out_f,
            def.mmv_mrow_wide_out_f_max,
            def.mmv_mrow_m16_wide_out_f_max,
        ),
        (0, 2, 65536, 65536, 65536)
    );
    let t_def = nc_tier(&dot, &vk, &def);
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 2, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 3, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 1024, 1024),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 65536),
        Some(MrowArm::F32)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 65504),
        Some(MrowArm::Int8)
    );
    // Raising `min_elems` and `min_m` gates small weights and `m = 2` back to `F32`.
    let floored = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3")],
    );
    let t_floored = nc_tier(&dot, &vk, &floored);
    assert_eq!(
        mrow_arm(t_floored, &g, DType::Q4K, 2, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert_eq!(
        mrow_arm(t_floored, &g, DType::Q4K, 4, 1024, 1024),
        Some(MrowArm::F32)
    );
    // At defaults (`65536`, `65536`), m = 8 and m = 16 at out_f = 12288 take `MrowArm::Int8`,
    // while out_f = 65536 still obeys `mmv_mrow.max_out_f` (strict `< 65536`: `F32` at m = 8,
    // `None` at m = 16), and out_f = 65568 falls through to tiled GEMM (`None`) while m = 4
    // ignores the wide ceiling (`narrow_max_m = 4`) and falls back to `F32`.
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 8, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 16, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 8, 2048, 65536),
        Some(MrowArm::F32)
    );
    assert_eq!(mrow_arm(t_def, &g, DType::Q4K, 16, 2048, 65536), None);
    assert_eq!(mrow_arm(t_def, &g, DType::Q4K, 8, 2048, 65568), None);
    assert_eq!(mrow_arm(t_def, &g, DType::Q4K, 16, 2048, 65568), None);
    assert_eq!(
        mrow_arm(t_def, &g, DType::Q4K, 4, 2048, 65568),
        Some(MrowArm::F32)
    );

    // Narrowing ONLY `mmv_mrow.m16_wide_out_f_max` (MX550 opt-out) keeps m = 5..=8 at
    // `wide_out_f_max = 65536` (`Int8` at 12288) while sending m = 9..=16 at out_f = 12288
    // to tiled GEMM (`None`), with out_f = 8192 still included (`<=`).
    let narrow_m16 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.m16_wide_out_f_max=8192")],
    );
    let t_narrow_m16 = nc_tier(&dot, &vk, &narrow_m16);
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 8, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 16, 2048, 12288),
        None
    );
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 16, 2048, 8192),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_m16, &g, DType::Q4K, 8, 2048, 65536),
        Some(MrowArm::F32)
    );

    // Narrowing ONLY `mmv_mrow.wide_out_f_max` sends m = 5..=8 at out_f = 12288 to tiled GEMM
    // (`None`) while keeping m = 9..=16 at `m16_wide_out_f_max = 65536` (`Int8` at 12288),
    // with out_f = 8192 still included (`<=`).
    let narrow_m8 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.wide_out_f_max=8192")],
    );
    let t_narrow_m8 = nc_tier(&dot, &vk, &narrow_m8);
    assert_eq!(mrow_arm(t_narrow_m8, &g, DType::Q4K, 8, 2048, 12288), None);
    assert_eq!(
        mrow_arm(t_narrow_m8, &g, DType::Q4K, 8, 2048, 8192),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_m8, &g, DType::Q4K, 16, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_narrow_m8, &g, DType::Q4K, 16, 2048, 65536), None);

    // Narrowing both to `8192` sends both m = 8 and m = 16 at out_f = 12288 to tiled GEMM
    // (`None`) while keeping m = 4 (`narrow_max_m = 4`) and out_f = 8192 (`<=`) on Int8.
    let narrow_both = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.wide_out_f_max=8192,mmv_mrow.m16_wide_out_f_max=8192",
        )],
    );
    let t_narrow_both = nc_tier(&dot, &vk, &narrow_both);
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 8, 2048, 12288),
        None
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 16, 2048, 12288),
        None
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 4, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 8, 2048, 8192),
        Some(MrowArm::Int8)
    );
    assert_eq!(
        mrow_arm(t_narrow_both, &g, DType::Q4K, 16, 2048, 8192),
        Some(MrowArm::Int8)
    );

    // Zeroing each band ceiling independently: `wide_out_f_max = 0` sends m = 5..=8 to tiled
    // GEMM while keeping m = 2..=4 (`narrow_max_m = 4`) and m = 9..=16; `m16_wide_out_f_max =
    // 0` sends m = 9..=16 to tiled GEMM while keeping m = 5..=8.
    let wide_zero = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.wide_out_f_max=0")],
    );
    let t_wide_zero = nc_tier(&dot, &vk, &wide_zero);
    assert_eq!(
        mrow_arm(t_wide_zero, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );

    // `mmv_mrow.max_m` caps the admitted mrows (setting 8 disables the 9..=16 band cleanly).
    let cap8 =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "mmv_mrow.max_m=8")]);
    let t_cap8 = nc_tier(&dot, &vk, &cap8);
    assert_eq!(
        mrow_arm(t_cap8, &g, DType::Q4K, 8, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_cap8, &g, DType::Q4K, 9, 4096, 4096), None);
    let cap4 =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "mmv_mrow.max_m=4")]);
    let t_cap4 = nc_tier(&dot, &vk, &cap4);
    assert_eq!(
        mrow_arm(t_cap4, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_cap4, &g, DType::Q4K, 5, 4096, 4096), None);

    // `mmv_mrow.narrow_max_m` shifts where `wide_out_f_max` takes effect.
    let narrow2 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.narrow_max_m=2,mmv_mrow.wide_out_f_max=8192",
        )],
    );
    let t_narrow2 = nc_tier(&dot, &vk, &narrow2);
    assert_eq!(
        mrow_arm(t_narrow2, &g, DType::Q4K, 2, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_narrow2, &g, DType::Q4K, 3, 2048, 12288), None);
    let narrow6 = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.narrow_max_m=6,mmv_mrow.wide_out_f_max=8192",
        )],
    );
    let t_narrow6 = nc_tier(&dot, &vk, &narrow6);
    assert_eq!(
        mrow_arm(t_narrow6, &g, DType::Q4K, 6, 2048, 12288),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_narrow6, &g, DType::Q4K, 7, 2048, 12288), None);
    assert_eq!(mrow_arm(t_wide_zero, &g, DType::Q4K, 5, 4096, 4096), None);
    assert_eq!(
        mrow_arm(t_wide_zero, &g, DType::Q4K, 12, 4096, 4096),
        Some(MrowArm::Int8)
    );
    let m16_zero = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.m16_wide_out_f_max=0")],
    );
    let t_m16_zero = nc_tier(&dot, &vk, &m16_zero);
    assert_eq!(
        mrow_arm(t_m16_zero, &g, DType::Q4K, 8, 4096, 4096),
        Some(MrowArm::Int8)
    );
    assert_eq!(mrow_arm(t_m16_zero, &g, DType::Q4K, 12, 4096, 4096), None);

    // Overriding all three routes m = 2, 1024x1024, and out_f = 151936 to Int8 when
    // `caps.i8_dot` is true, and keeps F32 when `caps.i8_dot` is false.
    let open = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.min_elems=0,mmv_mrow.min_m=2,mmv_mrow.max_out_f=max",
        )],
    );
    let t_open = nc_tier(&dot, &vk, &open);
    let t_open_nodot = nc_tier(&no_dot, &vk, &open);
    for (m, in_f, out_f) in [(2, 4096, 4096), (4, 1024, 1024), (4, 1024, 151936)] {
        assert_eq!(
            mrow_arm(t_open, &g, DType::Q4K, m, in_f, out_f),
            Some(MrowArm::Int8),
            "i8_dot=true shape=({m},{in_f},{out_f})"
        );
        assert_eq!(
            mrow_arm(t_open_nodot, &g, DType::Q4K, m, in_f, out_f),
            Some(MrowArm::F32),
            "i8_dot=false shape=({m},{in_f},{out_f})"
        );
    }
    // `prefill_is_f32_only` shares `mrow_arm`, so raising `min_m` to 3 flips m=2 prefill back.
    let m2_graph = prefill_graph(&[(DType::Q4K, 2, 4096, 4096)]);
    assert!(prefill_is_f32_only(t_floored, &m2_graph));
    assert!(!prefill_is_f32_only(t_def, &m2_graph));
    assert!(!prefill_is_f32_only(t_open, &m2_graph));

    // Explicit numeric `max_out_f` enforces strict `<`.
    let cap_exact = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.min_elems=0,mmv_mrow.max_out_f=151936",
        )],
    );
    let cap_above = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.min_elems=0,mmv_mrow.max_out_f=151937",
        )],
    );
    assert_eq!(
        mrow_arm(
            nc_tier(&dot, &vk, &cap_exact),
            &g,
            DType::Q4K,
            4,
            1024,
            151936
        ),
        Some(MrowArm::F32)
    );
    assert_eq!(
        mrow_arm(
            nc_tier(&dot, &vk, &cap_above),
            &g,
            DType::Q4K,
            4,
            1024,
            151936
        ),
        Some(MrowArm::Int8)
    );

    // `max_out_f = 0` disables `MrowArm::Int8`: `MROW_BAND` keeps `MrowArm::F32` and
    // `MROW16_BAND` falls through to `None` (tiled GEMM).
    let cap_zero = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mrow.min_elems=0,mmv_mrow.max_out_f=0")],
    );
    let t_zero = nc_tier(&dot, &vk, &cap_zero);
    assert_eq!(
        mrow_arm(t_zero, &g, DType::Q4K, 4, 4096, 4096),
        Some(MrowArm::F32)
    );
    assert_eq!(mrow_arm(t_zero, &g, DType::Q4K, 12, 4096, 4096), None);

    // `MROW16_BAND` (m = 9..=16) has no f32 fallback: raising `min_m` past `m` must fall
    // through to `None` (tiled GEMM), never `Some(MrowArm::F32)`.
    let high_min_m =
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", "mmv_mrow.min_m=12")]);
    let t_high = nc_tier(&dot, &vk, &high_min_m);
    assert_eq!(mrow_arm(t_high, &g, DType::Q4K, 10, 4096, 4096), None);
    assert_eq!(
        mrow_arm(t_high, &g, DType::Q4K, 12, 4096, 4096),
        Some(MrowArm::Int8)
    );

    // `Graph::mtp_verify` still obeys `mmv_mw.decode_int8` and `mmv_mw.moe_float` at m = 2.
    let mut verify = Graph::new();
    verify.mtp_verify = true;
    assert_eq!(
        mrow_arm(t_open, &verify, DType::Q4K, 2, 1024, 1024),
        Some(MrowArm::Int8)
    );
    let open_q5k_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "mmv_mrow.min_elems=0,mmv_mrow.min_m=2,mmv_mw.decode_int8@q5_k=false",
        )],
    );
    let t_open_q5k_off = nc_tier(&dot, &vk, &open_q5k_off);
    assert_eq!(
        mrow_arm(t_open_q5k_off, &verify, DType::Q5K, 2, 1024, 1024),
        Some(MrowArm::F32)
    );
    verify.part_of_routed = true;
    assert_eq!(
        mrow_arm(t_open, &verify, DType::Q4K, 2, 1024, 1024),
        Some(MrowArm::F32)
    );
}

/// A backend on the `INFR_DEV` device without its coopmat tier and with the tuning parameter
/// `gemm.kq_fma` on, after `f` edits the rest of its Vulkan config; `None` without a GPU.
fn kq_fma_backend(f: impl FnOnce(&mut infr_core::config::VulkanCfg)) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.coopmat = false;
    cfg.kernels
        .vulkan
        .tune
        .entries
        .push(infr_core::config::TuneEntry {
            key: "gemm.kq_fma".into(),
            value: "true".into(),
            level: infr_core::config::TuneLevel::Cli,
        });
    f(&mut cfg.kernels.vulkan);
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
}

/// One `[m, in_f] x [out_f, in_f]ᵀ` Q4_K `Op::Linear` graph: its input, weight and output ids.
fn q4k_linear_graph(m: usize, in_f: usize, out_f: usize) -> (Graph, TensorId, TensorId, TensorId) {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q4K));
    let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    (g, xi, wi, yi)
}

/// The input, the Q4_K weight bytes and the host reference of a `q4k_linear_graph` shape.
fn q4k_linear_case(m: usize, in_f: usize, out_f: usize) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let x: Vec<f32> = (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let w: Vec<f32> = (0..out_f * in_f)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    let wq = q4k(&w);
    let want = infr_testkit::ref_linear(&x, &deq_q4k(&wq), m, in_f, out_f);
    (x, wq, want)
}

/// The largest absolute difference of `got` from `want`, as a fraction of `want`'s RMS.
fn worst_of_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    let worst = got.iter().zip(want).fold(0f64, |a, (g, w)| {
        infr_testkit::nan_max64(a, (*g as f64 - *w as f64).abs())
    });
    worst / rms
}

/// End to end on a device without coopmat, with `gemm.kq_fma` on: a prefill `Linear` whose
/// fp32 K-quant grid is wider than the device's `maxComputeWorkGroupCount[0]` (played smaller
/// through `TEST_KERNEL_LIMITS`) still runs and matches the host, on the kernels the tier
/// chose before that GEMM existed; at the grid's own width it takes the fp32 K-quant GEMM.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_grid_past_the_limit_takes_the_other_arms() {
    let (m, in_f, out_f) = (130usize, 256usize, 512usize);
    let backend = || kq_fma_backend(|_| {});
    let Some(probe) = backend() else {
        return; // no GPU — self-skip
    };
    let cu = probe.caps().compute_units.max(1) as usize;
    let shared = probe.caps().max_shared_memory_bytes;
    let real_x = probe.kernel_limits().workgroup_count_x;
    let fill = KqFmaFill::of(probe.tuning());
    drop(probe);
    let Some((bn, splits)) = kq_fma_plan(m, in_f, out_f, cu, shared, real_x, fill) else {
        eprintln!("skip: this device cannot take the fp32 K-quant GEMM at all");
        return;
    };
    let gx = crate::recorder::kq_fma_grid_x(m, out_f, bn, splits, u32::MAX).unwrap();
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    for (limit, kq) in [(gx, true), (gx - 1, false)] {
        let Some(be_) = backend() else { return };
        crate::TEST_KERNEL_LIMITS.with(|l| {
            l.set(Some(crate::caps::KernelLimits {
                workgroup_count_x: limit,
                ..be_.shared.kernel_limits
            }))
        });
        let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
        let got = infr_testkit::run_graph(
            &be_,
            &g,
            &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq.clone())],
            yi,
            m * out_f,
        );
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        let built = be_.built_kernel_names();
        assert_eq!(
            built.iter().any(|k| k.starts_with("native_gemm_kq_fma")),
            kq,
            "limit {limit} against a grid of {gx}: built {built:?}"
        );
        // The f32 tile is held tighter than the int8 arm it replaces.
        let bound = if kq { KQ_FMA_BOUND } else { 2e-2 };
        let off = worst_of_rms(&got, &want);
        assert!(
            off < bound,
            "limit {limit}: {off:.2e} of the output RMS off the host"
        );
    }
}

/// A backend on the `INFR_DEV` device with `gemm.float_coopmat`, `gemm.quant_coopmat` and
/// `gemm.coopmat_fresh_acc` set as given; `None` without a GPU, or on a device without f16
/// coopmat (where the switches have nothing to turn off).
fn coopmat_switch_backend(
    float_on: bool,
    quant_on: bool,
    fresh_acc: bool,
) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin(
        "gemm.float_coopmat",
        if float_on { "true" } else { "false" },
    );
    tune.pin(
        "gemm.quant_coopmat",
        if quant_on { "true" } else { "false" },
    );
    tune.pin(
        "gemm.coopmat_fresh_acc",
        if fresh_acc { "true" } else { "false" },
    );
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.caps().f16_coopmat() {
        eprintln!("skip: this device has no f16 cooperative matrix");
        return None;
    }
    Some(be_)
}

/// `n` elements of Q6_K blocks with arbitrary but finite contents (small scales, a small
/// `d`): enough for a test that reads which kernels a Linear builds, not what it computes.
fn synthetic_q6k(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n / 256 * 210);
    for blk in 0..n / 256 {
        out.extend((0..192).map(|i| ((i * 37 + blk * 11) % 256) as u8));
        out.extend((0..16).map(|i| (i % 5) as u8 + 1));
        out.extend_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
    }
    out
}

/// The kernels a fresh backend with the switches set as given builds for one prefill
/// `Op::Linear` of `dt` weights; `None` where no coopmat device is available.
fn coopmat_switch_kernels(
    float_on: bool,
    quant_on: bool,
    fresh_acc: bool,
    dt: DType,
) -> Option<Vec<&'static str>> {
    let (m, in_f, out_f) = (64usize, 256usize, 256usize);
    let be_ = coopmat_switch_backend(float_on, quant_on, fresh_acc)?;
    let x: Vec<f32> = (0..m * in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.013)
        .collect();
    let w: Vec<f32> = (0..out_f * in_f)
        .map(|i| (i as f32 * 0.031).sin() * 0.4)
        .collect();
    let wb: Vec<u8> = match dt {
        DType::F16 => w
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        DType::Bf16 => w
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect(),
        DType::Q6K => synthetic_q6k(out_f * in_f),
        _ => q4k(&w),
    };
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wb)],
        yi,
        m * out_f,
    );
    Some(be_.built_kernel_names())
}

/// The coopmat prefill GEMM kernels a dense Linear can build.
fn is_coopmat_gemm(k: &&str) -> bool {
    k.starts_with("gemm_proj") || k.starts_with("native_gemm_warp")
}

/// The dp4a int8 prefill GEMM kernels of the non-coopmat tier (the mmq family and the
/// `gemm.dp4a_kq` tile).
fn is_dp4a_gemm(k: &&str) -> bool {
    k.starts_with("native_gemm_mmq") || k.starts_with("native_gemm_dp4a_kq")
}

/// `gemm.float_coopmat` reaches the dispatch: by default an F16 and a BF16 prefill Linear
/// build a cooperative-matrix GEMM (`gemm_proj*`, `native_gemm_warp_*`); with it off they build
/// the non-coopmat fma GEMM (`native_gemm_fma_f16` / `native_gemm_fma_bf16`) and no coopmat
/// one; a Q4_K Linear builds the same kernels either way. Reads which kernels were built,
/// not the output values.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn float_coopmat_switch_flips_the_float_gemm() {
    for (dt, fma) in [
        (DType::F16, "native_gemm_fma_f16"),
        (DType::Bf16, "native_gemm_fma_bf16"),
    ] {
        let Some(on) = coopmat_switch_kernels(true, true, false, dt) else {
            return;
        };
        let off = coopmat_switch_kernels(false, true, false, dt).expect("same device");
        assert!(
            on.iter().any(is_coopmat_gemm),
            "{dt:?} default built {on:?}"
        );
        assert!(!on.contains(&fma), "{dt:?} default built {on:?}");
        assert!(off.contains(&fma), "{dt:?} switch off built {off:?}");
        assert!(
            !off.iter().any(is_coopmat_gemm),
            "{dt:?} switch off built {off:?}"
        );
    }
    // Which Q4_K kernel this shape takes depends on the device, so only that the switch moves
    // none of them is asserted.
    let q_on = coopmat_switch_kernels(true, true, false, DType::Q4K).expect("same device");
    let q_off = coopmat_switch_kernels(false, true, false, DType::Q4K).expect("same device");
    assert_eq!(q_on, q_off, "a K-quant Linear must not follow the switch");
}

/// `gemm.quant_coopmat` reaches the dispatch: by default a Q4_K and a Q6_K prefill Linear build
/// a cooperative-matrix GEMM (`native_gemm_warp_*`); with it off they build a dp4a int8 GEMM
/// (`native_gemm_mmq*` / `native_gemm_dp4a_kq*`) and no coopmat one, and an F16 Linear builds
/// the same kernels either way. Reads which kernels were built, not the output values.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn quant_coopmat_switch_flips_the_quant_gemm() {
    for dt in [DType::Q4K, DType::Q6K] {
        let Some(on) = coopmat_switch_kernels(true, true, false, dt) else {
            return;
        };
        let off = coopmat_switch_kernels(true, false, false, dt).expect("same device");
        assert!(
            on.iter().any(is_coopmat_gemm),
            "{dt:?} default built {on:?}"
        );
        assert!(!on.iter().any(is_dp4a_gemm), "{dt:?} default built {on:?}");
        assert!(
            off.iter().any(is_dp4a_gemm),
            "{dt:?} switch off built {off:?}"
        );
        assert!(
            !off.iter().any(is_coopmat_gemm),
            "{dt:?} switch off built {off:?}"
        );
    }
    let f_on = coopmat_switch_kernels(true, true, false, DType::F16).expect("same device");
    let f_off = coopmat_switch_kernels(true, false, false, DType::F16).expect("same device");
    assert_eq!(f_on, f_off, "a float Linear must not follow the switch");
}

/// `gemm.coopmat_fresh_acc` reaches the dispatch: by default F16, BF16, Q4_K and Q6_K prefill
/// Linears build a cooperative-matrix GEMM with no `_fa` twin among them; with it on they build
/// coopmat GEMMs that are all `_fa` twins of those, and every other kernel they build is the
/// same. Reads which kernels were built, not the output values
/// (`float_gemm_coopmat_matches_its_emulation` and `measure_reduction_orders` read those, with
/// the parameter pinned).
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn coopmat_fresh_acc_switch_flips_the_coopmat_gemm_to_its_twin() {
    for dt in [DType::F16, DType::Bf16, DType::Q4K, DType::Q6K] {
        let Some(plain) = coopmat_switch_kernels(true, true, false, dt) else {
            return;
        };
        let fresh = coopmat_switch_kernels(true, true, true, dt).expect("same device");
        let split = |built: &[&'static str]| -> (Vec<&'static str>, Vec<&'static str>) {
            let (mut gemms, mut rest): (Vec<_>, Vec<_>) =
                built.iter().copied().partition(is_coopmat_gemm);
            gemms.sort_unstable();
            rest.sort_unstable();
            (gemms, rest)
        };
        let ((plain_gemms, plain_rest), (fresh_gemms, fresh_rest)) = (split(&plain), split(&fresh));
        assert!(!plain_gemms.is_empty(), "{dt:?} default built {plain:?}");
        assert!(
            plain_gemms.iter().all(|k| !k.ends_with("_fa")),
            "{dt:?} default built {plain:?}"
        );
        let mut twins: Vec<String> = plain_gemms.iter().map(|k| format!("{k}_fa")).collect();
        twins.sort_unstable();
        assert_eq!(fresh_gemms, twins, "{dt:?} switch on built {fresh:?}");
        assert_eq!(
            fresh_rest, plain_rest,
            "{dt:?}: the switch moved a kernel that is not a coopmat GEMM"
        );
    }
}

/// Every fresh-accumulator build the crate emits creates its compute pipeline, through the
/// path the recorder dispatches by (`VulkanBackend::kernel_sg`, three buffers for a GEMM and
/// six for a flash partial, the push block of its family, subgroup size 32): a driver that
/// refuses a twin, or runs out of registers building it, fails here (`kernel_sg` panics on a
/// failed build, and each name must then be in the backend's built set). The names come from
/// the generated `FRESH_ACC_STEMS`, held equal to the `_fa` stems of `BUILT_STEMS` and
/// non-empty, so a skipped or missing twin cannot pass. Run it under `RADV_DEBUG=shaderstats`
/// with `INFR_NO_PIPELINE_CACHE=1 MESA_SHADER_CACHE_DISABLE=true` to read each shader's
/// VGPRs, spills and scratch.
#[test]
#[ignore = "requires a Vulkan-capable GPU with f16 cooperative matrix"]
fn every_fresh_acc_twin_builds() {
    let Some(be_) = coopmat_switch_backend(true, true, true) else {
        return;
    };
    let built: Vec<&str> = crate::precision_table::BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| s.ends_with("_fa"))
        .collect();
    assert!(!built.is_empty(), "no `_fa` stem is built");
    assert_eq!(crate::gemm::FRESH_ACC_STEMS, built.as_slice());
    for &stem in crate::gemm::FRESH_ACC_STEMS {
        // The flash twins (`attn_flash.fresh_acc`) are split-K partials: six buffers, and the
        // push block of the bound build, or of the BDA one with the cache addresses.
        if let Some(plain) = stem
            .strip_suffix("_fa")
            .filter(|p| p.starts_with("attn_flash"))
        {
            let (name, spv) = crate::gemm::attn_flash_fresh_acc_spv(plain)
                .unwrap_or_else(|| panic!("`{stem}` has no flash getter"));
            assert_eq!(name, stem);
            be_.kernel_sg(
                stem,
                spv,
                6,
                if plain.contains("_bda") { 52 } else { 36 },
                32,
            );
            continue;
        }
        let (spv, push): (&[u32], u32) = match stem {
            "gemm_proj_fa" => (crate::gemm::gemm_proj_fa_spv(), 20),
            "gemm_proj_warp_fa" => (crate::gemm::gemm_proj_warp_fa_spv(), 20),
            // The split-K tiles carry the splits and mpad fields in their push block.
            _ if stem.contains("_sk") => (crate::gemm::native_gemm_spv(stem).1, 32),
            _ => (crate::gemm::native_gemm_spv(stem).1, 24),
        };
        be_.kernel_sg(stem, spv, 3, push, 32);
    }
    let names = be_.built_kernel_names();
    for stem in crate::gemm::FRESH_ACC_STEMS {
        assert!(names.contains(stem), "`{stem}` has no built pipeline");
    }
    eprintln!(
        "every_fresh_acc_twin_builds: {} pipelines created",
        crate::gemm::FRESH_ACC_STEMS.len()
    );
}

/// The fp32 K-quant tile's bound against the host, as a fraction of the output RMS.
const KQ_FMA_BOUND: f64 = 1e-4;

/// The adapter's split-K route for the fp32 K-quant GEMM: `in_f` deep enough and the grid small
/// enough that `kq_fma_plan` takes k slices, so the Linear builds the GEMM and its
/// `splitk_reduce` pass, sums through the pooled partials buffer, and writes its `m` rows
/// (not a multiple of 64) through the padded destination. It must match the host at the f32
/// tile's bound.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_split_k_linear_matches_host() {
    let (m, in_f, out_f) = (130usize, 1024usize, 256usize);
    let Some(be_) = kq_fma_backend(|_| {}) else {
        return; // no GPU — self-skip
    };
    let plan = kq_fma_plan(
        m,
        in_f,
        out_f,
        be_.caps().compute_units.max(1) as usize,
        be_.caps().max_shared_memory_bytes,
        be_.kernel_limits().workgroup_count_x,
        KqFmaFill::of(be_.tuning()),
    );
    let Some((_, splits)) = plan else {
        eprintln!("skip: this device cannot take the fp32 K-quant GEMM at all");
        return;
    };
    if splits == 1 {
        eprintln!("skip: this device fills at one k slice, so the split-K route is not taken");
        return;
    }
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq)],
        yi,
        m * out_f,
    );
    let built = be_.built_kernel_names();
    assert!(
        built.iter().any(|k| k.starts_with("native_gemm_kq_fma"))
            && built.contains(&"splitk_reduce"),
        "{splits} k slices planned, built {built:?}"
    );
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
}

/// `gemm.kq_fma_split_k = false` reaches the Linear's kernel choice: on the shape of
/// [`kq_fma_split_k_linear_matches_host`], which this device splits, the Linear builds the
/// fp32 K-quant GEMM and no `splitk_reduce` pass, and still matches the host at the
/// tile's bound.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_split_k_off_runs_one_slice() {
    let (m, in_f, out_f) = (130usize, 1024usize, 256usize);
    let Some(be_) = kq_fma_backend(|v| {
        v.tune.entries.push(infr_core::config::TuneEntry {
            key: "gemm.kq_fma_split_k".into(),
            value: "false".into(),
            level: infr_core::config::TuneLevel::Cli,
        });
    }) else {
        return; // no GPU — self-skip
    };
    let plan = kq_fma_plan(
        m,
        in_f,
        out_f,
        be_.caps().compute_units.max(1) as usize,
        be_.caps().max_shared_memory_bytes,
        be_.kernel_limits().workgroup_count_x,
        KqFmaFill::of(be_.tuning()),
    );
    let Some((_, splits)) = plan else {
        eprintln!("skip: this device cannot take the fp32 K-quant GEMM at all");
        return;
    };
    if splits == 1 {
        eprintln!("skip: this device fills at one k slice, so there is no split to turn off");
        return;
    }
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq)],
        yi,
        m * out_f,
    );
    let built = be_.built_kernel_names();
    assert!(
        built.iter().any(|k| k.starts_with("native_gemm_kq_fma"))
            && !built.contains(&"splitk_reduce"),
        "split-K off, yet {splits} k slices were planned and built {built:?}"
    );
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
}

/// `matmul_kq_fma_splitk_at`'s sum pass is one thread per output element, so a short chunk of
/// a wide output passes the guaranteed `maxComputeWorkGroupCount[0]` where the GEMM's own tile
/// grid stays far inside it (here 2050 tiles against a 65,600-workgroup sum). It must record
/// through `dispatch_wide`'s 2-D split, which this checks by the grid it recorded, and still
/// match the host. The recording devices here report a far larger x limit, so the unsplit grid
/// would run here too; the grid is what shows the split.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_split_k_sum_past_the_limit_splits() {
    let (m, k, n, bn, splits) = (2usize, 512usize, 65_600usize, 64usize, 2usize);
    let max_x = Recorder::MAX_GROUP_COUNT_X;
    let Some(be_) = kq_fma_backend(|_| {}) else {
        return; // no GPU — self-skip
    };
    if crate::gemm::native_gemm_kq_fma_shared_bytes(bn) > be_.caps().max_shared_memory_bytes {
        eprintln!("skip: this device's shared memory cannot hold the t{bn} fp32 K-quant tile");
        return;
    }
    let mpad = m.div_ceil(64) * 64;
    let groups = (mpad * n).div_ceil(crate::recorder::SPLITK_REDUCE_WG) as u32;
    assert!(groups > max_x);
    let (x, wq, want) = q4k_linear_case(m, k, n);
    let w = be_.alloc(wq.len(), BufferUsage::Weights).unwrap();
    be_.upload(w.as_ref(), &wq).unwrap();
    let xb = be_.alloc(m * k * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let parts = be_
        .alloc(splits * mpad * n * 4, BufferUsage::Activations)
        .unwrap();
    let c = be_.alloc(mpad * n * 4, BufferUsage::Activations).unwrap();
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        let rec = be_.recorder().unwrap();
        rec.matmul_kq_fma_splitk(
            DType::Q4K,
            bn,
            xb.as_ref(),
            w.as_ref(),
            0,
            parts.as_ref(),
            c.as_ref(),
            m,
            k,
            n,
            splits,
        );
        rec.finish().unwrap();
    });
    let mut got = vec![0u8; m * n * 4];
    be_.download(c.as_ref(), &mut got).unwrap();
    let got: Vec<f32> = got
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
    let reduce: Vec<_> = grids
        .iter()
        .filter(|(k, _)| *k == "splitk_reduce")
        .collect();
    assert_eq!(
        reduce,
        [&("splitk_reduce", [max_x, groups.div_ceil(max_x), 1])]
    );
}

/// With `gemm.kq_fma` on, a weight past the BDA addressing cap (lowered here to this weight's
/// size) keeps the kernels it gets with the parameter off: on a device with neither coopmat
/// nor int8 dot that is the GEMV, which chunks the weight. A row count past the multi-row
/// band keeps the Linear off the band's own fallback, so a tiled-GEMM choice is refused.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_declines_a_breaching_weight() {
    let (m, in_f, out_f) = (130usize, 512usize, 256usize);
    let Some(be_) = kq_fma_backend(|vk| {
        vk.i8_dot = false;
        vk.bda_chunk_elems = Some((in_f * out_f) as u64);
    }) else {
        return; // no GPU — self-skip
    };
    assert!(crate::recorder::bda_weight_breaches(
        DType::Q4K,
        in_f,
        out_f,
        &be_.cfg().kernels.vulkan
    ));
    assert!(!be_.caps().i8_dot && !be_.caps().f16_coopmat());
    let (x, wq, want) = q4k_linear_case(m, in_f, out_f);
    let (g, xi, wi, yi) = q4k_linear_graph(m, in_f, out_f);
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wq)],
        yi,
        m * out_f,
    );
    let built = be_.built_kernel_names();
    assert!(
        !built.iter().any(|k| k.starts_with("native_gemm_kq_fma")),
        "built {built:?}"
    );
    let off = worst_of_rms(&got, &want);
    assert!(
        off < KQ_FMA_BOUND,
        "{off:.2e} of the output RMS off the host"
    );
}

/// The mrow m-ladder moved to the shared `infr_core::tier` policy (candidate F): the two
/// configured bands must reproduce the OLD inline row/width expressions exactly, for every
/// (m, out_f) either could see. A band edit that changes a routing decision fails here.
#[test]
fn mrow_bands_match_inline_formula() {
    use infr_core::tier::{linear_tier, LinearTier};
    // The pre-extraction expressions, verbatim.
    let old_mrow =
        |m: usize, out_f: usize| (2..=4).contains(&m) || ((5..=8).contains(&m) && out_f <= 65536);
    let old_mrow16 = |m: usize, out_f: usize| (9..=16).contains(&m) && out_f <= 65536;
    for m in 0usize..=24 {
        for &out_f in &[
            1usize, 64, 4096, 8191, 8192, 8193, 9216, 24576, 65536, 151_936,
        ] {
            let tier = linear_tier(m, out_f, &MROW_BANDS);
            assert_eq!(
                tier == LinearTier::MultiRow { band: MROW_BAND },
                old_mrow(m, out_f),
                "mrow band m={m} out_f={out_f}"
            );
            assert_eq!(
                tier == LinearTier::MultiRow { band: MROW16_BAND },
                old_mrow16(m, out_f),
                "mrow16 band m={m} out_f={out_f}"
            );
            // m == 1 is the decode GEMV on every width — never a band.
            assert_eq!(m == 1, tier == LinearTier::Decode, "decode m={m}");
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
    // The fusion hatch is a POSITIVE field: fused by default, `INFR_NO_FUSE_ADD` clears it.
    assert!(d.kernels.vulkan.fuse_add);
    // The split-K policy the attention lowering is configured with.
    assert_eq!(ATTN_SPLIT.target_chunks, 32);
    // The chunk ceiling is the partial kernel's stage bound, not a smaller policy cap: past a
    // 16k span a 512 ceiling saturated and doubled the partial count
    // (B-SHORT-TURN-DEPTH).
    assert_eq!(
        (ATTN_SPLIT.min_chunk, ATTN_SPLIT.max_chunk),
        (64, ATTN_PARTIAL_MAX_CHUNK)
    );
    assert_eq!(ATTN_SPLIT.rounding, infr_core::tier::ChunkRounding::Down);
    assert_eq!(ATTN_MAX_CHUNKS, 1024); // attn_combine.comp's shared wexp[1024]
}

/// #3: a strided-gate `Silu` (`gate_stride != 0`) is shape-legal but `silu_mul` reads the gate
/// contiguously — it must ERROR (recoverable), not silently compute the wrong thing. Executing
/// the graph must return `Err`, never succeed. (GPU-gated: reaches the guard via `lower_op`.)
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_act_silu_strided_gate_errors() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, nff) = (1usize, 4usize);
    let mut g = Graph::new();
    let gate = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let up = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: (2 * nff) as u32, // strided gate — unsupported by silu_mul
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let gb = be_.alloc(rows * nff * 4, BufferUsage::Activations).unwrap();
    let ub = be_.alloc(rows * nff * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(rows * nff * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(gate, gb.as_ref());
    bind.bind(up, ub.as_ref());
    bind.bind(dst, yb.as_ref());
    let res = be_
        .compile(&g)
        .and_then(|plan| be_.execute(plan.as_ref(), &bind));
    assert!(
        res.is_err(),
        "strided-gate Silu must return Err (not compute silently-wrong / panic)"
    );
}

/// #4: a cross-dtype (F32→F16) `Op::Copy` with `src_off != 0` is structurally valid but
/// unsupported (`store_f16` has no source offset). It must return a recoverable `Err` — the old
/// `assert_eq!` aborted the whole process. (GPU-gated: reaches the guard via `lower_op`.)
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn cross_dtype_copy_src_off_errors() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let mut g = Graph::new();
    let src = g.input(TensorDesc::new(vec![4usize], DType::F32));
    let dst = g.output(TensorDesc::new(vec![2usize], DType::F16));
    g.push(Op::Copy {
        src,
        src_off: 1, // nonzero source offset — unsupported for the cast-copy
        dst,
        dst_off: 0,
        n: 2,
    });
    let sb = be_.alloc(4 * 4, BufferUsage::Activations).unwrap();
    let db = be_.alloc(2 * 2, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(src, sb.as_ref());
    bind.bind(dst, db.as_ref());
    let res = be_
        .compile(&g)
        .and_then(|plan| be_.execute(plan.as_ref(), &bind));
    assert!(
        res.is_err(),
        "cross-dtype Copy with src_off!=0 must return Err (not panic the process)"
    );
}

/// THE symmetry invariant (the Q5_K token-divergence bug class, guarded at the policy level):
/// for EVERY dtype, the m=1 DECODE tier (`mmv_mw.decode_int8`) and the m>=3 MTP-VERIFY
/// tier (`mrow_int8_dtype_ok(.., verify: true)`) must agree on EVERY (vendor × setting)
/// combination — int8 in both streams or in neither. A dtype that is int8 in one stream and
/// f32-exact in the other flips the occasional greedy argmax between the spec and non-spec
/// streams (this is precisely how the Q5_K attempt broke `mtp_spec_matches_target_only_greedy`,
/// and how the pre-split code's unconditional Q4_K/Q6_K/IQ4_XS mrow tier could have too — see
/// `mrow_int8_dtype_ok`'s doc).
///
/// This is the NEW, stronger invariant post-split: unlike the old test, NO dtype is exempt —
/// `verify` no longer has an unconditional arm for Q4_K/Q6_K/IQ4_XS. ORDINARY prefill (verify:
/// false) is intentionally NOT covered by this loop: it has no bit-identity partner, so it is
/// checked separately below against `mmv_mrow.prefill_int8`'s default instead.
///
/// EVERY dtype with an int8 mrow build must be listed in `POLICY_DTYPES` — the k-quants, IQ4_XS,
/// and the legacy 32-block family.
const POLICY_DTYPES: [DType; 14] = [
    DType::Q2K,
    DType::Q3K,
    DType::Q4K,
    DType::Q5K,
    DType::Q6K,
    DType::Iq4Xs,
    DType::Q8_0,
    DType::Q4_0,
    DType::Q5_0,
    DType::Q4_1,
    DType::Q5_1,
    DType::Iq4Nl,
    DType::Q2_0,
    DType::Pq2_0,
];

#[test]
fn int8_decode_and_mrow_tiers_agree_on_policy_dtypes() {
    // The two vendors differ where the hardware does: wave64 RDNA3 against SIMD8/16 Arc, whose
    // preferred decode subgroup is 16. Identical literals would make every "intel" assertion
    // below a repeat of the "amd" one; distinct ones are what show the policy really is
    // unified rather than keyed, somewhere, off the subgroup.
    let amd = infr_core::backend::Capabilities {
        i8_dot: true,
        subgroup_min: 32,
        subgroup_max: 64,
        sg_pref: 64,
        ..Default::default()
    };
    let intel = infr_core::backend::Capabilities {
        i8_dot: true,
        subgroup_min: 8,
        subgroup_max: 32,
        sg_pref: 16,
        integrated: true,
        ..Default::default()
    };
    // A device without packed int8 dot: the one capability the mmv_mw tier does key off.
    let no_dp4a = infr_core::backend::Capabilities {
        i8_dot: false,
        ..intel.clone()
    };
    // `mmv_mw.decode_int8` at its defaults, every format on, and every format off. A VALUE per
    // sweep step — no process env, no guard, no serialization needed. The decode set reads
    // no capability, so one device's tuning serves both vendors.
    let set = |v: &str| {
        let tune = format!("mmv_mw.decode_int8={v}");
        crate::tuning::tests::fixture_tuning_env("unknown", &[("INFR_TUNE", &tune)])
    };
    let settings = [
        ("default", crate::tuning::tests::fixture_tuning("unknown")),
        ("true", set("true")),
        ("false", set("false")),
    ];
    for (setting, t) in &settings {
        for dt in POLICY_DTYPES {
            let decode_int8 = t.mmv_decode_int8(dt);
            let verify_int8 = mrow_int8_dtype_ok(t, dt, true);
            assert_eq!(
                decode_int8, verify_int8,
                "decode_int8={setting} {dt:?}: decode int8={decode_int8} but MTP-verify \
                 int8={verify_int8} — ASYMMETRIC (the Q5_K bug class)"
            );
            // By default, ordinary prefill is never more conservative than MTP-verify (the
            // decode set's default is a subset of the prefill set's) — prefill has no partner
            // to protect, so it is equal or more permissive. An override can make it stricter.
            let prefill_int8 = mrow_int8_dtype_ok(t, dt, false);
            assert!(
                prefill_int8 || !verify_int8,
                "decode_int8={setting} {dt:?}: verify int8={verify_int8} but prefill \
                 int8={prefill_int8} — prefill is stricter than verify, backwards"
            );
        }
    }
    // The rest of the assertions are on the SHIPPING default.
    let vk = infr_core::config::VulkanCfg::default();
    let t = &settings[0].1;
    // The shipping generic default: all 13 `MMV_MW_DTYPES` (including IQ4_XS) are ON in both
    // decode and verify.
    for dt in POLICY_DTYPES {
        assert!(t.mmv_decode_int8(dt), "{dt:?} decode");
        assert!(mrow_int8_dtype_ok(t, dt, true), "{dt:?} verify");
    }
    // Every dtype's ORDINARY PREFILL is on by default (`mmv_mrow.prefill_int8`) regardless of
    // the decode/verify policy above — this is the actual point of the split: prefill has no
    // partner to protect.
    for (setting, t) in &settings {
        for dt in POLICY_DTYPES {
            assert!(
                mrow_int8_dtype_ok(t, dt, false),
                "decode_int8={setting} {dt:?} ordinary-prefill mrow must stay on"
            );
        }
    }
    // The int8 decode tier itself, at a projection-sized GEMV: both vendors are offered it for
    // the same formats, and the device without dp4a is offered none — the f32 path — even
    // though the dtype is on the decode list.
    let (in_f, out_f) = (4096, 4096);
    let mut offered = 0;
    for dt in POLICY_DTYPES {
        let pick = mmv_mw_choice(&amd, &vk, t, dt, in_f, out_f, false);
        assert_eq!(
            pick,
            mmv_mw_choice(&intel, &vk, t, dt, in_f, out_f, false),
            "{dt:?}: the int8 decode tier differs by vendor"
        );
        assert!(
            !mmv_mw_choice(&no_dp4a, &vk, t, dt, in_f, out_f, false),
            "{dt:?}: an int8 GEMV offered to a device without packed int8 dot"
        );
        offered += usize::from(pick);
    }
    assert!(
        offered > 0,
        "no dtype reached the int8 tier — the comparison above proved nothing"
    );
    // Every format off: no format reaches the tier, on either vendor.
    for dt in POLICY_DTYPES {
        for caps in [&amd, &intel] {
            assert!(!mmv_mw_choice(
                caps,
                &vk,
                &settings[2].1,
                dt,
                in_f,
                out_f,
                false
            ));
        }
    }
}

/// `mmv_mw_choice` honors `mmv_mw.min_elems`: the shipped `0` default admits small shapes
/// (while still enforcing `caps.i8_dot`, dtype policy, and `in_f % 32 == 0`), an override to
/// `2 << 20` declines smaller projections (e.g. `1024x1024` / `1152x1152`) and admits
/// `>= 2 << 20` (`2048x1024`), and `max` declines even large projections.
#[test]
fn mmv_mw_choice_follows_min_elems() {
    let vk = infr_core::config::VulkanCfg::default();
    let dot = nc_caps(true);
    let no_dot = nc_caps(false);

    let def = crate::tuning::tests::fixture_tuning("unknown");
    assert_eq!(def.mmv_mw_min_elems, 0);
    assert!(mmv_mw_choice(
        &dot,
        &vk,
        &def,
        DType::Q4K,
        1024,
        1024,
        false
    ));
    assert!(mmv_mw_choice(
        &dot,
        &vk,
        &def,
        DType::Q4K,
        1152,
        1152,
        false
    ));
    assert!(mmv_mw_choice(&dot, &vk, &def, DType::Q4K, 256, 256, false));
    assert!(
        !mmv_mw_choice(&dot, &vk, &def, DType::Q4K, 1000, 1024, false),
        "in_f % 32 != 0 must stay off even at min_elems=0"
    );
    assert!(
        !mmv_mw_choice(&no_dot, &vk, &def, DType::Q4K, 1024, 1024, false),
        "no i8_dot must stay off even at min_elems=0"
    );
    let zero_q8_off = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mw.decode_int8@q8_0=false")],
    );
    assert!(
        !mmv_mw_choice(&dot, &vk, &zero_q8_off, DType::Q8_0, 1024, 1024, false),
        "disabled decode dtype must stay off even at min_elems=0"
    );

    let floored = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mw.min_elems=2097152")],
    );
    assert_eq!(floored.mmv_mw_min_elems, 2 << 20);
    assert!(!mmv_mw_choice(
        &dot,
        &vk,
        &floored,
        DType::Q4K,
        1024,
        1024,
        false
    ));
    assert!(!mmv_mw_choice(
        &dot,
        &vk,
        &floored,
        DType::Q4K,
        1152,
        1152,
        false
    ));
    assert!(mmv_mw_choice(
        &dot,
        &vk,
        &floored,
        DType::Q4K,
        2048,
        1024,
        false
    ));
    assert!(mmv_mw_choice(
        &dot,
        &vk,
        &floored,
        DType::Q4K,
        1024,
        2048,
        false
    ));

    let cap_max = crate::tuning::tests::fixture_tuning_env(
        "unknown",
        &[("INFR_TUNE", "mmv_mw.min_elems=max")],
    );
    assert_eq!(cap_max.mmv_mw_min_elems, usize::MAX);
    assert!(!mmv_mw_choice(
        &dot,
        &vk,
        &cap_max,
        DType::Q4K,
        4096,
        4096,
        false
    ));
}

/// The drift guard the SSOT lists promise (`infr_core::tensor::MOE_MMQ_DTYPES`'s doc): every
/// dtype claimed by the batched-mmq family must ALSO have the small-m id-GEMV kernels its
/// per-token/decode fallback needs (a format on the fast path but not the slow one would
/// panic at decode time), the paged set must have its paged twins AND mirror the mmq set in
/// full (the pager is the sole MoE offload mechanism — an mmq dtype missing a paged build
/// would silently fall back to the far slower id-GEMV prefill segment when paged), and the
/// subset/sact relations must hold. Pure name-table checks — the per-format GPU parity tests
/// in this module exercise the actual `matmul_mmq_experts(_paged)` dispatch arms (whose `_ =>
/// unreachable!` is the runtime backstop for a listed-but-unwired format).
#[test]
fn moe_mmq_drift_test() {
    use infr_core::tensor::{MOE_MMQ_DTYPES, MOE_MMQ_PAGED_DTYPES, MOE_MMQ_SACT_DTYPES};
    for &dt in MOE_MMQ_DTYPES {
        assert!(
            crate::linear::native_id_kernel_name(dt).is_some(),
            "{dt:?} is mmq-covered but has no small-m id-GEMV kernel (decode fallback)"
        );
        assert!(
            crate::linear::native_idm_kernel_name(dt).is_some(),
            "{dt:?} is mmq-covered but has no multi-slot idm-GEMV kernel (decode fallback)"
        );
        assert!(
            infr_core::tensor::moe_paged_mmq_ok(dt),
            "{dt:?} is mmq-covered but has no paged (_xpg) batched build — paged prefill \
             would silently degrade to the id-GEMV segment"
        );
    }
    for &dt in MOE_MMQ_PAGED_DTYPES {
        assert!(
            infr_core::tensor::moe_mmq_ok(dt),
            "{dt:?} is paged-mmq but not in MOE_MMQ_DTYPES (subset violated)"
        );
        assert!(
            crate::linear::native_id_paged_kernel_name(dt).is_some()
                && crate::linear::native_idm_paged_kernel_name(dt).is_some(),
            "{dt:?} is paged-mmq but lacks a paged id/idm-GEMV kernel (paged decode fallback)"
        );
    }
    for &dt in MOE_MMQ_SACT_DTYPES {
        assert!(
            infr_core::tensor::moe_mmq_ok(dt),
            "{dt:?} is sact-classified but not in MOE_MMQ_DTYPES (subset violated)"
        );
    }
}

/// Prove the adapter machinery end-to-end (compile → bind → execute → download): a one-op
/// `RmsNorm` graph run through the Vulkan seam must match a host reference. (Milestone #2: a
/// small graph runs on Vulkan.)
///
/// On the SHARED harness (`infr_testkit::run_graph`) — see the `linear_graph_matches_host`
/// doc for what the conversion buys and what is left to follow up.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn rmsnorm_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, dim, eps) = (2usize, 8usize, 1e-6f32);
    let x: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.1 - 0.4).collect();
    let w: Vec<f32> = (0..dim).map(|i| 1.0 + i as f32 * 0.05).collect();
    // host reference rmsnorm
    let mut want = vec![0f32; rows * dim];
    for r in 0..rows {
        let b = r * dim;
        let ss = (0..dim).map(|i| x[b + i] * x[b + i]).sum::<f32>() / dim as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..dim {
            want[b + i] = x[b + i] * s * w[i];
        }
    }
    // build the graph
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::RmsNorm {
        x: xi,
        weight: wi,
        dst: yi,
        rows: rows as u32,
        dim: dim as u32,
        eps,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (wi, infr_testkit::f32_bytes(&w)),
        ],
        yi,
        rows * dim,
    );
    for i in 0..rows * dim {
        assert!(
            (got[i] - want[i]).abs() < 1e-3,
            "rmsnorm mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// `Op::AttnTemp` against an f64 reference of `llm_graph_input_attn_temp`'s factor, out of
/// place and in place, on every shared case. The device logarithm is the GLSL `log`, a few f32
/// ulps from the reference's f64 one, hence the looser bound than the CPU's.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attn_temp_matches_the_reference_factor() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    for case in infr_testkit::attn_temp_cases() {
        infr_testkit::check_attn_temp(&be_, case, f64::ln, 4e-6);
    }
}

/// A graph holding an `Op::AttnTemp` never replays: the op's factor is computed from the
/// position baked into it at record time.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attn_temp_refuses_decode_replay() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![4], DType::F32));
    g.push(Op::AttnTemp {
        x,
        dst: x,
        rows: 1,
        n: 4,
        pos: 9,
        floor_scale: 8,
        scale: 0.1,
        offset: 0,
    });
    assert!(matches!(
        decode_refusal(&be_, &g),
        Some(DecodeRefusal::NoDynKernel {
            op: 0,
            kind: "AttnTemp"
        })
    ));
}

/// A one-op `GatedRmsNorm` graph (fused per-head RMSNorm + SiLU gate, qwen35 DeltaNet z-gate)
/// through the seam must match `rmsnorm(x,w) * silu(z)` computed in two host passes — i.e.
/// the SAME thing the split `QkNorm`→`GatedAct` pair produces. Multi-head (n_head=2) shape so
/// the per-head reduction boundary is exercised, not just a single-row rmsnorm.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_rmsnorm_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, n_head, head_dim, eps) = (2usize, 2usize, 8usize, 1e-6f32);
    let dim = n_head * head_dim;
    let x: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.1 - 0.4).collect();
    let w: Vec<f32> = (0..head_dim).map(|i| 1.0 + i as f32 * 0.05).collect();
    let z: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.37).sin()).collect();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    // host reference: per-head rmsnorm, then elementwise silu(z) gate — the split-op semantics.
    let mut want = vec![0f32; rows * dim];
    for r in 0..rows {
        for h in 0..n_head {
            let b = (r * n_head + h) * head_dim;
            let ss = (0..head_dim).map(|i| x[b + i] * x[b + i]).sum::<f32>() / head_dim as f32;
            let s = 1.0 / (ss + eps).sqrt();
            for i in 0..head_dim {
                want[b + i] = x[b + i] * s * w[i] * silu(z[b + i]);
            }
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![head_dim], DType::F32));
    let zi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::GatedRmsNorm {
        x: xi,
        weight: wi,
        gate: zi,
        dst: yi,
        rows: rows as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        eps,
    });
    let xb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let wb = be_.alloc(head_dim * 4, BufferUsage::Weights).unwrap();
    let zb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be_.upload(wb.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    be_.upload(zb.as_ref(), bytemuck::cast_slice(&z)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(zi, zb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * dim];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * dim {
        assert!(
            (got[i] - want[i]).abs() < 1e-3,
            "gated_rmsnorm mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Linear` graph (f16 weight, 1-row GEMV) through the seam must match a host matvec.
///
/// **On the shared harness** (backend-unification candidate H): the graph build stays here —
/// it IS what the test is about — but the bind/alloc/upload/compile/execute/download ladder and
/// the host oracle now come from `infr-testkit`, which cpu/metal drive the same way. Same
/// shapes, same reference, same tolerance; ~20 lines of boilerplate gone.
///
/// Follow-up: the other ~70 `*_matches_host` tests in this crate can move the same way, but
/// several (the `moe_ffn_*` family, the pager/mmq integration tests) build multi-op graphs with
/// several read-back tensors, which needs a multi-output `run_graph` the harness does not have
/// yet. Converted here + `rmsnorm_graph_matches_host` + `gated_act_silu_matches_host` to prove
/// the shape, deliberately NOT mass-rewritten.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn linear_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (in_f, out_f) = (16usize, 4usize);
    let x: Vec<f32> = (0..in_f).map(|i| i as f32 * 0.1 - 0.8).collect();
    let w: Vec<f32> = (0..out_f * in_f).map(|i| (i as f32 * 0.03).sin()).collect();
    let wf16 = infr_testkit::f16_bytes(&w);
    // Host reference uses the same f16-rounded weight the GPU reads — i.e. the shared decode
    // oracle over the SAME bytes, then the shared reference GEMV.
    let wq = infr_testkit::dequant_oracle(DType::F16, &wf16);
    let want = infr_testkit::ref_linear(&x, &wq, 1, in_f, out_f);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
    let yi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wf16)],
        yi,
        out_f,
    );
    for o in 0..out_f {
        assert!(
            (got[o] - want[o]).abs() < 1e-2,
            "linear mismatch at {o}: got {} want {}",
            got[o],
            want[o]
        );
    }
}

/// Prefill GEMMs whose `in_f` is a multiple of 32 but not of 64 must match a host reference.
/// The narrow warptiles stage k in 64-wide steps with no tail guard, so on such a width the
/// last step folds the next row's first 32 elements into every dot. Each shape reaches one of
/// the routes that picked such a tile: the A_GLOBAL tile (Q8_0), split-K (`in_f >= 1024`,
/// Q8_0 and the F16 arm), and `matmul_native_off`'s narrow pick (Q5_0, BF16 — no A_GLOBAL
/// build).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn linear_gemm_k_odd_32_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !crate::test_has_f16_coopmat(&be_, "linear_gemm_k_odd_32_matches_host") {
        return;
    }
    let (m, out_f) = (64usize, 128usize);
    let mut bad = Vec::new();
    for (dt, in_f) in [
        (DType::Q8_0, 480usize),
        (DType::Q8_0, 1056),
        (DType::Q5_0, 480),
        (DType::Bf16, 480),
        (DType::F16, 1056),
    ] {
        let (blk_elems, blk_bytes) = infr_gguf::block_layout(dt);
        // 0x00..=0x3F keeps every f16/bf16 scale or value finite and small.
        let wb: Vec<u8> = (0..out_f * in_f / blk_elems * blk_bytes)
            .map(|i| ((i.wrapping_mul(2654435761) >> 7) % 0x40) as u8)
            .collect();
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
            .collect();
        let want =
            infr_testkit::ref_linear(&x, &infr_testkit::dequant_oracle(dt, &wb), m, in_f, out_f);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: yi,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        let got = infr_testkit::run_graph(
            &be_,
            &g,
            &[(xi, infr_testkit::f32_bytes(&x)), (wi, wb)],
            yi,
            m * out_f,
        );
        // Worst deviation against the reference RMS: f16 operands land near 1e-3, a folded
        // 32-element tail near 1.
        let rms =
            (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let worst = got.iter().zip(&want).fold(0f64, |a, (g, w)| {
            infr_testkit::nan_max64(a, (*g as f64 - *w as f64).abs())
        });
        println!(
            "{dt:?} m={m} in_f={in_f} out_f={out_f}: {:.2e} of the output RMS",
            worst / rms
        );
        if worst / rms >= 1e-2 {
            bad.push(format!("{dt:?} in_f={in_f}"));
        }
    }
    assert!(
        bad.is_empty(),
        "GEMMs diverge from the host reference: {bad:?}"
    );
}

/// A one-op `GatedAct` (SwiGLU: silu(gate)·up) graph through the seam must match a host loop.
///
/// On the SHARED harness (`infr_testkit::run_graph`) — see `linear_graph_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_act_silu_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let nff = 8usize;
    let gate: Vec<f32> = (0..nff).map(|i| i as f32 * 0.2 - 0.7).collect();
    let up: Vec<f32> = (0..nff).map(|i| 1.0 - i as f32 * 0.1).collect();
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let want: Vec<f32> = (0..nff).map(|i| silu(gate[i]) * up[i]).collect();
    let mut g = Graph::new();
    let gi = g.input(TensorDesc::new(vec![1, nff], DType::F32));
    let ui = g.input(TensorDesc::new(vec![1, nff], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, nff], DType::F32));
    g.push(Op::GatedAct {
        gate: gi,
        up: ui,
        dst: yi,
        rows: 1,
        nff: nff as u32,
        act: Activation::Silu,
        up_off: 0,
        gate_stride: 0,
        up_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (gi, infr_testkit::f32_bytes(&gate)),
            (ui, infr_testkit::f32_bytes(&up)),
        ],
        yi,
        nff,
    );
    for i in 0..nff {
        assert!(
            (got[i] - want[i]).abs() < 1e-3,
            "gated_act mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `QkNormRope` graph (per-head RMSNorm + RoPE, f32 in → f16 out, positions tensor) must
/// match a host reference (f16 tolerance).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn qk_norm_rope_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, hd, pos) = (2usize, 8usize, 3usize);
    let (eps, theta, rope_dim) = (1e-6f32, 10000.0f32, 8usize);
    let x: Vec<f32> = (0..nh * hd).map(|i| i as f32 * 0.1 - 0.5).collect();
    let w: Vec<f32> = (0..hd).map(|i| 1.0 + i as f32 * 0.05).collect();
    // host reference: per-head rmsnorm (×w) then split-half NEOX rope
    let mut want = vec![0f32; nh * hd];
    let hf = rope_dim / 2;
    for h in 0..nh {
        let b = h * hd;
        let ss = (0..hd).map(|i| x[b + i] * x[b + i]).sum::<f32>() / hd as f32;
        let s = 1.0 / (ss + eps).sqrt();
        let nrm: Vec<f32> = (0..hd).map(|i| x[b + i] * s * w[i]).collect();
        want[b..b + hd].copy_from_slice(&nrm);
        for p in 0..hf {
            let ang = pos as f32 * theta.powf(-2.0 * p as f32 / rope_dim as f32);
            let (sn, c) = (ang.sin(), ang.cos());
            want[b + p] = nrm[p] * c - nrm[p + hf] * sn;
            want[b + p + hf] = nrm[p] * sn + nrm[p + hf] * c;
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pi = g.input(TensorDesc::new(vec![1], DType::I32));
    let yi = g.output(TensorDesc::new(vec![1, nh, hd], DType::F16));
    g.push(Op::QkNormRope {
        x: xi,
        weight: wi,
        positions: pi,
        dst: yi,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta,
        eps,
        freq_factors: None,
        x_stride: 0,
    });
    let xb = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let wb = be_.alloc(hd * 4, BufferUsage::Weights).unwrap();
    let pb = be_.alloc(4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be_.upload(wb.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    be_.upload(pb.as_ref(), &(pos as i32).to_le_bytes())
        .unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(pi, pb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut y16 = vec![0u8; nh * hd * 2];
    be_.download(yb.as_ref(), &mut y16).unwrap();
    let got: Vec<f32> = y16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_le_bytes(c).to_f32())
        .collect();
    for i in 0..nh * hd {
        assert!(
            (got[i] - want[i]).abs() < 2e-2,
            "qk_norm_rope mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Op::QkNorm` graph with F16 x/dst (llama4's post-rope weightless Q/K L2-norm,
/// in-place on the f16 rope scratch — `x == dst`, exactly the shape `seam/runner.rs` emits on
/// rope layers) must match a host per-head RMSNorm computed on the SAME f16-rounded input.
/// Multi-head (n_head=2) exercises the per-head reduction boundary — the op doesn't
/// distinguish Q from K, just a head count, so this also covers K's `nkv`-headed call.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn qk_norm_f16_inplace_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, hd, eps) = (2usize, 8usize, 1e-6f32);
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let x_f32: Vec<f32> = (0..nh * hd).map(|i| i as f32 * 0.1 - 0.5).collect();
    let w: Vec<f32> = (0..hd).map(|i| 1.0 + i as f32 * 0.05).collect(); // NOT ones — general
    let xb16 = to_f16(&x_f32);
    let x = deq(&xb16); // the f16-rounded input the GPU shader actually reads
                        // host reference: per-head rmsnorm(x) * w, on the SAME f16-rounded input.
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let b = h * hd;
        let ss = (0..hd).map(|i| x[b + i] * x[b + i]).sum::<f32>() / hd as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..hd {
            want[b + i] = x[b + i] * s * w[i];
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, nh, hd], DType::F16));
    let wi = g.weight(TensorDesc::new(vec![hd], DType::F32));
    g.push(Op::QkNorm {
        x: xi,
        weight: Some(wi),
        dst: xi, // in-place — matches the runner's q16/k16 usage exactly
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        eps,
        x_stride: 0,
    });
    let xbuf = be_.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
    let wbuf = be_.alloc(hd * 4, BufferUsage::Weights).unwrap();
    be_.upload(xbuf.as_ref(), &xb16).unwrap();
    be_.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xbuf.as_ref());
    bind.bind(wi, wbuf.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got16 = vec![0u8; nh * hd * 2];
    be_.download(xbuf.as_ref(), &mut got16).unwrap();
    let got = deq(&got16);
    for i in 0..nh * hd {
        assert!(
            (got[i] - want[i]).abs() < 2e-2,
            "qk_norm f16 in-place mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Op::Copy` graph with a cross-dtype (f32 src → f16 dst) shape — llama4's NoPE
/// (global) attention layers cast the raw Q/K projection into the f16 rope scratch this way
/// (`seam/runner.rs`, `nope` branch) — must match the f32 values cast to f16, NOT a raw byte
/// copy (which would corrupt every value: f32 is 2x f16's width). Same-dtype `Copy` (the
/// common case elsewhere) is exercised implicitly by every other graph test that uses it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn copy_f32_to_f16_cast_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let n = 37usize; // not a multiple of the dispatch's local size — exercises the tail
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.31).sin() * 3.0).collect();
    let want: Vec<f32> = x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![n], DType::F32));
    let yi = g.output(TensorDesc::new(vec![n], DType::F16));
    g.push(Op::Copy {
        src: xi,
        src_off: 0,
        dst: yi,
        dst_off: 0,
        n: n as u32,
    });
    let xb = be_.alloc(n * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(n * 2, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got16 = vec![0u8; n * 2];
    be_.download(yb.as_ref(), &mut got16).unwrap();
    let got: Vec<f32> = got16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_le_bytes(c).to_f32())
        .collect();
    for i in 0..n {
        assert_eq!(
            got[i], want[i],
            "copy f32->f16 cast mismatch at {i}: got {} want {}",
            got[i], want[i]
        );
    }
}

/// Absolute tolerance for the f16-input `Attention` graphs against their host oracles. Both
/// sides read the SAME f16-rounded q/k/v and accumulate in f32, so only reassociation separates
/// them. A bound near the outputs' own magnitude passes a halved score scale or a dropped
/// causal key; this one fails both on every case these tests run.
const ATTN_VS_HOST_TOL: f32 = 1e-4;

/// A one-op `Attention` graph (GQA, causal, f16 q + f16 KV) must match a host softmax-attention.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attention_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd, pos) = (2usize, 1usize, 8usize, 2usize);
    let kv_len = pos + 1; // causal: query at `pos` attends keys 0..=pos
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.07).sin()).collect();
    let k: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| i as f32 * 0.01 - 0.1)
        .collect();
    let (qf, kf, vf) = (to_f16(&q), to_f16(&k), to_f16(&v));
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf)); // host uses the same f16-rounded values
                                                       // host GQA softmax attention
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let mut sc = vec![0f32; kv_len];
        let mut mx = f32::NEG_INFINITY;
        for (j, scj) in sc.iter_mut().enumerate() {
            let d: f32 = (0..hd)
                .map(|x| qd[h * hd + x] * kd[(j * nkv + kvh) * hd + x])
                .sum();
            *scj = d * scale;
            mx = mx.max(*scj);
        }
        let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
        for (j, &s) in sc.iter().enumerate() {
            let p = (s - mx).exp() / l;
            for x in 0..hd {
                want[h * hd + x] += p * vd[(j * nkv + kvh) * hd + x];
            }
        }
    }
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![1, nh, hd], DType::F16));
    let ki = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vi = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let yi = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst: yi,
        rows: 1,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let qb = be_.alloc(qf.len(), BufferUsage::Activations).unwrap();
    let kb = be_.alloc(kf.len(), BufferUsage::Activations).unwrap();
    let vb = be_.alloc(vf.len(), BufferUsage::Activations).unwrap();
    let yb = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    be_.upload(qb.as_ref(), &qf).unwrap();
    be_.upload(kb.as_ref(), &kf).unwrap();
    be_.upload(vb.as_ref(), &vf).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(qi, qb.as_ref());
    bind.bind(ki, kb.as_ref());
    bind.bind(vi, vb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; nh * hd];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..nh * hd {
        assert!(
            (got[i] - want[i]).abs() < ATTN_VS_HOST_TOL,
            "attention mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Softmax` graph (row-wise, with a non-trivial `scale`) must match a host softmax.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn softmax_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, dim, scale) = (3usize, 300usize, 1.3f32);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| (i as f32 * 0.037).sin() * 5.0)
        .collect();
    let mut want = vec![0f32; rows * dim];
    for r in 0..rows {
        let b = r * dim;
        let row = &x[b..b + dim];
        let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
        let mut denom = 0f32;
        for (w, &v) in want[b..b + dim].iter_mut().zip(row) {
            *w = (v * scale - mx).exp();
            denom += *w;
        }
        for w in want[b..b + dim].iter_mut() {
            *w /= denom;
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::Softmax {
        x: xi,
        dst: yi,
        rows: rows as u32,
        dim: dim as u32,
        scale,
        scale_buf: None,
    });
    let xb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * dim];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * dim {
        assert!(
            (got[i] - want[i]).abs() < 1e-4,
            "softmax mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// `Op::Softmax` with `scale_buf: Some(_)` (the DiffusionGemma denoise perf path — see its doc)
/// must match the SAME host softmax as `scale`, with the scale sourced from a bound 1-element
/// buffer instead of a push constant. Also checks that a plan built ONCE and re-`execute`d with
/// a DIFFERENT `scale_buf` value each time picks up the new scale — the whole point of the
/// mechanism (a cached/replayed plan varying its softmax temperature without a rebuild).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn softmax_dyn_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, dim) = (3usize, 300usize);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| (i as f32 * 0.037).sin() * 5.0)
        .collect();
    let host_softmax = |scale: f32| -> Vec<f32> {
        let mut want = vec![0f32; rows * dim];
        for r in 0..rows {
            let b = r * dim;
            let row = &x[b..b + dim];
            let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
            let mut denom = 0f32;
            for (w, &v) in want[b..b + dim].iter_mut().zip(row) {
                *w = (v * scale - mx).exp();
                denom += *w;
            }
            for w in want[b..b + dim].iter_mut() {
                *w /= denom;
            }
        }
        want
    };
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let si = g.input(TensorDesc::new(vec![1], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::Softmax {
        x: xi,
        dst: yi,
        rows: rows as u32,
        dim: dim as u32,
        scale: 1.0, // ignored — scale_buf takes over
        scale_buf: Some(si),
    });
    let xb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let sb = be_.alloc(4, BufferUsage::Staging).unwrap();
    let yb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(si, sb.as_ref());
    bind.bind(yi, yb.as_ref());
    // Same compiled plan, replayed with two DIFFERENT scale_buf values — exactly the
    // DiffusionGemma denoise loop's per-step usage (see `crates/infr-llama/src/seam/
    // runner.rs`'s denoise call site).
    for &scale in &[1.3f32, 0.42f32] {
        be_.upload(sb.as_ref(), &scale.to_le_bytes()).unwrap();
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * dim];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_softmax(scale);
        for i in 0..rows * dim {
            assert!(
                (got[i] - want[i]).abs() < 1e-4,
                "softmax_dyn mismatch at scale={scale} i={i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// DiffusionGemma Phase-B: the FULL in-graph self-conditioning subgraph (softmax → soft-embed
/// matmul → scale → rmsnorm → gate/up linears → gated-GELU → down linear — the exact op
/// sequence `seam.rs`'s `build` emits for a SC-on denoise step) at small synthetic dims,
/// compared against a host reference computed against the SAME f16-rounded weights (isolating
/// the graph WIRING/layout from f16 rounding noise, like `linear_graph_matches_host`). This is
/// "one SC denoise step" in miniature — the real model's SC block is this identical op
/// sequence at production sizes (ne/vocab/nff/canvas_length), just with GGUF-loaded weights.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn diffusion_gemma_sc_subgraph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (cc, vocab, ne, nff) = (4usize, 512usize, 128usize, 256usize);
    let eps = 1e-6f32;
    let scale = 1.0f32; // production always premultiplies temp_inv on the host (see seam.rs)

    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };

    let sc_logits: Vec<f32> = (0..cc * vocab)
        .map(|i| (i as f32 * 0.0131).sin() * 4.0)
        .collect();
    let embt: Vec<f32> = (0..ne * vocab)
        .map(|i| (i as f32 * 0.0007).cos() * 0.3)
        .collect();
    let gate_w: Vec<f32> = (0..nff * ne)
        .map(|i| (i as f32 * 0.0011).sin() * 0.2)
        .collect();
    let up_w: Vec<f32> = (0..nff * ne)
        .map(|i| (i as f32 * 0.0017).cos() * 0.2)
        .collect();
    let down_w: Vec<f32> = (0..ne * nff)
        .map(|i| (i as f32 * 0.0013).sin() * 0.2)
        .collect();
    let pre_norm: Vec<f32> = (0..ne).map(|i| 1.0 + i as f32 * 0.01).collect();

    // Host uses the SAME f16-rounded weights the GPU reads (isolates wiring, not rounding).
    let (embt16, gate16, up16, down16) = (
        to_f16(&embt),
        to_f16(&gate_w),
        to_f16(&up_w),
        to_f16(&down_w),
    );
    let (embq, gateq, upq, downq) = (deq(&embt16), deq(&gate16), deq(&up16), deq(&down16));

    let mut want = vec![0f32; cc * ne];
    for r in 0..cc {
        let row = &sc_logits[r * vocab..(r + 1) * vocab];
        let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
        let mut probs = vec![0f32; vocab];
        let mut denom = 0f32;
        for (p, &v) in probs.iter_mut().zip(row) {
            *p = (v * scale - mx).exp();
            denom += *p;
        }
        for p in probs.iter_mut() {
            *p /= denom;
        }
        // soft = probs @ embT — embq is [ne, vocab] row-major (Op::Linear's weight layout).
        let mut soft = vec![0f32; ne];
        for (e, s) in soft.iter_mut().enumerate() {
            let erow = &embq[e * vocab..(e + 1) * vocab];
            *s = probs.iter().zip(erow).map(|(&p, &w)| p * w).sum::<f32>() * (ne as f32).sqrt();
        }
        let ms: f32 = soft.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        let normed: Vec<f32> = soft
            .iter()
            .zip(&pre_norm)
            .map(|(&x, &w)| x * inv * w)
            .collect();
        let mut gv = vec![0f32; nff];
        let mut uv = vec![0f32; nff];
        for f in 0..nff {
            let grow = &gateq[f * ne..(f + 1) * ne];
            let urow = &upq[f * ne..(f + 1) * ne];
            gv[f] = grow.iter().zip(&normed).map(|(&w, &x)| w * x).sum();
            uv[f] = urow.iter().zip(&normed).map(|(&w, &x)| w * x).sum();
        }
        let act: Vec<f32> = gv
            .iter()
            .zip(&uv)
            .map(|(&gd, &ud)| {
                let gelu = 0.5 * gd * (1.0 + (0.797_884_6 * (gd + 0.044715 * gd * gd * gd)).tanh());
                gelu * ud
            })
            .collect();
        for (e, w_row) in want[r * ne..(r + 1) * ne].iter_mut().enumerate() {
            let drow = &downq[e * nff..e * nff + nff];
            *w_row = drow.iter().zip(&act).map(|(&w, &a)| w * a).sum();
        }
    }

    let mut g = Graph::new();
    let logits_i = g.input(TensorDesc::new(vec![cc, vocab], DType::F32));
    let embt_i = g.weight(TensorDesc::new(vec![ne, vocab], DType::F16));
    let pre_norm_i = g.weight(TensorDesc::new(vec![ne], DType::F32));
    let gate_i = g.weight(TensorDesc::new(vec![nff, ne], DType::F16));
    let up_i = g.weight(TensorDesc::new(vec![nff, ne], DType::F16));
    let down_i = g.weight(TensorDesc::new(vec![ne, nff], DType::F16));
    let sig_i = g.output(TensorDesc::new(vec![cc, ne], DType::F32));

    let probs_i = g.internal(TensorDesc::new(vec![cc, vocab], DType::F32));
    g.push(Op::Softmax {
        x: logits_i,
        dst: probs_i,
        rows: cc as u32,
        dim: vocab as u32,
        scale,
        scale_buf: None,
    });
    let soft_i = g.internal(TensorDesc::new(vec![cc, ne], DType::F32));
    g.push(Op::Linear {
        x: probs_i,
        weight: embt_i,
        dst: soft_i,
        m: cc as u32,
        in_f: vocab as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    g.push(Op::Scale {
        x: soft_i,
        dst: soft_i,
        s: (ne as f32).sqrt(),
        n: (cc * ne) as u32,
    });
    let normed_i = g.internal(TensorDesc::new(vec![cc, ne], DType::F32));
    g.push(Op::RmsNorm {
        x: soft_i,
        weight: pre_norm_i,
        dst: normed_i,
        rows: cc as u32,
        dim: ne as u32,
        eps,
    });
    let g_i = g.internal(TensorDesc::new(vec![cc, nff], DType::F32));
    let u_i = g.internal(TensorDesc::new(vec![cc, nff], DType::F32));
    g.push(Op::Linear {
        x: normed_i,
        weight: gate_i,
        dst: g_i,
        m: cc as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: normed_i,
        weight: up_i,
        dst: u_i,
        m: cc as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    let act_i = g.internal(TensorDesc::new(vec![cc, nff], DType::F32));
    g.push(Op::GatedAct {
        gate: g_i,
        up: u_i,
        dst: act_i,
        rows: cc as u32,
        nff: nff as u32,
        act: Activation::Gelu,
        up_off: 0,
        gate_stride: 0,
        up_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: act_i,
        weight: down_i,
        dst: sig_i,
        m: cc as u32,
        in_f: nff as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let logits_b = be_.alloc(cc * vocab * 4, BufferUsage::Activations).unwrap();
    let embt_b = be_.alloc(embt16.len(), BufferUsage::Weights).unwrap();
    let pre_norm_b = be_.alloc(ne * 4, BufferUsage::Weights).unwrap();
    let gate_b = be_.alloc(gate16.len(), BufferUsage::Weights).unwrap();
    let up_b = be_.alloc(up16.len(), BufferUsage::Weights).unwrap();
    let down_b = be_.alloc(down16.len(), BufferUsage::Weights).unwrap();
    let sig_b = be_.alloc(cc * ne * 4, BufferUsage::Activations).unwrap();
    be_.upload(logits_b.as_ref(), bytemuck::cast_slice(&sc_logits))
        .unwrap();
    be_.upload(embt_b.as_ref(), &embt16).unwrap();
    be_.upload(pre_norm_b.as_ref(), bytemuck::cast_slice(&pre_norm))
        .unwrap();
    be_.upload(gate_b.as_ref(), &gate16).unwrap();
    be_.upload(up_b.as_ref(), &up16).unwrap();
    be_.upload(down_b.as_ref(), &down16).unwrap();

    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(logits_i, logits_b.as_ref());
    bind.bind(embt_i, embt_b.as_ref());
    bind.bind(pre_norm_i, pre_norm_b.as_ref());
    bind.bind(gate_i, gate_b.as_ref());
    bind.bind(up_i, up_b.as_ref());
    bind.bind(down_i, down_b.as_ref());
    bind.bind(sig_i, sig_b.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; cc * ne];
    be_.download(sig_b.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();

    let cos = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    for r in 0..cc {
        let (w, g_) = (&want[r * ne..(r + 1) * ne], &got[r * ne..(r + 1) * ne]);
        let c = cos(w, g_);
        println!("diffusion_gemma_sc_subgraph_matches_host: row {r} cosine={c:.5}");
        assert!(c > 0.99, "row {r}: SC subgraph cosine too low: {c}");
    }
}

/// Small-m attention through the split-K path (rows 2..63, kv_len > chunk — the SHORT TURN
/// suffix-prefill shape): every row's output must match a host oracle with the PER-ROW causal
/// bound (row r attends keys 0..=pos+r), full-causal and sliding-window. rows=17 also covers
/// the 9..63 band; kv_len=300 > chunk (=64) forces the split route, not the scalar fallback.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_small_m_split_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (4usize, 2usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    // kv=300 exercises the per-row split grid; kv=8300 with rows >= 12 exercises the
    // rows-BATCHED tier (attn_partial_mrows_c256) — including a short last row-group (17 =
    // 4+4+4+4+1) and a windowed case. (Flash needs Internal q/dst, so raw-input graphs like
    // these always take the split family.)
    for (rows, window, kv_len) in [
        (2usize, 0usize, 300usize),
        (5, 0, 300),
        (8, 0, 300),
        (17, 0, 300),
        (4, 128, 300),
        (17, 0, 8300),
        (40, 0, 8300),
        (13, 256, 8300),
    ] {
        let pos = kv_len - rows; // the suffix occupies the last `rows` positions
        let q: Vec<f32> = (0..rows * nh * hd)
            .map(|i| (i as f32 * 0.03).sin())
            .collect();
        let k: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| (i as f32 * 0.011).cos())
            .collect();
        let v: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| ((i % 173) as f32) * 0.011 - 0.9)
            .collect();
        let (qf, kf, vf) = (to_f16(&q), to_f16(&k), to_f16(&v));
        let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));
        // host oracle: per-row causal end pos+r+1, window lo = max(0, end - window)
        let mut want = vec![0f32; rows * nh * hd];
        for r0 in 0..rows {
            let end = pos + r0 + 1;
            let lo = if window > 0 && end > window {
                end - window
            } else {
                0
            };
            for h in 0..nh {
                let kvh = h / group;
                let mut sc = vec![0f32; end - lo];
                let mut mx = f32::NEG_INFINITY;
                for (jj, scj) in sc.iter_mut().enumerate() {
                    let j = lo + jj;
                    let d: f32 = (0..hd)
                        .map(|x| qd[(r0 * nh + h) * hd + x] * kd[(j * nkv + kvh) * hd + x])
                        .sum();
                    *scj = d * scale;
                    mx = mx.max(*scj);
                }
                let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
                for (jj, &s) in sc.iter().enumerate() {
                    let j = lo + jj;
                    let p = (s - mx).exp() / l;
                    for x in 0..hd {
                        want[(r0 * nh + h) * hd + x] += p * vd[(j * nkv + kvh) * hd + x];
                    }
                }
            }
        }
        let mut g = Graph::new();
        let qi = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let ki = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
        let vi = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
        let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst: yi,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: if window > 0 {
                AttnMask::SlidingWindow(window)
            } else {
                AttnMask::Causal
            },
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let qb = be_.alloc(qf.len(), BufferUsage::Activations).unwrap();
        let kb = be_.alloc(kf.len(), BufferUsage::Activations).unwrap();
        let vb = be_.alloc(vf.len(), BufferUsage::Activations).unwrap();
        let yb = be_
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        be_.upload(qb.as_ref(), &qf).unwrap();
        be_.upload(kb.as_ref(), &kf).unwrap();
        be_.upload(vb.as_ref(), &vf).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(qi, qb.as_ref());
        bind.bind(ki, kb.as_ref());
        bind.bind(vi, vb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * nh * hd];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * nh * hd {
            assert!(
                (got[i] - want[i]).abs() < ATTN_VS_HOST_TOL,
                "small-m attention mismatch rows={rows} window={window} at {i} \
                 (row {} head {}): got {} want {}",
                i / (nh * hd),
                (i / hd) % nh,
                got[i],
                want[i]
            );
        }
    }
}

/// DiffusionGemma canvas attention (`AttnMask::Canvas`, every row attends `[lo, kv_len)`) at a
/// `kv_len` whose old `kv_len / CANVAS_CHUNK_N` chunk passed the partial kernel's score array,
/// against the host reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_canvas_long_span_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nh, nkv, hd, rows) = (2usize, 1usize, 64usize, 4usize);
    let kv_len = ATTN_PARTIAL_MAX_CHUNK * be_.tuning().canvas_chunks + 128;
    let lo = 40usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| (i as f32 * 0.03).sin())
        .collect();
    let k: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| (i as f32 * 0.011).cos())
        .collect();
    let v: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| ((i % 173) as f32) * 0.011 - 0.9)
        .collect();
    let (qf, kf, vf) = (to_f16(&q), to_f16(&k), to_f16(&v));
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));
    let group = nh / nkv;
    let mut want = vec![0f32; rows * nh * hd];
    for r0 in 0..rows {
        for h in 0..nh {
            let kvh = h / group;
            let sc: Vec<f32> = (lo..kv_len)
                .map(|j| {
                    (0..hd)
                        .map(|x| qd[(r0 * nh + h) * hd + x] * kd[(j * nkv + kvh) * hd + x])
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
            for (jj, &s) in sc.iter().enumerate() {
                let p = (s - mx).exp() / l;
                for x in 0..hd {
                    want[(r0 * nh + h) * hd + x] += p * vd[((lo + jj) * nkv + kvh) * hd + x];
                }
            }
        }
    }
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
    let ki = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vi = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst: yi,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask: AttnMask::Canvas { lo },
        pos: (kv_len - rows) as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let up = |b: &[u8]| {
        let buf = be_.alloc(b.len(), BufferUsage::Activations).unwrap();
        be_.upload(buf.as_ref(), b).unwrap();
        buf
    };
    let (qb, kb, vb) = (up(&qf), up(&kf), up(&vf));
    let yb = be_
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(qi, qb.as_ref());
    bind.bind(ki, kb.as_ref());
    bind.bind(vi, vb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * nh * hd];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * nh * hd {
        assert!(
            (got[i] - want[i]).abs() < ATTN_VS_HOST_TOL,
            "canvas attention kv_len={kv_len} at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// Prefill attention over a planar Q8_0 KV cache runs on the dequantised f16 scratch, and the
/// coopmat tiers read it in whole K/V tiles past `kv_len` (hd=128 takes the flash tier, hd=64
/// the non-FA tier). With `kv_len` off every tile boundary, a scratch sized to `kv_len` alone
/// is read past its end; the recorder's debug assertions on the K/V extent are what fail
/// here. A scratch that covers the tiles but leaves the pad unwritten fails on the output: a
/// debug build fills `alloc_uninit` buffers with NaN, and a NaN V row times its zero softmax
/// weight is NaN. Both checks need a debug build: in release the out-of-bounds read returns
/// whatever the device gives, so the output comparison alone cannot be relied on.
#[test]
#[ignore = "requires a Vulkan GPU with cooperative matrix"]
fn attention_q8_kv_prefill_off_tile_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !crate::test_has_f16_coopmat(&be_, "attention_q8_kv_prefill_off_tile_matches_host") {
        return;
    }
    let (rows, kv_len, nh, nkv) = (64usize, 300usize, 4usize, 2usize);
    // Room for the non-FA tier's 256-row padded read, so its gate (and flash's) holds.
    let cap_rows = kv_len.div_ceil(256) * 256;
    let pos = kv_len - rows;
    let group = nh / nkv;
    for hd in [128usize, 64] {
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..rows * nh * hd)
            .map(|i| half::f16::from_f32((i as f32 * 0.03).sin()).to_f32())
            .collect();
        let qf: Vec<u8> = q
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect();
        // Rows past kv_len stay zero, like a freshly allocated cache.
        let mut k = vec![0f32; cap_rows * nkv * hd];
        let mut v = vec![0f32; cap_rows * nkv * hd];
        for i in 0..kv_len * nkv * hd {
            k[i] = (i as f32 * 0.011).cos();
            v[i] = ((i % 173) as f32) * 0.011 - 0.9;
        }
        // Planar Q8_0 (store_q8.comp): int8 codes for all `cap` elements, then one f16 scale
        // per 32-element block.
        let planar = |x: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let blocks = q8_0(x);
            let cap = x.len();
            let mut out = vec![0u8; cap + cap / 32 * 2];
            for (b, blk) in blocks.chunks(34).enumerate() {
                out[cap + b * 2..cap + b * 2 + 2].copy_from_slice(&blk[..2]);
                out[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
            }
            (out, deq_q8(&blocks))
        };
        let (kq, kd) = planar(&k);
        let (vq, vd) = planar(&v);
        let mut want = vec![0f32; rows * nh * hd];
        for r0 in 0..rows {
            let end = pos + r0 + 1;
            for h in 0..nh {
                let kvh = h / group;
                let sc: Vec<f32> = (0..end)
                    .map(|j| {
                        (0..hd)
                            .map(|x| q[(r0 * nh + h) * hd + x] * kd[(j * nkv + kvh) * hd + x])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mx = sc.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
                let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
                for (j, &s) in sc.iter().enumerate() {
                    let p = (s - mx).exp() / l;
                    for x in 0..hd {
                        want[(r0 * nh + h) * hd + x] += p * vd[(j * nkv + kvh) * hd + x];
                    }
                }
            }
        }
        // The coopmat tiers need row-padded (Internal) q and dst, so route through copies.
        let n = rows * nh * hd;
        let mut g = Graph::new();
        let qin = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let qi = g.internal(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let ki = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::Q8_0));
        let vi = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::Q8_0));
        let di = g.internal(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Copy {
            src: qin,
            src_off: 0,
            dst: qi,
            dst_off: 0,
            n: n as u32,
        });
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst: di,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Copy {
            src: di,
            src_off: 0,
            dst: yi,
            dst_off: 0,
            n: n as u32,
        });
        let qb = be_.alloc(qf.len(), BufferUsage::Activations).unwrap();
        let kb = be_.alloc(kq.len(), BufferUsage::KvCache).unwrap();
        let vb = be_.alloc(vq.len(), BufferUsage::KvCache).unwrap();
        let yb = be_.alloc(n * 4, BufferUsage::Activations).unwrap();
        be_.upload(qb.as_ref(), &qf).unwrap();
        be_.upload(kb.as_ref(), &kq).unwrap();
        be_.upload(vb.as_ref(), &vq).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(qin, qb.as_ref());
        bind.bind(ki, kb.as_ref());
        bind.bind(vi, vb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; n];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..n {
            assert!(
                (got[i] - want[i]).abs() < 5e-3,
                "q8 KV prefill attention hd={hd} mismatch at {i} (row {} head {}): got {} \
                 want {}",
                i / (nh * hd),
                (i / hd) % nh,
                got[i],
                want[i]
            );
        }
    }
}

// ---- Q8_0 helpers (block=32: f16 scale + 32×int8 = 34 bytes) so a MoE test can bind id-native
// expert banks and the host reference dequants the SAME rounded values the GPU shader does. ----
fn q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for blk in x.chunks(32) {
        let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &v in blk {
            out.push(((v * id).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    out
}
fn deq_q8(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 34 * 32);
    for blk in bytes.chunks(34) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        for i in 0..32 {
            out.push((blk[2 + i] as i8 as f32) * d);
        }
    }
    out
}

// ---- Q4_K helpers (block=256: f16 d + f16 dmin + 12-byte packed 6-bit scale/min ×8 sub-blocks
// + 128 nibbles = 144 bytes) — mirrors `native_gemm_mmq_q4k`'s decode exactly (including the
// `get_scale_min_k4`-style 6-bit pack/unpack and the (sub_even low nibble, sub_odd high nibble)
// interleave), so the batched-fused isolation test can synthesize a real Q4_K gate_up bank and
// have the host reference dequant the SAME rounded values the GPU shader reads. Not a
// rate-distortion-optimal quantizer (min/max per sub-block, not llama.cpp's search) — only
// internal round-trip consistency matters for this test.
fn q4k(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 144);
    for blk in x.chunks(256) {
        let mut sc = [0u32; 8];
        let mut mn = [0u32; 8];
        let mut sub_lo = [0f32; 8]; // per-sub-block min
        let mut sub_sc = [0f32; 8]; // per-sub-block (max-min)/15
        for (j, sub) in blk.chunks(32).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            sub_lo[j] = lo;
            sub_sc[j] = ((hi - lo) / 15.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 63.0;
        let dmin = sub_lo
            .iter()
            .cloned()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-8)
            / 63.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let idmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        for j in 0..8 {
            sc[j] = ((sub_sc[j] * id).round() as i32).clamp(0, 63) as u32;
            mn[j] = ((sub_lo[j].abs() * idmin).round() as i32).clamp(0, 63) as u32;
        }
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
        // Pack the 8 (sc,mn) pairs into 12 bytes (get_scale_min_k4 convention).
        let mut scales = [0u8; 12];
        for k in 0..4 {
            scales[k] = (sc[k] & 0x3F) as u8 | (((sc[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[4 + k] = (mn[k] & 0x3F) as u8 | (((mn[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[8 + k] = (sc[4 + k] & 0xF) as u8 | (((mn[4 + k] & 0xF) as u8) << 4);
        }
        out.extend_from_slice(&scales);
        // Quantize each sub-block's 32 elements against ITS recovered (d*sc, dmin*mn) — the
        // SAME values the GPU decode reconstructs — then pack (sub_even low nibble, sub_odd
        // high nibble) per 32-byte pair-region.
        let mut q = [[0u8; 32]; 8];
        for j in 0..8 {
            let scale = d * sc[j] as f32;
            let min = dmin * mn[j] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (l, &v) in blk[j * 32..j * 32 + 32].iter().enumerate() {
                q[j][l] = (((v - min) * iscale).round() as i32).clamp(0, 15) as u8;
            }
        }
        let mut qs = [0u8; 128];
        for pair in 0..4 {
            let (lo, hi) = (&q[2 * pair], &q[2 * pair + 1]);
            for l in 0..32 {
                qs[pair * 32 + l] = (lo[l] & 0xF) | (hi[l] << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_q4k(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 144 * 256);
    for blk in bytes.chunks(144) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for j in 0..8u32 {
            let (sc, mn) = if j < 4 {
                (
                    (scales[j as usize] & 0x3F) as u32,
                    (scales[j as usize + 4] & 0x3F) as u32,
                )
            } else {
                let i2 = j as usize - 4;
                (
                    (scales[j as usize + 4] as u32 & 0xF) | (((scales[i2] as u32) >> 6) << 4),
                    (scales[j as usize + 4] as u32 >> 4) | (((scales[i2 + 4] as u32) >> 6) << 4),
                )
            };
            let scale = d * sc as f32;
            let min = dmin * mn as f32;
            let pair = (j / 2) as usize;
            let lo = (j % 2) == 0;
            for l in 0..32 {
                let byte = qs[pair * 32 + l];
                let nib = if lo { byte & 0xF } else { byte >> 4 };
                out.push(scale * nib as f32 - min);
            }
        }
    }
    out
}

/// The precision report of a backend that ran one `MoeFfn` (op 0) in `phase`: nothing untagged,
/// inconsistent or conflicting, and each of the op's parts (the router, the experts' gate and
/// up, their down) declared a precision. Returns the op's `(part, precision, kernel)` list.
fn moe_precision(
    be_: &VulkanBackend,
    phase: infr_core::precision::Phase,
) -> Vec<(Part, infr_core::precision::Precision, &'static str)> {
    let r = be_.precision();
    let p = r.phase(phase);
    assert!(p.untagged.is_empty(), "untagged: {p}");
    assert!(p.inconsistent.is_empty(), "inconsistent: {p}");
    assert!(p.conflicts.is_empty(), "conflicting: {p}");
    let op = p
        .ops
        .iter()
        .find_map(|(&(_, index), op)| (index == 0).then_some(op))
        .unwrap_or_else(|| panic!("no op 0: {p}"));
    for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
        assert!(
            op.math.iter().any(|&(q, ..)| q == part),
            "{part:?} declared no precision: {:?}",
            op.math
        );
    }
    op.math.clone()
}

/// A one-op `MoeFfn` graph (Q8_0 router + stacked experts, split gate/up, unscaled — qwen3moe's
/// exact shape) through the seam must match a host reference that mirrors the CPU `Op::MoeFfn`
/// interpreter on the SAME q8-rounded weights: router softmax → top-`n_used` → per-expert
/// SwiGLU → weighted (×scale) accumulate. Runs rows=1 (decode) and rows=4 (a small prefill
/// chunk, e.g. `pp4`) — both ≤ `moe_small_m_threshold()`, so `gate`/`up` being Q8_0 (not
/// Q4_K) doesn't matter here: this exercises only the small-m fast path either way, covering
/// `linear_native_id_multi`'s multi-row widening and (unlike
/// `moe_ffn_batched_fused_scaled_matches_host`, which only exercises the SCALED accumulate at
/// multi-row) the plain `moe_accumulate`'s `rows` generalization. Q8_0 gate/up IS also
/// eligible for the BATCHED path above threshold since the `matmul_mmq_experts` dtype
/// widening — see `moe_ffn_batched_split_q5k_gate_up_matches_host` for that coverage. The
/// precision report files the router and the expert GEMVs under their parts, consistently
/// ([`moe_precision`]).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    be_.record_precision();
    be_.op_phase(infr_core::precision::Phase::Decode);
    // ne/nff = 32 is the native-block K floor, not an arbitrary small number: the expert
    // id-GEMV decodes whole 32-element sub-blocks (`nsub = in_f/32`), and the recorder's
    // `assert_native_k` refuses anything below or off that grid. See
    // `id_gemv_multi_rejects_sub_block_in_f` (infr-vulkan tests) for what the unguarded
    // dispatch used to return instead.
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5; // deterministic weight/act filler
                                                           // Distinct per-expert router rows so top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    // Host reference uses the dequantized (q8-rounded) weights — same values the GPU reads.
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 4usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            // router logits → softmax over all experts
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                        silu(g) * u
                    })
                    .collect();
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 3e-3,
                "moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
        // Every execute lowers the MoeFfn again, binding a placeholder in the absent
        // `exp_probs_b` slot. The weight arena never rewinds, so a placeholder taken from it
        // would grow it on every pass.
        let arena_bytes = || -> u64 {
            be_.bda_weight_arena
                .lock()
                .unwrap()
                .as_ref()
                .map_or(0, |a| a.blocks.iter().map(|b| b.cursor).sum())
        };
        let before = arena_bytes();
        for _ in 0..3 {
            be_.execute(plan.as_ref(), &bind).unwrap();
        }
        assert_eq!(
            arena_bytes(),
            before,
            "re-executing a MoeFfn plan grew the weight arena (rows={rows})"
        );
    }
    moe_precision(&be_, infr_core::precision::Phase::Decode);
}

/// Plan 14, slice D: once EVERY paged expert layer has been promoted the pager session has
/// nothing left to serve, so it drops itself and the record-once decode replay returns — the
/// promoted banks resolve through the alias map, which stays. The graph is a replay-eligible
/// single-token decode (`QkNormRope` + `Attention`) over two paged `MoeFfn` layers on the
/// synthetic harness the A/P promotion test used, run three ways on one device: over resident
/// weights (the reference), over the paged layers' placeholders, and again over the SAME
/// placeholder bindings after both promotions.
///
/// The observables, precisely:
/// - the session survives the first promotion and is gone after the last: `moe_paged()` is
///   true then false, `moe_pager_totals()` `Some` then `None`;
/// - `decode_replay_ready` is false while any layer is paged, and true only after the last
///   promotion — which is the whole point: the replay path comes back;
/// - `decode_replay_ready` drops the recording the resident leg left behind (stamped with the
///   pre-promotion alias revision), and the first promoted execute records a tape stamped
///   with the live revision, which the second execute replays;
/// - both promoted layers' outputs equal the all-resident run bit for bit — the alias resolves
///   the resident bank, so anything else is the promoted bytes not being read;
/// - a further promotion (a stray safe-point call) is a no-op, not an error.
///
/// The paged leg itself is held to the resident reference within the op test's tolerance
/// (3e-3), which is what says the two legs compute the same layers.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn promoting_every_paged_layer_drops_the_pager_and_restores_decode_replay() {
    use crate::pager::{
        buffer_identity, ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role,
    };
    use std::sync::Arc;

    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    // Distinct per-expert router rows, so the top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Two layers, each with its own gate/up/down bank.
    let layer_banks = |seed: f32| {
        (
            (0..n_expert * nff * ne)
                .map(|i| f(i, seed))
                .collect::<Vec<_>>(),
            (0..n_expert * nff * ne)
                .map(|i| f(i, seed + 0.006))
                .collect::<Vec<_>>(),
            (0..n_expert * ne * nff)
                .map(|i| f(i, seed + 0.012))
                .collect::<Vec<_>>(),
        )
    };
    let (g0, u0, d0) = layer_banks(0.017);
    let (g1, u1, d1) = layer_banks(0.021);
    let (rq, gq0, uq0, dq0) = (q8_0(&router), q8_0(&g0), q8_0(&u0), q8_0(&d0));
    let (gq1, uq1, dq1) = (q8_0(&g1), q8_0(&u1), q8_0(&d1));
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) + 0.05).collect();

    // One graph, built once: only the buffers bound to its weights change between the runs.
    // The rope + attention pair makes it a replay-eligible decode; the two MoeFfn layers are
    // the paged expert banks under test.
    let (rows, nh, nkv, hd) = (1usize, 2usize, 1usize, 128usize);
    const KVROWS: usize = 4;
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let qx = g.input(f32d(nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![KVROWS * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![KVROWS * nkv * hd], DType::F16));
    let qa = g.internal(f32d(nh * hd));
    let ao = g.output(f32d(nh * hd));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let (g0i, u0i, d0i) = (
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0)),
    );
    let (g1i, u1i, d1i) = (
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0)),
        g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0)),
    );
    let (y0i, y1i) = (
        g.output(TensorDesc::new(vec![rows, ne], DType::F32)),
        g.output(TensorDesc::new(vec![rows, ne], DType::F32)),
    );
    g.push(Op::QkNormRope {
        x: qx,
        weight: qw,
        positions: pos,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
    });
    for (dst, (gate_exps, up_exps, down_exps)) in [(y0i, (g0i, u0i, d0i)), (y1i, (g1i, u1i, d1i))] {
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps,
            up_exps,
            down_exps,
            down_scale: None,
            fused_gate_up: false,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
    }
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst: ao,
        rows: 1,
        kv_len: 1,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let plan = be_.compile(&g).unwrap();
    let vk_plan = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        vk_plan.eligible,
        "the graph must take the record-once replay path"
    );

    // ── The buffers every leg binds ────────────────────────────────────────────────────────
    let mk = |bytes: &[u8]| {
        let b = be_.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let (rb, g0b, u0b, d0b) = (mk(&rq), mk(&gq0), mk(&uq0), mk(&dq0));
    let (g1b, u1b, d1b) = (mk(&gq1), mk(&uq1), mk(&dq1));
    let xb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let qx_data: Vec<f32> = (0..nh * hd).map(|i| f(i, 0.13) - 0.2).collect();
    let qxb = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    be_.upload(qxb.as_ref(), bytemuck::cast_slice(&qx_data))
        .unwrap();
    let qwb = mk(bytemuck::cast_slice(&qx_data[..hd]));
    let pb = be_.alloc(4, BufferUsage::Staging).unwrap();
    be_.upload(pb.as_ref(), bytemuck::cast_slice(&[0i32]))
        .unwrap();
    let f16s = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let kv_data: Vec<f32> = (0..KVROWS * nkv * hd).map(|i| f(i, 0.19)).collect();
    let vv_data: Vec<f32> = (0..KVROWS * nkv * hd).map(|i| f(i, 0.23)).collect();
    let kb = be_.alloc(kv_data.len() * 2, BufferUsage::KvCache).unwrap();
    be_.upload(kb.as_ref(), &f16s(&kv_data)).unwrap();
    let vb = be_.alloc(vv_data.len() * 2, BufferUsage::KvCache).unwrap();
    be_.upload(vb.as_ref(), &f16s(&vv_data)).unwrap();
    let aob = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let y0b = be_.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
    let y1b = be_.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();

    // A stable set of buffers everything binds: the promoted leg's two executes bind the SAME
    // ones, so the second execute replays the first's recording (a recording freezes buffer
    // identities, not the `Bindings` object).
    let read = |b: &dyn Buffer| {
        let mut y = vec![0f32; rows * ne];
        be_.download(b, bytemuck::cast_slice_mut(&mut y)).unwrap();
        y
    };
    let run = |w: [&dyn Buffer; 6]| -> (Vec<f32>, Vec<f32>) {
        let mut b = Bindings::new();
        b.bind(xi, xb.as_ref())
            .bind(qx, qxb.as_ref())
            .bind(qw, qwb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(kc, kb.as_ref())
            .bind(vc, vb.as_ref())
            .bind(ri, rb.as_ref())
            .bind(g0i, w[0])
            .bind(u0i, w[1])
            .bind(d0i, w[2])
            .bind(g1i, w[3])
            .bind(u1i, w[4])
            .bind(d1i, w[5])
            .bind(y0i, y0b.as_ref())
            .bind(y1i, y1b.as_ref())
            .bind(ao, aob.as_ref());
        be_.execute(plan.as_ref(), &b).unwrap();
        (read(y0b.as_ref()), read(y1b.as_ref()))
    };
    let max_err = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    };
    let first_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .position(|(a, b)| a.to_bits() != b.to_bits())
    };

    // ── The reference: the same layers over resident weights ──────────────────────────────
    let (want0, want1) = run([
        g0b.as_ref(),
        u0b.as_ref(),
        d0b.as_ref(),
        g1b.as_ref(),
        u1b.as_ref(),
        d1b.as_ref(),
    ]);
    assert!(want0.iter().chain(&want1).all(|v| v.is_finite()));

    // ── Paged: two layers of three roles, two slots per pool so a token's misses evict ────
    let spec = |role, bytes: usize| MoePoolSpec {
        role,
        slot_bytes: bytes / n_expert,
        n_slots: 2,
        host: None,
    };
    be_.init_moe_pager(MoePagerLayout {
        n_blocks: 2 * n_expert,
        pools: vec![
            spec(Role::Gate, gq0.len()),
            spec(Role::Up, uq0.len()),
            spec(Role::Down, dq0.len()),
        ],
        ring_bytes: 0,
    })
    .unwrap();
    let mut placeholders: Vec<Box<dyn Buffer>> = Vec::with_capacity(6);
    let mut ids: Vec<usize> = Vec::with_capacity(6);
    let banks: [(&[u8], Role, u32); 6] = [
        (gq0.as_slice(), Role::Gate, 0),
        (uq0.as_slice(), Role::Up, 0),
        (dq0.as_slice(), Role::Down, 0),
        (gq1.as_slice(), Role::Gate, 1),
        (uq1.as_slice(), Role::Up, 1),
        (dq1.as_slice(), Role::Down, 1),
    ];
    for (bank, role, layer) in banks {
        let placeholder = be_.alloc_uninit(4, BufferUsage::Weights).unwrap();
        let id = buffer_identity(placeholder.as_ref());
        be_.register_paged_expert(
            role,
            id,
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(bank.to_vec())),
                stride_bytes: bank.len() / n_expert,
                layer_base: layer * n_expert as u32,
            },
            n_expert,
        )
        .unwrap();
        ids.push(id);
        placeholders.push(placeholder);
    }
    let pw: [&dyn Buffer; 6] = [
        placeholders[0].as_ref(),
        placeholders[1].as_ref(),
        placeholders[2].as_ref(),
        placeholders[3].as_ref(),
        placeholders[4].as_ref(),
        placeholders[5].as_ref(),
    ];

    let (paged0, paged1) = run(pw);
    let e0 = max_err(&paged0, &want0);
    let e1 = max_err(&paged1, &want1);
    assert!(
        e0 < 3e-3 && e1 < 3e-3,
        "the paged leg does not compute the resident layers: max |diff| = {e0} / {e1}"
    );
    assert!(
        be_.moe_pager_totals().is_some_and(|(s, _)| s.misses > 0),
        "the paged run never missed — it did not page"
    );
    {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("a paged model");
        assert_eq!(sess.layer_sources(&ids[..3]).len(), 3);
        assert_eq!(sess.layer_sources(&ids[3..]).len(), 3);
    }
    assert!(be_.moe_paged());
    assert!(
        !decode_replay_ready(&be_, plan.as_ref()),
        "a still-paged model reported decode replay ready"
    );

    // ── Promote the first layer: the session must survive while a layer is still paged ────
    be_.promote_moe_layer(&ids[..3]).unwrap();
    assert!(
        be_.moe_paged(),
        "the pager session went away with a layer still paged"
    );
    assert!(
        be_.moe_pager_totals().is_some(),
        "the pager session survived but stopped reporting"
    );
    assert!(
        !decode_replay_ready(&be_, plan.as_ref()),
        "a partly promoted model reported decode replay ready"
    );
    {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("a paged model");
        assert!(
            sess.layer_sources(&ids[..3]).is_empty(),
            "the promoted layer is still registered with the pager"
        );
        assert_eq!(
            sess.layer_sources(&ids[3..]).len(),
            3,
            "the second layer left the pager before its promotion"
        );
    }

    // ── Promote the last layer: the session has nothing left to serve and drops ───────────
    be_.promote_moe_layer(&ids[3..]).unwrap();
    assert!(
        !be_.moe_paged(),
        "the pager session was not dropped after the last paged layer"
    );
    assert!(
        be_.moe_pager_totals().is_none(),
        "the dropped session still reports counters"
    );
    assert!(
        be_.paged_moe_layers().is_empty(),
        "a layer still reports as paged after the session dropped"
    );
    // The resident leg's recording was stamped with the pre-promotion revision, so the
    // readiness check drops it and answers "the next execute will record": replay is back.
    assert!(
        decode_replay_ready(&be_, plan.as_ref()),
        "decode replay did not return after every layer was promoted"
    );
    assert!(
        vk_plan.replay.lock().unwrap().is_none(),
        "the pre-promotion recording survived the revision check"
    );

    // ── The promoted run: recorded once at the live revision, then replayed ──────────────
    let _ = run(pw);
    {
        let recorded = vk_plan.replay.lock().unwrap();
        let replay = recorded
            .as_ref()
            .expect("the promoted execute did not record a decode replay");
        assert_eq!(
            replay.aliases_rev,
            be_.weight_aliases().revision(),
            "the recording is not stamped with the live alias revision"
        );
    }
    // The same buffers bound again: `bindings_unchanged` holds, so this is the replay.
    let (got0, got1) = run(pw);
    let (d0, d1) = (first_diff(&got0, &want0), first_diff(&got1, &want1));
    assert_eq!(
        (d0, d1),
        (None, None),
        "the replayed promoted layers do not reproduce the resident run bit for bit"
    );

    // A promotion after the drop is a no-op, not an error: a stray safe-point call must not
    // resurrect the pager or disturb the replay.
    be_.promote_moe_layer(&ids).unwrap();
    assert!(!be_.moe_paged(), "a stray promotion re-installed the pager");
    let _ = run(pw);
}

/// A staged expert miss records its ring→arena copy into the ambient segment. When a later
/// failure discards that segment, the copy never runs, so the expert must be a miss again on
/// the next staging — a hit would serve the slot's previous contents as its weights. Ring
/// bytes consumed are the observable: a miss stages a full slot, a hit stages nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn discarded_segment_forgets_staged_expert() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (slot_bytes, n_expert, buf_id) = (256usize, 2usize, 1usize);
    be_.init_moe_pager(crate::pager::MoePagerLayout {
        n_blocks: n_expert,
        pools: vec![crate::pager::MoePoolSpec {
            role: crate::pager::Role::Gate,
            slot_bytes,
            n_slots: 1,
            host: None,
        }],
        ring_bytes: 0,
    })
    .unwrap();
    let bank: Vec<u8> = (0..n_expert * slot_bytes).map(|i| i as u8).collect();
    be_.register_paged_expert(
        crate::pager::Role::Gate,
        buf_id,
        crate::pager::ExpertSource {
            bytes: crate::pager::ExpertBytes::Mmap(std::sync::Arc::new(bank)),
            stride_bytes: slot_bytes,
            layer_base: 0,
        },
        n_expert,
    )
    .unwrap();
    // Ring bytes `stage_role` consumes staging expert 0 into `rec`.
    let stage = |rec: &Recorder<'_>| -> usize {
        let mut guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_mut().unwrap();
        sess.begin_batch(buf_id).unwrap();
        let mut cursor = 0usize;
        assert_eq!(
            sess.stage_role(rec, 0, &mut cursor, buf_id, &[0], false)
                .unwrap(),
            1
        );
        cursor
    };
    let rec = be_.recorder().unwrap();
    assert_eq!(stage(&rec), slot_bytes, "first staging must be a miss");
    discard_segment(&be_, rec).unwrap();
    let rec = be_.recorder().unwrap();
    assert_eq!(
        stage(&rec),
        slot_bytes,
        "expert staged into a discarded segment was still treated as resident"
    );
    rec.finish().unwrap();
}

/// Expert parallelism (`crate::ep::ExpertParallelBackend`): a 2-device EXPERT split of the SAME
/// tiny qwen3moe-shaped `MoeFfn` as `moe_ffn_graph_matches_host` must match BOTH the host
/// reference AND the 1-device (world=1) EP run — token/logit-identical to reduction-order
/// tolerance. This is the correctness proof for the EP mechanism (per-band expert compute + the
/// `moe_ep_band_remap` local-id rewrite + the P2P/all-reduce combine) that runs on TINY synthetic
/// experts, so it exercises the whole 2-device path WITHOUT the memory pressure of a real 30B MoE
/// on this box's weak iGPU (which device-losts on the amdgpu submission-memory limit replicating a
/// 30B model — a hardware limit, not an EP-logic one; see `expert_parallel_matches_single_device`
/// in infr-llama for the full-model integration test). Covers rows=1/4 (the small-m id-GEMV
/// expert path) AND rows=16 (the batched dp4a `matmul_mmq_experts` path — its `n_expert_local`
/// bucket dims + bucket-0 drop of out-of-band assignments). `n_expert=4`, world=2 → 2 experts on
/// each device.
#[test]
#[ignore = "requires TWO Vulkan GPUs: run with --include-ignored on a multi-GPU box"]
fn ep_matches_single_device_synthetic() {
    let Some(devs) = crate::test_gpus() else {
        return; // no Vulkan — self-skip
    };
    if devs.len() < 2 {
        eprintln!("skip: ep_matches_single_device_synthetic needs >=2 Vulkan devices");
        return;
    }
    let (d0, d1) = (devs[0].index, devs[1].index);
    // ne=256 so rows=16 exercises the batched dp4a `matmul_mmq_experts` path (it needs the wider
    // GEMM shape — the tiny ne=32 of `moe_ffn_graph_matches_host` only ever hits the small-m
    // id-GEMV path); rows=1/4 stay on the small-m path. n_expert=4, world=2 → 2 experts/device.
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    // Distinct per-expert router rows so top-k selection is unambiguous (the two devices must
    // agree bit-for-bit on which experts each token routes to — the whole EP premise).
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());

    // Run the tiny MoE through an ExpertParallelBackend over `devices` (world=1 = the identity
    // reference; world=2 = the real expert split). Weights: gate/up/down SHARDED by expert
    // across the ranks, router/x REPLICATED; the MoE `dst` is an internal `sub` (all-reduced),
    // copied to the graph output. Returns the downloaded output.
    let run_ep = |devices: &[usize], x: &[f32], rows: usize| -> Vec<f32> {
        let world = devices.len();
        let mut backends = Vec::with_capacity(world);
        for &idx in devices {
            backends.push(VulkanBackend::new_on(idx).expect("vulkan new_on"));
        }
        let ep =
            crate::ep::ExpertParallelBackend::new(backends, n_expert, true).expect("ep backend");
        // Shard a stacked expert bank by expert across the ranks (contiguous per-expert slices).
        let shard = |full: &[u8]| -> Box<dyn crate::Buffer> {
            let stride = full.len() / n_expert;
            let nl = n_expert / world;
            let bufs: Vec<Box<dyn crate::Buffer>> = (0..world)
                .map(|r| {
                    let slice = &full[r * nl * stride..(r + 1) * nl * stride];
                    let b = ep
                        .rank(r)
                        .alloc_uninit(slice.len(), BufferUsage::Weights)
                        .unwrap();
                    ep.rank(r).upload(b.as_ref(), slice).unwrap();
                    b
                })
                .collect();
            crate::ep::EpBuffer::shard(bufs)
        };
        // Replicate a buffer (same bytes on every rank) through the EP backend's alloc.
        let repl = |bytes: &[u8], usage| {
            let b = ep.alloc(bytes.len(), usage).unwrap();
            ep.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let sub = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: sub,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None, // set per-rank by the EP lowering
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        g.push(Op::Copy {
            src: sub,
            src_off: 0,
            dst: yi,
            dst_off: 0,
            n: (rows * ne) as u32,
        });
        let xb = repl(bytemuck::cast_slice(x), BufferUsage::Activations);
        let rb = repl(&rq, BufferUsage::Weights);
        let gb = shard(&gq);
        let ub = shard(&uq);
        let db = shard(&dq);
        let yb = ep.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = ep.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        ep.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        ep.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        got
    };

    for &rows in &[1usize, 4usize, 16usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        // Host reference (same as moe_ffn_graph_matches_host): full-expert weighted top-k sum.
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                        silu(g) * u
                    })
                    .collect();
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
                }
            }
        }

        let got1 = run_ep(&[d0], &x, rows); // world=1: single-device (identity band, no reduce)
        let got2 = run_ep(&[d0, d1], &x, rows); // world=2: real 2-device expert split
                                                // THE EP correctness bar: the 2-device expert split reproduces the single-device MoE
                                                // (same runner path; world=1 is the identity lowering). Holds for BOTH the small-m
                                                // id-GEMV path (rows=1/4) and the batched dp4a path (rows=16), so it validates the
                                                // per-band compute + `moe_ep_band_remap` local-id rewrite + the P2P/all-reduce combine
                                                // on both. Reduction-order tolerance (the cross-rank sum reassociates the weighted
                                                // accumulate).
        for i in 0..rows * ne {
            assert!(
                (got2[i] - got1[i]).abs() < 3e-3,
                "ep world=2 (expert split across two GPUs) diverged from world=1 (single-device) \
                 rows={rows} at {i}: 2-dev {} vs 1-dev {} — the band remap / expert shard / \
                 all-reduce is not reproducing the single-device weighted expert sum",
                got2[i],
                got1[i]
            );
        }
        // For the small-m id-GEMV path (rows <= moe_small_m_threshold()) the underlying expert
        // math is bit-accurate to the host reference too, so pin the ACTUAL values — not just
        // self-consistency. (The batched dp4a path's Q8_0 gate/up carries its own quant slack vs
        // this exact-arithmetic host reference — a property of that kernel, orthogonal to EP,
        // which single-vs-single above already isolates; the batched EP correctness is the
        // world-2-vs-world-1 identity asserted for all rows above.)
        if rows <= 8 {
            for i in 0..rows * ne {
                assert!(
                    (got1[i] - want[i]).abs() < 3e-3,
                    "ep small-m mismatch vs host rows={rows} at {i}: got {} want {}",
                    got1[i],
                    want[i]
                );
            }
        }
        eprintln!(
            "[ep-synth] rows={rows}: 2-device expert split matches single-device \
             (max |Δ| 2dev-vs-1dev={:.2e})",
            (0..rows * ne)
                .map(|i| (got2[i] - got1[i]).abs())
                .fold(0f32, f32::max)
        );
    }
    assert_ne!(
        devs[0].name, devs[1].name,
        "the two devices must be distinct physical GPUs"
    );
}

/// The dual dense ∥ MoE FFN's shape (gemma4 MoE): a dense branch written BEFORE the MoeFfn and
/// summed with its output AFTER it. Expert parallelism cuts the graph right after each MoeFfn
/// and runs each side as its own plan, so the dense branch would read back as zero scratch on
/// the far side — a wrong sum with no error. A 1-device world reproduces the cut; the lowering
/// must refuse the graph by name rather than run it. A graph whose MoE output alone crosses the
/// cut still runs, and matches the plain single-device result.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn ep_refuses_scratch_live_across_the_moe_cut() {
    let (ne, n_expert, n_used, nff, rows) = (32usize, 4usize, 2usize, 32usize, 2usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let bank = |s: f32| {
        q8_0(
            &(0..n_expert * nff * ne)
                .map(|i| f(i, s))
                .collect::<Vec<_>>(),
        )
    };
    let (rq, gq, uq, dq) = (q8_0(&router), bank(0.017), bank(0.023), bank(0.029));
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
    // y = moe(x) + (dense ? 2x : 0); `dense` adds the branch that crosses the cut as scratch.
    let graph = |dense: bool| {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let d_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let moe_out = g.internal(TensorDesc::new(vec![rows, ne], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::Scale {
            x: xi,
            dst: d_out,
            s: if dense { 2.0 } else { 0.0 },
            n: (rows * ne) as u32,
        });
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: moe_out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        if dense {
            g.push(Op::Add {
                a: d_out,
                b: moe_out,
                dst: yi,
                n: (rows * ne) as u32,
            });
        } else {
            g.push(Op::Copy {
                src: moe_out,
                src_off: 0,
                dst: yi,
                dst_off: 0,
                n: (rows * ne) as u32,
            });
        }
        (g, [xi, ri, gi, ui, di, yi])
    };
    // Run `g` on `be` with the same weights; the EP world shards the banks (one band here).
    let run = |be: &dyn Backend,
               ep: Option<&crate::ep::ExpertParallelBackend>,
               g: &Graph,
               ids: [TensorId; 6]| {
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let bank = |bytes: &[u8]| -> Box<dyn Buffer> {
            if let Some(ep) = ep {
                let b = ep
                    .rank(0)
                    .alloc_uninit(bytes.len(), BufferUsage::Weights)
                    .unwrap();
                ep.rank(0).upload(b.as_ref(), bytes).unwrap();
                crate::ep::EpBuffer::shard(vec![b])
            } else {
                up(bytes, BufferUsage::Weights)
            }
        };
        let bufs = [
            up(bytemuck::cast_slice(&x), BufferUsage::Activations),
            up(&rq, BufferUsage::Weights),
            bank(&gq),
            bank(&uq),
            bank(&dq),
            be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap(),
        ];
        let plan = be.compile(g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in ids.iter().zip(&bufs) {
            bind.bind(*t, b.as_ref());
        }
        be.execute(plan.as_ref(), &bind).map(|()| {
            let mut y = vec![0f32; rows * ne];
            be.download(bufs[5].as_ref(), bytemuck::cast_slice_mut(&mut y))
                .unwrap();
            y
        })
    };
    let Some(single) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let ep = crate::ep::ExpertParallelBackend::new(
        vec![VulkanBackend::new().expect("vulkan")],
        n_expert,
        false,
    )
    .expect("1-device EP world");

    let (g, ids) = graph(true);
    match run(&ep, Some(&ep), &g, ids) {
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("INFR_EXPERT_PARALLEL: op 2 (Add) reads scratch tensor"),
                "{msg}"
            );
        }
        Ok(got) => {
            let want = run(&single, None, &g, ids).expect("single-device run");
            let drift = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            panic!(
                "EP ran a graph whose dense branch crosses its MoE cut as scratch; max |EP - \
                 single-device| = {drift}"
            );
        }
    }

    let (g, ids) = graph(false);
    let got = run(&ep, Some(&ep), &g, ids).expect("only the MoE output crosses the cut");
    let want = run(&single, None, &g, ids).expect("single-device run");
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(
            (a - b).abs() < 1e-5,
            "EP world=1 vs single at {i}: {a} vs {b}"
        );
    }
}

/// diffusion-gemma's `MoeFfn` shape: a SEPARATE `router_x` (not `x`), a FUSED `gate_up_exps`
/// tensor (gate rows first, up rows second per expert), and a per-expert `down_scale`. Same
/// host-reference-vs-seam structure as `moe_ffn_graph_matches_host`, extended for the three
/// new fields (see `docs/models/diffusion-gemma.md` and the `Op::MoeFfn` doc comment).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_fused_scaled_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5; // deterministic weight/act filler
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) + 0.05).collect();
    // A DIFFERENT router input row — if the seam mistakenly routed on `x`, the top-k pick
    // (and hence the whole output) would diverge from this host reference.
    let rx: Vec<f32> = (0..ne).map(|i| f(i, 0.19) - 0.03).collect();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q8_0(&gate_up), q8_0(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q8(&guq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
    // router logits over rx (NOT x) → softmax over all experts
    let logits: Vec<f32> = (0..n_expert)
        .map(|e| dot(&rd[e * ne..(e + 1) * ne], &rx))
        .collect();
    let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
    let psum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= psum);
    let mut idx: Vec<usize> = (0..n_expert).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    idx.truncate(n_used);
    let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
    let mut want = vec![0f32; ne];
    for &e in &idx {
        let gus = e * 2 * nff * ne;
        let ds = e * ne * nff;
        let actv: Vec<f32> = (0..nff)
            .map(|j| {
                let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &x);
                let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &x);
                silu(g) * u
            })
            .collect();
        let w_e = probs[e] / wsum * scale * down_scale[e];
        for (i, wi) in want.iter_mut().enumerate() {
            *wi += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
        }
    }
    // graph
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let rxi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q8_0));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: rxi,
        router: ri,
        gate_exps: gui,
        up_exps: gui, // fused: same handle, never read
        down_exps: di,
        down_scale: Some(dsi),
        fused_gate_up: true,
        dst: yi,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let mk = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
    let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
    let rb = mk(&rq, BufferUsage::Weights);
    let gub = mk(&guq, BufferUsage::Weights);
    let db = mk(&dq, BufferUsage::Weights);
    let dsb = mk(bytemuck::cast_slice(&down_scale), BufferUsage::Weights);
    let yb = be_.alloc(ne * 4, BufferUsage::Activations).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(rxi, rxb.as_ref());
    bind.bind(ri, rb.as_ref());
    bind.bind(gui, gub.as_ref());
    bind.bind(di, db.as_ref());
    bind.bind(dsi, dsb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..ne {
        assert!(
            (got[i] - want[i]).abs() < 3e-3,
            "moe_ffn (fused+scaled) mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// llama4's exact routing shape on the SMALL-m path: sigmoid gating, NO top-k renorm, top-1
/// (n_used=1), and weight-before-FFN (the routing weight scales the expert INPUT — folded
/// here into the gate/up GEMV outputs via `moe_weight_scale`, BEFORE the activation; see its
/// doc). Host reference mirrors the CPU `Op::MoeFfn` interpreter's llama4 arm bit-for-bit
/// (sigmoid prob, no renorm, weight applied to gate/up pre-activation, not re-applied at the
/// output). Runs rows=1 (decode) and rows=4 (small prefill chunk) — both
/// ≤ `moe_small_m_threshold()`, so this exercises ONLY the small-m fast path; the batched-path
/// counterpart is `moe_ffn_llama4_batched_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_llama4_small_m_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 1usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 4usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            // top-1 by raw logit — sigmoid is monotone, so this matches top-1-by-sigmoid-prob.
            let e = (0..n_expert)
                .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
                .unwrap();
            let w = sigmoid(logits[e]) * scale; // no renorm: raw prob × scale
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                    // weight-before: w scales gate/up BEFORE the activation.
                    silu(w * g) * (w * u)
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] = dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Sigmoid,
            norm_w: false,
            weight_before: true,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 3e-3,
                "llama4 small-m moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// llama4's exact routing shape on the BATCHED path (large `rows`, id-native mmq experts):
/// sigmoid gating, no renorm, top-1, weight-before-FFN. Twin of
/// `moe_ffn_llama4_small_m_matches_host` — same math, but exercises the packed
/// bucket-scatter → `moe_weight_scale` (post-GEMM, pre-activation) →
/// `moe_scatter_reduce(prescaled)` sequence the batched path uses instead of the small-m
/// path's per-slot GEMV + `moe_accumulate(prescaled)`. No shipped llama4 GGUF reaches this
/// path today (Scout's Q2_K expert banks have no dp4a-mmq kernel — see the `llama4` arch
/// note), but a future non-codebook-quant llama4 checkpoint would.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_llama4_batched_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 1usize, 256usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x amplitude — see `moe_ffn_batched_split_q5k_down_matches_host`'s rationale (256-term
    // dots need damping to stay in the int8-activation-quant's well-conditioned range).
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q8(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let e = (0..n_expert)
                .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
                .unwrap();
            let w = sigmoid(logits[e]) * scale;
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            // The batched path reads int8-quantized activations (quant_q8_gather for gate/up,
            // quant_q8 for the down input) — round-trip both so the reference matches.
            let xrq = deq_q8(&q8_0(xr));
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                    silu(w * g) * (w * u)
                })
                .collect();
            let actvq = deq_q8(&q8_0(&actv));
            for i in 0..ne {
                want[t * ne + i] = dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Sigmoid,
            norm_w: false,
            weight_before: true,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "llama4 batched moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

// ---- Q5_K helpers (block=256: Q4_K's f16 d + f16 dmin + 12-byte packed 6-bit scale/min plus
// a 32-byte qh high-bit plane + 128 nibbles = 176 bytes) — mirrors `native_gemm_mmq_q5k`'s
// decode exactly (qh bit `sub` of byte `l` supplies quant bit 4), so the batched split-gate
// isolation test below can synthesize a real Q5_K down bank and have the host reference
// dequant the SAME rounded values the GPU shader reads. Same internal-round-trip-only caveat
// as the Q4_K helpers above.
fn q5k(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 176);
    for blk in x.chunks(256) {
        let mut sc = [0u32; 8];
        let mut mn = [0u32; 8];
        let mut sub_lo = [0f32; 8]; // per-sub-block min
        let mut sub_sc = [0f32; 8]; // per-sub-block (max-min)/31
        for (j, sub) in blk.chunks(32).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            sub_lo[j] = lo;
            sub_sc[j] = ((hi - lo) / 31.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 63.0;
        let dmin = sub_lo
            .iter()
            .cloned()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-8)
            / 63.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let idmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        for j in 0..8 {
            sc[j] = ((sub_sc[j] * id).round() as i32).clamp(0, 63) as u32;
            mn[j] = ((sub_lo[j].abs() * idmin).round() as i32).clamp(0, 63) as u32;
        }
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
        // Pack the 8 (sc,mn) pairs into 12 bytes (get_scale_min_k4 convention).
        let mut scales = [0u8; 12];
        for k in 0..4 {
            scales[k] = (sc[k] & 0x3F) as u8 | (((sc[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[4 + k] = (mn[k] & 0x3F) as u8 | (((mn[4 + k] >> 4) & 0x3) as u8) << 6;
            scales[8 + k] = (sc[4 + k] & 0xF) as u8 | (((mn[4 + k] & 0xF) as u8) << 4);
        }
        out.extend_from_slice(&scales);
        // Quantize to 5 bits against the recovered (d*sc, dmin*mn); low nibble → qs (sub_even
        // low, sub_odd high per 32-byte pair-region), bit 4 → qh bit `sub`.
        let mut q = [[0u8; 32]; 8];
        for j in 0..8 {
            let scale = d * sc[j] as f32;
            let min = dmin * mn[j] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (l, &v) in blk[j * 32..j * 32 + 32].iter().enumerate() {
                q[j][l] = (((v - min) * iscale).round() as i32).clamp(0, 31) as u8;
            }
        }
        let mut qh = [0u8; 32];
        for (j, qj) in q.iter().enumerate() {
            for (l, &qv) in qj.iter().enumerate() {
                qh[l] |= ((qv >> 4) & 1) << j;
            }
        }
        out.extend_from_slice(&qh);
        let mut qs = [0u8; 128];
        for pair in 0..4 {
            let (lo, hi) = (&q[2 * pair], &q[2 * pair + 1]);
            for l in 0..32 {
                qs[pair * 32 + l] = (lo[l] & 0xF) | ((hi[l] & 0xF) << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_q5k(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 176 * 256);
    for blk in bytes.chunks(176) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        for j in 0..8u32 {
            let (sc, mn) = if j < 4 {
                (
                    (scales[j as usize] & 0x3F) as u32,
                    (scales[j as usize + 4] & 0x3F) as u32,
                )
            } else {
                let i2 = j as usize - 4;
                (
                    (scales[j as usize + 4] as u32 & 0xF) | (((scales[i2] as u32) >> 6) << 4),
                    (scales[j as usize + 4] as u32 >> 4) | (((scales[i2 + 4] as u32) >> 6) << 4),
                )
            };
            let scale = d * sc as f32;
            let min = dmin * mn as f32;
            let pair = (j / 2) as usize;
            let lo = (j % 2) == 0;
            for l in 0..32 {
                let byte = qs[pair * 32 + l];
                let nib = if lo { byte & 0xF } else { byte >> 4 };
                let hb = (qh[l] >> j) & 1;
                out.push(scale * (nib | (hb << 4)) as f32 - min);
            }
        }
    }
    out
}

// ---- Q5_1 helpers (block=32: f16 d + f16 m + 4-byte qh + 16-byte qs) — mirrors
// `native_gemm_mmq_q5_1`'s decode exactly: min-carrying like Q4_K/Q5_K (`w = d*q + m`, PLUS
// convention, not Q5_K's stored-negated minus) but with NO superblock sub-scale — one d/m pair
// per 32-element block, ggml's legacy Q4_1-family layout (gemma-4-26B-A4B-it-GGUF's shipped
// MoE down-projection format). Same internal-round-trip-only caveat as the Q4_K/Q5_K helpers.
fn q5_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 24);
    for blk in x.chunks(32) {
        let lo = blk.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = blk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let d = ((hi - lo) / 31.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(lo).to_le_bytes());
        let q: Vec<u8> = blk
            .iter()
            .map(|&v| (((v - lo) * id).round() as i32).clamp(0, 31) as u8)
            .collect();
        let mut qh = 0u32;
        for (l, &qv) in q.iter().enumerate() {
            qh |= ((qv as u32 >> 4) & 1) << l;
        }
        out.extend_from_slice(&qh.to_le_bytes());
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_q5_1(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 24 * 32);
    for blk in bytes.chunks(24) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
        let qs = &blk[8..24];
        let mut code = [0u8; 32];
        for j in 0..16 {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = (qh >> (j + 12)) & 0x10;
            code[j] = ((qs[j] as u32 & 0xF) | xh0) as u8;
            code[j + 16] = ((qs[j] as u32 >> 4) | xh1) as u8;
        }
        out.extend(code.iter().map(|&c| d * c as f32 + m));
    }
    out
}

// ---- Q4_0 helpers (block=18: f16 d + 16-byte qs) — mirrors `native_gemm_mmq_q4_0`'s decode
// exactly: symmetric (no min, no highbit) `w = d*(q4-8)`, q4 stored as a plain nibble (unlike
// Q5_0 there is no `qh` 5th-bit field). Same internal-round-trip-only caveat as the other
// quant helpers here (self-consistent test-data encoder, not a bit-exact ggml quantizer).
fn q4_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for blk in x.chunks(32) {
        let amax = blk.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
        let d = (amax / 7.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let q: Vec<u8> = blk
            .iter()
            .map(|&v| ((v * id).round() as i32 + 8).clamp(0, 15) as u8)
            .collect();
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_q4_0(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 18 * 32);
    for blk in bytes.chunks(18) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let mut code = [0u8; 32];
        for j in 0..16 {
            code[j] = qs[j] & 0xF;
            code[j + 16] = qs[j] >> 4;
        }
        out.extend(code.iter().map(|&c| d * (c as f32 - 8.0)));
    }
    out
}

// ---- Q4_1 helpers (block=20: f16 d + f16 m + 16-byte qs) — mirrors `native_gemm_mmq_q4_1`'s
// decode exactly: min-carrying like Q5_1 (`w = d*q4 + m`, PLUS convention), no highbit field.
fn q4_1(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 20);
    for blk in x.chunks(32) {
        let lo = blk.iter().cloned().fold(f32::INFINITY, f32::min);
        let hi = blk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let d = ((hi - lo) / 15.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(lo).to_le_bytes());
        let q: Vec<u8> = blk
            .iter()
            .map(|&v| (((v - lo) * id).round() as i32).clamp(0, 15) as u8)
            .collect();
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_q4_1(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 20 * 32);
    for blk in bytes.chunks(20) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let qs = &blk[4..20];
        let mut code = [0u8; 32];
        for j in 0..16 {
            code[j] = qs[j] & 0xF;
            code[j + 16] = qs[j] >> 4;
        }
        out.extend(code.iter().map(|&c| d * c as f32 + m));
    }
    out
}

/// IQ4_NL/IQ4_XS's 16-entry signed codebook (ggml-common.h `kvalues_iq4nl`) — same table the
/// GPU shaders' `kv_iq4nl` uses, duplicated here for the host reference/test-data encoder.
const KVALUES_IQ4NL_TEST: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
fn nearest_iq4nl(v: f32) -> u8 {
    let mut best = 0usize;
    let mut bd = f32::INFINITY;
    for (i, &k) in KVALUES_IQ4NL_TEST.iter().enumerate() {
        let dd = (v - k as f32).abs();
        if dd < bd {
            bd = dd;
            best = i;
        }
    }
    best as u8
}

// ---- IQ4_NL helpers (block=18: f16 d + 16-byte qs, SAME layout as Q4_0) — mirrors
// `native_gemm_mmq_iq4_nl`'s decode: codebook (not affine), symmetric — the looked-up table
// value IS the signed dp4a operand, no min/centering.
fn iq4_nl(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for blk in x.chunks(32) {
        let amax = blk.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
        let d = (amax / 113.0).max(1e-8);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let q: Vec<u8> = blk.iter().map(|&v| nearest_iq4nl(v * id)).collect();
        let mut qs = [0u8; 16];
        for l in 0..16 {
            qs[l] = (q[l] & 0xF) | ((q[l + 16] & 0xF) << 4);
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_iq4_nl(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 18 * 32);
    for blk in bytes.chunks(18) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let mut code = [0u8; 32];
        for j in 0..16 {
            code[j] = qs[j] & 0xF;
            code[j + 16] = qs[j] >> 4;
        }
        out.extend(
            code.iter()
                .map(|&c| d * KVALUES_IQ4NL_TEST[c as usize] as f32),
        );
    }
    out
}

// ---- IQ4_XS helpers (block=136: f16 d + u16 scales_h + u8 scales_l[4] + u8 qs[128], 8
// sub-blocks of 32 elements) — mirrors `native_gemm_mmq_iq4_xs`'s decode: codebook +
// Q4_K-shaped superblock, symmetric (`ls-32` is signed, no separate min).
fn iq4_xs(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 136);
    for blk in x.chunks(256) {
        let mut sub_amax = [0f32; 8];
        for (si, sub) in blk.chunks(32).enumerate() {
            sub_amax[si] = sub.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
        }
        let dmax = sub_amax.iter().cloned().fold(1e-8f32, f32::max);
        let d = dmax / 113.0 / 31.0; // covers the largest sub-block at ls-32==31
        let mut ls = [0u32; 8];
        let mut codes = [0u8; 256];
        for (si, sub) in blk.chunks(32).enumerate() {
            let target_dl = sub_amax[si] / 113.0;
            let ls_signed = (target_dl / d).round().clamp(-32.0, 31.0) as i32;
            ls[si] = (ls_signed + 32) as u32;
            let dl = d * ls_signed as f32;
            let idl = if dl.abs() > 1e-12 { 1.0 / dl } else { 0.0 };
            for (l, &v) in sub.iter().enumerate() {
                codes[si * 32 + l] = nearest_iq4nl(v * idl);
            }
        }
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let mut scales_h: u16 = 0;
        for (si, &l) in ls.iter().enumerate() {
            scales_h |= (((l >> 4) & 3) as u16) << (2 * si);
        }
        out.extend_from_slice(&scales_h.to_le_bytes());
        let mut scales_l = [0u8; 4];
        for si in 0..8 {
            scales_l[si / 2] |= ((ls[si] & 0xF) as u8) << (4 * (si % 2));
        }
        out.extend_from_slice(&scales_l);
        let mut qs = [0u8; 128];
        for si in 0..8 {
            for l in 0..16 {
                qs[si * 16 + l] =
                    (codes[si * 32 + l] & 0xF) | ((codes[si * 32 + l + 16] & 0xF) << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}
fn deq_iq4_xs(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 136 * 256);
    for blk in bytes.chunks(136) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let mut vals = [0f32; 256];
        for si in 0..8usize {
            let lo = ((scales_l[si / 2] >> (4 * (si % 2))) & 0xF) as u32;
            let hi = ((scales_h >> (2 * si)) & 3) as u32;
            let ls = lo | (hi << 4);
            let dl = d * (ls as i32 - 32) as f32;
            for l in 0..16 {
                let byte = qs[si * 16 + l];
                vals[si * 32 + l] = dl * KVALUES_IQ4NL_TEST[(byte & 0xF) as usize] as f32;
                vals[si * 32 + l + 16] = dl * KVALUES_IQ4NL_TEST[(byte >> 4) as usize] as f32;
            }
        }
        out.extend_from_slice(&vals);
    }
    out
}

// ---- Q2_K helpers (block=256: 16-byte scales[16] (low nibble=4-bit scale, high nibble=4-bit
// min) + 64-byte qs (2-bit codes) + f16 d + f16 dmin = 84 bytes) — mirrors
// `native_gemm_mmq_q2_k`'s decode exactly: min-carrying (like Q4_K/Q5_K, MINUS convention:
// `y = d*(sc&0xF)*q2 - dmin*(sc>>4)`) but with 16-element sub-block granularity (one whole
// byte per sub-block, no 6-bit packing) — Llama-4-Scout's shipped gate/up MoE format. The
// byte/shift mapping (`base(si) = 32*(si>>3) + 16*(si&1)`, `shift(si) = 2*((si&7)>>1)`) is
// ground-truthed against infr-gguf's dequant.rs Q2_K reference (and the shader's own doc).
// Same internal-round-trip-only caveat as the Q4_K/Q5_K helpers (this is a self-consistent
// encoder for test data, not a bit-exact ggml quantizer — only the DECODER must match the GPU
// shader exactly).
fn q2_k(x: &[f32]) -> Vec<u8> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let mut out = Vec::with_capacity(x.len() / 256 * 84);
    for blk in x.chunks(256) {
        let mut sub_lo = [0f32; 16];
        let mut sub_sc = [0f32; 16];
        for (si, sub) in blk.chunks(16).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            sub_lo[si] = lo;
            sub_sc[si] = ((hi - lo) / 3.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 15.0;
        let dmin = sub_lo
            .iter()
            .cloned()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-8)
            / 15.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let idmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        let mut scales = [0u8; 16];
        let mut sc = [0u32; 16];
        let mut mn = [0u32; 16];
        for si in 0..16 {
            sc[si] = ((sub_sc[si] * id).round() as i32).clamp(0, 15) as u32;
            mn[si] = ((sub_lo[si].abs() * idmin).round() as i32).clamp(0, 15) as u32;
            scales[si] = (sc[si] | (mn[si] << 4)) as u8;
        }
        out.extend_from_slice(&scales);
        let mut qs = [0u8; 64];
        for si in 0..16 {
            let scale = d * sc[si] as f32;
            let min = dmin * mn[si] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let b = base(si);
            let sh = shift(si);
            for l in 0..16 {
                let v = blk[si * 16 + l];
                let q = (((v - min) * iscale).round() as i32).clamp(0, 3) as u8;
                qs[b + l] |= q << sh;
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
    }
    out
}
fn deq_q2_k(bytes: &[u8]) -> Vec<f32> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let mut out = Vec::with_capacity(bytes.len() / 84 * 256);
    for blk in bytes.chunks(84) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = half::f16::from_le_bytes([blk[80], blk[81]]).to_f32();
        let dmin = half::f16::from_le_bytes([blk[82], blk[83]]).to_f32();
        for (si, &scb) in scales.iter().enumerate() {
            let scale = d * (scb & 0xF) as f32;
            let min = dmin * (scb >> 4) as f32;
            let b = base(si);
            let sh = shift(si);
            for l in 0..16 {
                let q = (qs[b + l] >> sh) & 3;
                out.push(scale * q as f32 - min);
            }
        }
    }
    out
}

// ---- Q3_K helpers (block=256: 32-byte hmask + 64-byte qs (2-bit) + 12-byte packed 6-bit
// scales + f16 d = 110 bytes) — mirrors `native_gemm_mmq_q3_k`'s decode exactly: SYMMETRIC (no
// min, unlike Q2_K/Q4_K/Q5_K), `y = d*(sc6-32)*(q3u-4)` with q3u = 2 low bits from `qs` OR'd
// with a high bit from `hmask` — Llama-4-Scout's shipped down-projection MoE format. Same
// byte/shift mapping as Q2_K for the low 2 bits; `hmask` bit position cycles
// `4*(si>>3) + ((si&7)>>1)` within byte `16*(si&1)+l`. Scale packing follows llama.cpp's
// 4-word bit-interleave (`sc3` in the shader); this encoder inverts it directly (no need for
// the CPU reference's SIMD-vectorized reconstruction — one scalar per sub-block suffices for
// test-data synthesis). Same internal-round-trip-only caveat as the other K-quant helpers.
fn q3_k(x: &[f32]) -> Vec<u8> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let hbit = |si: usize| 4 * (si >> 3) + ((si & 7) >> 1);
    let mut out = Vec::with_capacity(x.len() / 256 * 110);
    for blk in x.chunks(256) {
        let mut sub_sc = [0f32; 16]; // per-sub-block (max abs)/3, sign-agnostic
        for (si, sub) in blk.chunks(16).enumerate() {
            let amax = sub.iter().cloned().fold(0f32, |m, v| m.max(v.abs()));
            sub_sc[si] = (amax / 3.0).max(1e-8);
        }
        let d = sub_sc.iter().cloned().fold(0f32, f32::max) / 31.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        // signed 6-bit scale in [-32, 31]; keep it positive here (>=1) since a real 3-bit
        // symmetric quantizer never needs a negative overall sub-block scale for this
        // synthetic (non-adversarial) test data.
        let mut s6 = [0i32; 16];
        for si in 0..16 {
            s6[si] = ((sub_sc[si] * id).round() as i32).clamp(1, 31);
        }
        // Pack s6 (stored as sc6+32, i.e. 33..63) into the 12-byte scales_raw using the SAME
        // byte-wise scheme `sc3()` decodes (inverse of that function).
        let mut sr = [0u8; 12];
        for (si, &s) in s6.iter().enumerate() {
            let val = (s + 32) as u8; // 0..63
            let k = si >> 2;
            let bi = si & 3;
            let lo4 = val & 0xF;
            let hi2 = (val >> 4) & 3;
            match k {
                0 => {
                    sr[bi] |= lo4;
                    sr[8 + bi] |= hi2;
                }
                1 => {
                    sr[4 + bi] |= lo4;
                    sr[8 + bi] |= hi2 << 2;
                }
                2 => {
                    sr[bi] |= lo4 << 4;
                    sr[8 + bi] |= hi2 << 4;
                }
                _ => {
                    sr[4 + bi] |= lo4 << 4;
                    sr[8 + bi] |= hi2 << 6;
                }
            }
        }
        out.extend_from_slice(&[0u8; 32]); // hmask placeholder, filled below
        let hmask_start = out.len() - 32;
        let mut qs = [0u8; 64];
        for si in 0..16 {
            let scale = d * s6[si] as f32;
            let iscale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let b = base(si);
            let sh = shift(si);
            let hb = hbit(si);
            for l in 0..16 {
                let v = blk[si * 16 + l];
                let q3u = (((v * iscale) + 4.0).round() as i32).clamp(0, 7) as u8;
                qs[b + l] |= (q3u & 3) << sh;
                if q3u & 4 != 0 {
                    let hbyte_idx = hmask_start + 16 * (si & 1) + l;
                    out[hbyte_idx] |= 1 << hb;
                }
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&sr);
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
    }
    out
}
fn deq_q3_k(bytes: &[u8]) -> Vec<f32> {
    let base = |si: usize| 32 * (si >> 3) + 16 * (si & 1);
    let shift = |si: usize| 2 * ((si & 7) >> 1);
    let hbit = |si: usize| 4 * (si >> 3) + ((si & 7) >> 1);
    let sc3 = |sr: &[u8], si: usize| -> i32 {
        let k = si >> 2;
        let bi = si & 3;
        let a = sr[bi] as u32;
        let b = sr[4 + bi] as u32;
        let c = sr[8 + bi] as u32;
        let val = match k {
            0 => (a & 0xF) | ((c & 3) << 4),
            1 => (b & 0xF) | (((c >> 2) & 3) << 4),
            2 => ((a >> 4) & 0xF) | (((c >> 4) & 3) << 4),
            _ => ((b >> 4) & 0xF) | (((c >> 6) & 3) << 4),
        };
        val as i32 - 32
    };
    let mut out = Vec::with_capacity(bytes.len() / 110 * 256);
    for blk in bytes.chunks(110) {
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sr = &blk[96..108];
        let d = half::f16::from_le_bytes([blk[108], blk[109]]).to_f32();
        for si in 0..16usize {
            let s = sc3(sr, si);
            let scale = d * s as f32;
            let b = base(si);
            let sh = shift(si);
            let hb = hbit(si);
            for l in 0..16 {
                let low2 = (qs[b + l] >> sh) & 3;
                let high = (hmask[16 * (si & 1) + l] >> hb) & 1;
                let q3u = low2 | (high << 2);
                out.push(scale * (q3u as f32 - 4.0));
            }
        }
    }
    out
}

/// The `rows>moe_small_m_threshold()` (batched, GPU-resident routing) twin of
/// `moe_ffn_fused_scaled_matches_host`: diffusion-gemma's ACTUAL production dtypes (fused Q4_K
/// gate_up, not Q8_0 — exercises `matmul_mmq_experts`'s Q4_K path with `gu_width = 2*nff`) +
/// Q8_0 down (exercises the new `native_gemm_mmq_q8_0_xp` kernel) + per-expert `down_scale`
/// (exercises the `moe_bucket_scatter_scaled` dscale-into-bucket_wts path) + a separate
/// `router_x` (exercises the batched routing prologue reading `router_x`, not `x`) + GELU
/// (gemma's activation, not qwen3moe's SiLU). `ne=256` is the minimum Q4_K superblock width
/// (256-element blocks); the real model's ne=2816=11×256. Runs rows=5 (below the small-m
/// threshold — exercises the id-indexed GEMV fast path's multi-row widening, `Op::MoeFfn`'s
/// OTHER new-code branch introduced alongside it), rows=9 (above threshold, a ragged non-
/// 64-aligned row count — exercises the batched GEMM's row-tile overread/clip path, the
/// scenario rows=5 used to cover before the small-m threshold existed), and rows=256
/// (diffusion-gemma's canvas width). The host reference's int8-activation rounding models the
/// BATCHED path's `quant_q8`/`quant_q8_gather` step exactly (rows=9, rows=256); for rows=5 the
/// small-m path skips that quantization (reads `x`/`actv` at full f32 precision via
/// `linear_native_id_multi`), so the reference only bounds the small-m result from above (its
/// error is quantization noise being ADDED to the reference, not present in `got`) — still
/// covered by the shared tolerance below, which was sized for the two-quantization-layer case.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_scaled_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), q8_0(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), deq_q8(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[5usize, 9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        // A DIFFERENT router input row — if the seam mistakenly routed on `x`, the top-k pick
        // (and hence the whole output) would diverge from this host reference.
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            // The batched path's expert GEMMs read int8-quantized activations (`quant_q8`/
            // `quant_q8_gather`, symmetric per-32-block — SAME scheme as the `q8_0` weight
            // helper above), NOT full-precision `x` — unlike the per-token path's
            // `linear_native_id_multi` GEMV, which dequants weights against f32 x directly.
            // Round-trip `xr` (gate/up input) and `actv` (down input) through it so the host
            // reference matches what the GPU shader actually reads.
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Tolerance is looser than the single-quantization-layer precedent tests' 3e-3: this
        // path stacks TWO lossy layers the per-token tests never exercise — Q4_K (4-bit, ~10x
        // coarser than Q8_0) gate/up weights AND int8-quantized activations (`quant_q8`/
        // `quant_q8_gather`) on ne=256 (8x the precedent tests' ne=32) — verified in isolation
        // (`matmul_mmq_experts` alone, skewed non-64-aligned expert counts) at ~0.008 max
        // absolute error on comparable data; this loop's ~0.01-0.02 (measured empirically)
        // compounds that through GELU + a second (down) quantization. 2e-2 stays two orders of
        // magnitude below a wrong-dtype/stride/scale/routing bug (which corrupts a whole
        // expert's O(1) contribution, not a couple percent of it).
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused-scaled moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched split-gate MoeFfn with a Q5_K down bank — qwen35moe's unsloth-dynamic (UD) quant
/// shape (Q4_K gate/up + Q5_K down on most layers, SiLU, router_x == x, no down_scale).
/// Exercises the `native_gemm_mmq_q5k_xp` kernel (min-carrying like Q4_K → binds `sact`)
/// through the full GPU-resident routing pipeline at rows=9 (ragged, non-64-aligned row
/// tiles) and rows=256. Host reference structure and int8-activation rounding follow
/// `moe_ffn_batched_fused_scaled_matches_host` (see its tolerance rationale).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q5k_down_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x weight amplitude vs the precedent tests: this shape's dots run over 256 terms at
    // BOTH stages (Q5_K's 256-element superblock forces nff=256, vs the fused test's nff=32),
    // and full-amplitude weights push SwiGLU activations into a dynamic range where the
    // per-32-block int8 activation quant (f16-rounded scale + f16-rounded `sact` block sums —
    // neither modeled by the host reference) costs ~0.05-0.19 absolute; damped, both stages
    // stay well-conditioned and the shared 2e-2 tolerance holds with margin.
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q5k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q5k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            // The batched path reads int8-quantized activations (quant_q8_gather for gate/up,
            // quant_q8 for the down input) — round-trip both so the reference matches.
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q5k-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// The tuning parameter `quant_q8.experts_hi` through the batched MoE lowering, Q4_K experts,
/// four token rows carrying a massive activation. On (the default, and set on explicitly) both
/// stages' quantizers and GEMMs take their outlier builds and the output has the same bits
/// either way; off, no outlier build is made, and the rows with a massive activation land at
/// least four times further from the f64 reference of the float experts (dequantized weights,
/// unquantized activations) than the default does. The precision report holds each expert stage
/// to the quantizer that wrote its input, so the outlier GEMMs read outlier codes and the
/// plain ones plain codes ([`moe_precision`]).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_experts_hi_switch() {
    let backend = |hi: Option<bool>| {
        let mut cfg = crate::test_config();
        if let Some(on) = hi {
            cfg.kernels
                .vulkan
                .tune
                .entries
                .push(infr_core::config::TuneEntry {
                    key: "quant_q8.experts_hi".into(),
                    value: on.to_string(),
                    level: infr_core::config::TuneLevel::Cli,
                });
        }
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(be_default) = backend(None) else {
        return; // no GPU — self-skip
    };
    if !be_default.caps().i8_dot {
        // The batched expert GEMMs, plain and outlier builds alike, need an int8 dot.
        eprintln!("moe_ffn_batched_experts_hi_switch: no int8 dot here — skipped");
        return;
    }
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let bank = |s: f32, n: usize| (0..n).map(|i| f(i, s) * 0.3).collect::<Vec<f32>>();
    let rq = q8_0(&router);
    let (gq, uq, dq) = (
        q4k(&bank(0.017, n_expert * nff * ne)),
        q4k(&bank(0.023, n_expert * nff * ne)),
        q4k(&bank(0.029, n_expert * ne * nff)),
    );
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q4k(&dq));
    let mut x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
    // One massive activation at each byte position of a packed word (lane % 4: 3, 0, 1, 2).
    x[7] = 60.0;
    x[3 * ne + 100] = -40.0;
    x[5 * ne + 33] = 50.0;
    x[9 * ne + 66] = -45.0;
    let massive = [0usize, 3, 5, 9];

    // The f64 reference: the router's own selection, float experts, no activation rounding.
    let dot = |w: &[f32], v: &[f64]| w.iter().zip(v).map(|(&a, &b)| a as f64 * b).sum::<f64>();
    let mut want = vec![0f64; rows * ne];
    for t in 0..rows {
        let xr: Vec<f64> = x[t * ne..(t + 1) * ne].iter().map(|&v| v as f64).collect();
        let logits: Vec<f64> = (0..n_expert)
            .map(|e| dot(&rd[e * ne..(e + 1) * ne], &xr))
            .collect();
        let maxl = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<f64> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let mut idx: Vec<usize> = (0..n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        idx.truncate(n_used);
        let wsum: f64 = idx.iter().map(|&e| probs[e]).sum();
        for &e in &idx {
            let (gs, ds) = (e * nff * ne, e * ne * nff);
            let act: Vec<f64> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xr);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xr);
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] +=
                    probs[e] / wsum * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &act);
            }
        }
    }

    let run = |be_: &VulkanBackend| -> (Vec<f32>, Vec<&'static str>) {
        be_.record_precision();
        be_.op_phase(infr_core::precision::Phase::Prefill);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let (rb, gb) = (mk(&rq, BufferUsage::Weights), mk(&gq, BufferUsage::Weights));
        let (ub, db) = (mk(&uq, BufferUsage::Weights), mk(&dq, BufferUsage::Weights));
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in [
            (xi, &xb),
            (ri, &rb),
            (gi, &gb),
            (ui, &ub),
            (di, &db),
            (yi, &yb),
        ] {
            bind.bind(t, b.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Each expert stage's GEMMs computed on the quantizer its kernels were built for.
        let hi = be_.built_kernel_names().iter().any(|k| k.ends_with("_hi"));
        let quant = if hi {
            crate::precision::Q8_OUTLIER
        } else {
            crate::precision::Q8_PLAIN
        };
        for (part, p, k) in moe_precision(be_, infr_core::precision::Phase::Prefill) {
            if part != Part::Router {
                assert_eq!(p, crate::precision::int8(quant), "{part:?} {k}");
            }
        }
        (got, be_.built_kernel_names())
    };
    let (y_default, k_default) = run(&be_default);
    drop(be_default);
    let (y_off, k_off) = run(&backend(Some(false)).expect("the GPU found above"));
    let (y_on, k_on) = run(&backend(Some(true)).expect("the GPU found above"));

    assert!(
        k_off.iter().all(|k| !k.ends_with("_hi")),
        "switch off: built an outlier kernel: {k_off:?}"
    );
    assert_eq!(
        k_on, k_default,
        "switch on: other kernels than the default's"
    );
    let ndiff = y_on
        .iter()
        .zip(&y_default)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        ndiff, 0,
        "switch on: {ndiff} outputs differ from the default's"
    );
    for k in ["quant_q8_gather_hi", "quant_q8_hi"] {
        assert!(
            k_default.contains(&k),
            "the default: {k} not built: {k_default:?}"
        );
    }
    assert!(
        k_default
            .iter()
            .any(|k| k.starts_with("native_gemm_mmq_q4k_") && k.ends_with("_hi")),
        "the default: no outlier expert GEMM built: {k_default:?}"
    );
    let err = |y: &[f32], t: usize| {
        (0..ne)
            .map(|i| (y[t * ne + i] as f64 - want[t * ne + i]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    for t in 0..rows {
        let (def, off) = (err(&y_default, t), err(&y_off, t));
        eprintln!(
            "row {t}: error against the float reference {def:.3e} default, {off:.3e} off \
             (off / default {:.1})",
            off / def
        );
        if massive.contains(&t) {
            assert!(
                def * 4.0 < off,
                "row {t} carries a massive activation: {def:.3e} default, {off:.3e} off"
            );
        }
    }
}

/// Whether a kernel-cache name carries `seg` as one of its `_`-separated parts. A variant
/// suffix can follow the one a test looks for (`native_mmv_mrow_q4k_o4_m4_res_packed_meta` is
/// the fused residual GEMV), so a suffix match misses it.
fn has_name_segment(name: &str, seg: &str) -> bool {
    name.split('_').any(|s| s == seg)
}

/// [`has_name_segment`] against Q4_K int8 decode GEMV names from their selectors, with and
/// without the fused residual: the four-outputs rows<=4 multi-row build, its packed-metadata
/// twin, its fused-quant twin, and the four-warp multi-warp build's `-DSG=16` twin. All but the
/// first carry a variant suffix after `_res`.
#[test]
fn name_segment_finds_res_before_a_variant_suffix() {
    let names = |res: bool| {
        [
            crate::gemm::native_mmv_mrow_variant_spv(DType::Q4K, true, true, res),
            crate::gemm::native_mmv_mrow_q4k_meta_spv(true, res),
            crate::gemm::native_mmv_mrow_variant_fuseq_spv(DType::Q4K, true, true, res),
            crate::gemm::native_mmv_mw_spv(DType::Q4K, res, 4, true),
        ]
        .map(|v| v.expect("a Q4_K build").0)
    };
    for n in names(true) {
        assert!(has_name_segment(n, "res"), "{n}");
    }
    for n in names(false) {
        assert!(!has_name_segment(n, "res"), "{n}");
    }
}

/// Build the config for [`moe_decode_float_switch`]: pin the fp32 K-quant decode GEMVs off
/// (`gemv.kq_warp`, `gemv.kq_fma`) and pin `mmv_mw.decode_int8` to `!off_everywhere` so device
/// rows that bypass or disable Q4_K int8 decode (Intel Xe1, NVIDIA MX550, RDNA4 RADV) do not
/// mask `mmv_mw.moe_float`, while leaving `mmv_mw.moe_float` at its real default when `None`.
fn moe_decode_float_switch_config(
    mut cfg: infr_core::config::Config,
    moe_float: Option<bool>,
    off_everywhere: bool,
) -> infr_core::config::Config {
    cfg.kernels.vulkan.tune.pin("gemv.kq_warp", "false");
    cfg.kernels.vulkan.tune.pin("gemv.kq_fma", "false");
    cfg.kernels.vulkan.tune.pin(
        "mmv_mw.decode_int8",
        if off_everywhere { "false" } else { "true" },
    );
    if let Some(on) = moe_float {
        cfg.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: "mmv_mw.moe_float".into(),
                value: on.to_string(),
                level: infr_core::config::TuneLevel::Cli,
            });
    }
    cfg
}

/// [`moe_decode_float_switch_config`] overrides device rows that bypass or disable Q4_K int8
/// decode on Xe1, MX550, RDNA4 RADV and RDNA3 RADV so Q4_K decode routes to `mmv_mw` when
/// `moe_float = false` and leaves it off when `moe_float = true` or `off_everywhere = true`.
#[test]
fn moe_decode_float_switch_config_routes_q4k_to_mmv_on_all_device_rows() {
    let vk = infr_core::config::VulkanCfg::default();
    for id in [
        "intel-rplu-igpu-anv",
        "mx550-nvidia",
        "rx9060xt-radv",
        "rx7900xtx-radv",
    ] {
        let facts = crate::tuning::tests::fixture(id);
        let caps = infr_core::backend::Capabilities {
            i8_dot: facts.dot_accelerated,
            ..Default::default()
        };
        let resolve = |moe_float, off_everywhere| {
            let cfg = moe_decode_float_switch_config(
                infr_core::config::Config::default(),
                moe_float,
                off_everywhere,
            );
            crate::tuning::resolve::resolve(&facts, &cfg)
                .expect("tuning resolves")
                .tuning
        };

        for (moe_float, off_everywhere) in [
            (None, false),
            (Some(false), false),
            (Some(true), false),
            (None, true),
        ] {
            let t = resolve(moe_float, off_everywhere);
            assert!(
                kq_warp_choice(
                    t.gemv_kq_warp,
                    t.gemv_kq_warp_rows,
                    t.gemv_kq_warp_act,
                    DType::Q4K,
                    1,
                    2048,
                    0,
                    false,
                    false,
                )
                .is_none(),
                "{id}: gemv.kq_warp must be pinned off"
            );
            assert!(
                kq_fma_choice(t.gemv_kq_fma, DType::Q4K, 1, 2048, 0, false, false).is_none(),
                "{id}: gemv.kq_fma must be pinned off"
            );
            let want_decode_int8 = !off_everywhere;
            assert_eq!(
                t.mmv_decode_int8(DType::Q4K),
                want_decode_int8,
                "{id}: mmv_mw.decode_int8@q4_k for off_everywhere={off_everywhere}"
            );
            assert_eq!(
                t.mmv_mw_moe_float,
                moe_float.unwrap_or(true),
                "{id}: mmv_mw.moe_float for moe_float={moe_float:?}"
            );
            for (in_f, out_f, res) in [(2048, 1024, false), (2048, 2048, true)] {
                let mw_choice = mmv_mw_choice(&caps, &vk, &t, DType::Q4K, in_f, out_f, res);
                assert_eq!(
                    mw_choice, want_decode_int8,
                    "{id} ({in_f}x{out_f}, res={res}): mmv_mw_choice for off_everywhere={off_everywhere}"
                );
                let moe_uses_int8 = !t.mmv_mw_moe_float && mw_choice;
                let want_moe_int8 = moe_float == Some(false) && !off_everywhere;
                assert_eq!(
                    moe_uses_int8, want_moe_int8,
                    "{id} ({in_f}x{out_f}, res={res}): MoE Q4_K decode int8 route for ({moe_float:?}, {off_everywhere})"
                );
            }
        }
    }
}

/// The tuning parameter `mmv_mw.moe_float` on two decode graphs (one row, two Q4_K `Linear`s
/// at int8-GEMV size, one with its residual `Add` fused in): one also running a routed-expert
/// `MoeFfn`, one without, and the MoE graph cut as the multi-GPU wrappers cut it
/// (`crate::multi::segment`) to a segment holding the `Linear`s and not the `MoeFfn`. On (the
/// default, and set on explicitly), the MoE graph and its segment build exactly the kernels of
/// `mmv_mw.decode_int8 = false` (no int8 GEMV) and get its output bits; the dense graph
/// builds the kernels of the switch set off and gets its bits. Set off, every graph takes the
/// int8 GEMV at both decode sites.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_decode_float_switch() {
    // `None`: the default configuration; `Some(on)`: the parameter set; `mmv_mw.decode_int8`
    // pinned off for every format when `off_everywhere`.
    let backend = |moe_float: Option<bool>, off_everywhere: bool| {
        let cfg = moe_decode_float_switch_config(crate::test_config(), moe_float, off_everywhere);
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(probe) = backend(None, false) else {
        return; // no GPU — self-skip
    };
    if !probe.caps().i8_dot {
        eprintln!("moe_decode_float_switch: no int8 dot here — skipped");
        return;
    }
    drop(probe);
    let (ne, out2, n_expert, n_used, nff) = (2048usize, 1024usize, 4usize, 2usize, 256usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
    let w1 = q4k(&(0..ne * ne).map(|i| f(i, 0.013) * 0.3).collect::<Vec<_>>());
    let w2 = q4k(&(0..out2 * ne)
        .map(|i| f(i, 0.019) * 0.3)
        .collect::<Vec<_>>());
    let router = q8_0(
        &(0..n_expert * ne)
            .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
            .collect::<Vec<_>>(),
    );
    let bank = |s: f32| {
        q4k(&(0..n_expert * nff * ne)
            .map(|i| f(i, s) * 0.3)
            .collect::<Vec<_>>())
    };
    let (gq, uq, dq) = (bank(0.017), bank(0.023), bank(0.029));
    // The dense int8 decode GEMVs; `native_mmv_id_*` is the id-indexed expert GEMV, which no
    // `Linear` site takes.
    let int8_gemv = |k: &str| k.starts_with("native_mmv_") && !k.starts_with("native_mmv_id_");

    // `cut`: run only the segment of the first three ops (the `Linear`s and the `Add`).
    let run = |be_: &VulkanBackend, moe: bool, cut: bool| -> (Vec<u32>, Vec<&'static str>) {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let w1i = g.weight(TensorDesc::new(vec![ne, ne], DType::Q4K));
        let w2i = g.weight(TensorDesc::new(vec![out2, ne], DType::Q4K));
        let hi = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let ri = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        let y2i = g.output(TensorDesc::new(vec![1, out2], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: w1i,
            dst: hi,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: hi,
            b: xi,
            dst: ri,
            n: ne as u32,
        });
        g.push(Op::Linear {
            x: xi,
            weight: w2i,
            dst: y2i,
            m: 1,
            in_f: ne as u32,
            out_f: out2 as u32,
            w_off: 0,
        });
        let mut outs = vec![(ri, ne), (y2i, out2)];
        let mut weights = vec![(w1i, &w1), (w2i, &w2)];
        if moe {
            let rti = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
            let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
            let y3i = g.output(TensorDesc::new(vec![1, ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: rti,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                down_scale: None,
                fused_gate_up: false,
                dst: y3i,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::Silu,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: None,
                expert_ids: None,
            });
            outs.push((y3i, ne));
            weights.extend([(rti, &router), (gi, &gq), (ui, &uq), (di, &dq)]);
        }
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let wbufs: Vec<_> = weights
            .iter()
            .map(|&(t, w)| (t, mk(w, BufferUsage::Weights)))
            .collect();
        let obufs: Vec<_> = outs
            .iter()
            .map(|&(t, n)| (t, be_.alloc(n * 4, BufferUsage::Activations).unwrap(), n))
            .collect();
        if cut {
            g = crate::multi::segment(&g, 0..3);
            assert!(!g.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })));
        }
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        for (t, b) in wbufs.iter().filter(|(t, _)| g.touched().contains(t)) {
            bind.bind(*t, b.as_ref());
        }
        let obufs: Vec<_> = obufs
            .into_iter()
            .filter(|(t, _, _)| g.outputs.contains(t))
            .collect();
        for (t, b, _) in &obufs {
            bind.bind(*t, b.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut bits = Vec::new();
        for (_, b, n) in &obufs {
            let mut got = vec![0f32; *n];
            be_.download(b.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            bits.extend(got.iter().map(|v| v.to_bits()));
        }
        (bits, be_.built_kernel_names())
    };
    let gpu = |moe_float, off_everywhere| backend(moe_float, off_everywhere).expect("the GPU");
    for (moe, cut) in [(true, false), (true, true), (false, false)] {
        let what = match (moe, cut) {
            (true, false) => "MoE graph",
            (true, true) => "MoE graph's segment without the MoeFfn",
            _ => "dense graph",
        };
        let (y_def, k_def) = run(&gpu(None, false), moe, cut);
        let (y_off, k_off) = run(&gpu(Some(false), false), moe, cut);
        let (y_on, k_on) = run(&gpu(Some(true), false), moe, cut);
        let (y_f32, k_f32) = run(&gpu(None, true), moe, cut);
        // Both lowering sites ran on the int8 GEMV with the switch off: the plain and the
        // fused one.
        assert!(
            k_off
                .iter()
                .any(|k| int8_gemv(k) && has_name_segment(k, "res"))
                && k_off
                    .iter()
                    .any(|k| int8_gemv(k) && !has_name_segment(k, "res")),
            "{what}: switch off took no int8 GEMV at one of the decode sites: {k_off:?}"
        );
        assert!(
            !k_f32.iter().any(|k| int8_gemv(k)),
            "{what}: mmv_mw.decode_int8 = false built an int8 GEMV: {k_f32:?}"
        );
        assert_eq!(k_on, k_def, "{what}: switch on built other kernels");
        assert!(y_on == y_def, "{what}: switch on changed the output bits");
        let (want_y, want_k) = if moe {
            (&y_f32, &k_f32)
        } else {
            (&y_off, &k_off)
        };
        assert_eq!(&k_def, want_k, "{what}: the default built other kernels");
        assert!(
            &y_def == want_y,
            "{what}: the default changed the output bits"
        );
    }
}

/// Batched split-gate MoeFfn with NON-Q4_K gate/up — the shape this test targets is exactly
/// what the batched path rejected before the `matmul_mmq_experts` dtype widening (`mmq_ok` in
/// adapter/lower/moe.rs): gate=Q5_K (min-carrying → binds `sact`, same kernel family as Q4_K),
/// up=Q8_0 (symmetric → NO `sact`), down=Q4_K. Deliberately gives gate and up DIFFERENT
/// dtypes with DIFFERENT `sact` requirements (unlike `moe_ffn_batched_split_q5k_down_matches_host`,
/// where gate/up share one dtype) — this is the case that would silently corrupt output (or
/// hit a binding-count mismatch) if `gate_needs_sact`/`up_needs_sact` weren't threaded
/// per-role and independently from `down_needs_sact`. Host reference structure and
/// int8-activation rounding follow `moe_ffn_batched_fused_scaled_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q5k_gate_up_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x amplitude — same rationale as `moe_ffn_batched_split_q5k_down_matches_host`
    // (256-term dots at both stages need damping to stay in the int8-activation-quant's
    // well-conditioned range).
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q5k(&gate), q8_0(&up), q4k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q5k(&gq), deq_q8(&uq), deq_q4k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q5K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q5k/q8_0 gate-up moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched fused-gate_up MoeFfn with a Q5_1 down bank — gemma-4-26B-A4B-it-GGUF's shipped
/// shape (Q4_K fused gate_up + Q5_1 down on 29/30 layers, GELU, per-expert `down_scale`,
/// separate `router_x`). Same structure as `moe_ffn_batched_fused_scaled_matches_host` (which
/// covers this exact shape with a Q8_0 down bank) with the down dtype swapped to Q5_1 —
/// exercises the new `native_gemm_mmq_q5_1_xp` kernel's min-term (`w = d*q + m`, PLUS
/// convention, no superblock) through the full GPU-resident batched routing pipeline at
/// rows=9 (ragged, non-64-aligned row tiles) and rows=256.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q5_1_down_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), q5_1(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), deq_q5_1(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5_1));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Same tolerance rationale as `moe_ffn_batched_fused_scaled_matches_host`: two lossy
        // layers (Q4_K gate/up + int8-quantized activations) stacked through GELU + a second
        // (Q5_1) down quantization.
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused q5_1-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Shared body for the new-format batched-fused-down parity tests below: same shape as
/// `moe_ffn_batched_fused_q5_1_down_matches_host` (Q4_K fused gate_up, GELU, per-expert
/// `down_scale`, separate `router_x`) with the down dtype/quantizer swapped in — proves each
/// new mmq kernel (Q4_0/Q4_1/IQ4_NL/IQ4_XS) through the full GPU-resident batched routing
/// pipeline at rows=9 (ragged, non-64-aligned row tiles) and rows=256.
fn fused_down_parity_check(
    down_dtype: DType,
    quant_down: fn(&[f32]) -> Vec<u8>,
    dequant_down: fn(&[u8]) -> Vec<f32>,
    label: &str,
) {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), quant_down(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), dequant_down(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], down_dtype));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused {label}-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Q4_0 as the down bank: symmetric trivial family member — exercises
/// `native_gemm_mmq_q4_0_xp`/`_xp32` and confirms `mmq_ok`/`down_needs_sact` (false) handle it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q4_0_down_matches_host() {
    fused_down_parity_check(DType::Q4_0, q4_0, deq_q4_0, "q4_0");
}

/// Q4_1 as the down bank: min-carrying (Q5_1's pattern minus the highbit) — exercises
/// `native_gemm_mmq_q4_1_xp`/`_xp32`'s `sact` binding and confirms `down_needs_sact` (true).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q4_1_down_matches_host() {
    fused_down_parity_check(DType::Q4_1, q4_1, deq_q4_1, "q4_1");
}

/// IQ4_NL as the down bank: codebook, symmetric — exercises
/// `native_gemm_mmq_iq4_nl_xp`/`_xp32`'s `kv_iq4nl` lookup-then-dp4a path.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_iq4_nl_down_matches_host() {
    fused_down_parity_check(DType::Iq4Nl, iq4_nl, deq_iq4_nl, "iq4_nl");
}

/// IQ4_XS as the down bank: codebook + Q4_K-shaped superblock, symmetric — exercises
/// `native_gemm_mmq_iq4_xs_xp`/`_xp32`'s sub-block `ls-32` scale + `kv_iq4nl` lookup. Real-model
/// relevance: unsloth's Qwen3.6-35B-A3B-UD-IQ3_S GGUF mixes IQ4_XS into most gate/up banks.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_iq4_xs_down_matches_host() {
    fused_down_parity_check(DType::Iq4Xs, iq4_xs, deq_iq4_xs, "iq4_xs");
}

/// Batched split-gate MoeFfn in Llama-4-Scout's actual shipped shape: gate=Q2_K, up=Q2_K
/// (min-carrying, but its 16-elem sub-block is HALF the activation's 32-elem `sact`
/// granularity, so it self-computes its own Σx in-shader instead of binding `sact` — see
/// `native_gemm_mmq_q2_k.comp`'s doc; exercises that kernel for BOTH gate/up roles at once),
/// down=Q3_K (symmetric, no min at all, no `sact` — exercises the new
/// `native_gemm_mmq_q3_k_xp` kernel and confirms `mmq_ok`/`down_needs_sact` handle it
/// correctly). SiLU, split gate/up (llama4's `dual_moe()` is false), separate `router_x`
/// unused (bound to `x`, matching qwen3moe/llama4's convention). Host reference structure
/// mirrors `moe_ffn_batched_split_q5k_gate_up_matches_host`; 0.3x amplitude damping for the
/// same int8-activation-quant conditioning reason. An earlier version of this kernel had a
/// real bug here, caught by an isolated single-expert diagnostic during development: Q2_K's
/// min term tried to reuse the shared 32-wide `sact` buffer, which silently mixed in the
/// wrong half's activation sum — fixed by computing the 16-wide sum in-shader from the
/// already-staged int8 codes instead.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q2_k_q3_k_scout_shape_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q2_k(&gate), q2_k(&up), q3_k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q2_k(&gq), deq_q2_k(&uq), deq_q3_k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q2K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q2K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q3K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q2_k/q3_k (Scout shape) moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// `attn_kv.comp` stages the query and owns its output dims through `ATTN_KV_MAX_HD`,
/// which the host bound of the same name must match.
#[test]
fn attn_kv_bound_matches_host() {
    let src = include_str!("../../shaders/attn_kv.comp");
    assert_eq!(
        glsl_define_u32(src, "ATTN_KV_MAX_HD") as usize,
        ATTN_KV_MAX_HD,
        "attn_kv.comp's head bound drifted from the host guard"
    );
    for sized in [
        "shared float q_sh[ATTN_KV_MAX_HD];",
        "#define ATTN_KV_ACC (ATTN_KV_MAX_HD / 64)",
        "float acc[ATTN_KV_ACC];",
        "layout(local_size_x = 64,",
    ] {
        assert!(
            src.contains(sized),
            "attn_kv.comp no longer has `{sized}`, which the bound relies on"
        );
    }
}

/// `qk_norm_rope.comp` and `qk_norm_rope_interleaved.comp` stage a head in a shared array the
/// host bound `QK_NORM_ROPE_MAX_HD` must match; see `mla_shader_bounds_match_host`.
#[test]
fn qk_norm_rope_bound_matches_host() {
    for (name, src) in [
        (
            "qk_norm_rope.comp",
            include_str!("../../shaders/qk_norm_rope.comp"),
        ),
        (
            "qk_norm_rope_interleaved.comp",
            include_str!("../../shaders/qk_norm_rope_interleaved.comp"),
        ),
    ] {
        assert_eq!(
            glsl_define_u32(src, "QK_NORM_ROPE_MAX_HD"),
            QK_NORM_ROPE_MAX_HD,
            "{name}'s xs[] capacity drifted from the host guard"
        );
        assert!(
            src.contains("shared float xs[QK_NORM_ROPE_MAX_HD];"),
            "{name}'s xs[] is no longer sized by QK_NORM_ROPE_MAX_HD"
        );
    }
}

/// Every DeltaNet kernel that holds a key head in shared memory sizes it by `DN_MAX_KD`, and
/// the chunked-split prep pass steps the head by `DN_PREP_KSTEP`; the host refusals in the
/// `Op::DeltaNet` arm are only as good as these two mirrors.
#[test]
fn deltanet_bounds_match_host() {
    for (name, src, decl) in [
        (
            "deltanet.comp",
            include_str!("../../shaders/deltanet.comp"),
            "shared float ss[DN_MAX_KD * COL_BLOCK];",
        ),
        (
            "deltanet_strided.comp",
            include_str!("../../shaders/deltanet_strided.comp"),
            "shared float ss[DN_MAX_KD * COL_BLOCK];",
        ),
        (
            "deltanet_scan.comp",
            include_str!("../../shaders/deltanet_scan.comp"),
            "shared float ss[DN_MAX_KD * COLS];",
        ),
        (
            "deltanet_chunked.comp",
            include_str!("../../shaders/deltanet_chunked.comp"),
            "shared float kn[C * DN_MAX_KD];",
        ),
        (
            "deltanet_prep.comp",
            include_str!("../../shaders/deltanet_prep.comp"),
            "shared float kn[C * DN_MAX_KD];",
        ),
    ] {
        assert_eq!(
            glsl_define_u32(src, "DN_MAX_KD") as usize,
            DN_MAX_KD,
            "{name}'s key-head capacity drifted from the host guard"
        );
        assert!(
            src.contains(decl),
            "{name}'s shared key-head buffer is no longer sized by DN_MAX_KD"
        );
    }
    let prep = include_str!("../../shaders/deltanet_prep.comp");
    assert_eq!(
        glsl_define_u32(prep, "DN_PREP_KSTEP") as usize,
        DN_PREP_KSTEP,
        "deltanet_prep.comp's coopmat K step drifted from the host guard"
    );
    assert!(
        prep.contains("kf += DN_PREP_KSTEP"),
        "deltanet_prep.comp no longer steps the key head by DN_PREP_KSTEP"
    );
}

/// `deltanet_seq.ncol` reports `DN_SEQ_NCOL`, which the host divides `head_v` by for the grid
/// and requires to divide it; the shader's own `NCOL` must be the same number.
#[test]
fn deltanet_seq_ncol_matches_host() {
    let src = include_str!("../../shaders/deltanet_seq.comp");
    assert_eq!(
        glsl_define_u32(src, "NCOL") as usize,
        crate::recorder::DN_SEQ_NCOL,
        "deltanet_seq.comp's NCOL drifted from the host's DN_SEQ_NCOL"
    );
}

/// `attn_decode.wg` and `attn_decode.dsw` report `gemm::ATTN_DECODE_WG` and
/// `gemm::ATTN_DECODE_DSW`: the shader's workgroup must be that size, and every key's dot must
/// be spread over that many lanes and reduced across the whole subgroup (a plain
/// `subgroupAdd`), not a narrower cluster. The lane stride is checked in the two key-read
/// forms (the hd 128 build's one vec4 per lane per key, and the hd 256/512 builds'
/// `DSW`-strided vec4s) and in the hd 256/512 query load.
#[test]
fn attn_decode_shape_matches_host() {
    let src = include_str!("../../shaders/attn_decode.comp");
    let wg = crate::gemm::ATTN_DECODE_WG;
    assert!(
        src.contains(&format!("layout(local_size_x = {wg}, ")),
        "attn_decode.comp's workgroup size drifted from ATTN_DECODE_WG"
    );
    let dsw = crate::gemm::ATTN_DECODE_DSW;
    for form in [
        format!("kvh * {dsw}u + lane"),
        format!("kread4(jr0 + kh + {dsw}u)"),
        format!("q4[qbase + lane + {dsw}u * i]"),
    ] {
        assert!(
            src.contains(&form),
            "attn_decode.comp no longer spreads one key over ATTN_DECODE_DSW lanes: no `{form}`"
        );
    }
    assert!(
        !src.contains("subgroupClusteredAdd("),
        "attn_decode.comp reduces a key's dot over a cluster narrower than the subgroup"
    );
}

/// `deltanet.prefill_mode` picks the batched DeltaNet kernels, each mode falling down the list
/// past a kernel that cannot serve the shape, and one row always takes the recurrence.
#[test]
fn deltanet_route_follows_prefill_mode() {
    use crate::tuning::DeltaNetPrefill as Mode;
    use DeltaNetRoute as R;
    let ncol = crate::recorder::DN_SEQ_NCOL;
    // (mode, rows, head_k, head_v, f16_coopmat) -> route
    let cases = [
        (Mode::Seq, 1, 128, 128, true, R::Serial),
        (Mode::Seq, 2, 128, 128, true, R::Seq),
        (Mode::Seq, 512, 128, 128, false, R::Seq),
        (Mode::Seq, 512, 64, 128, true, R::ChunkedSplit),
        (Mode::Seq, 512, 128, ncol + 1, true, R::ChunkedSplit),
        (Mode::Seq, 512, 64, 128, false, R::Chunked),
        (Mode::ChunkedSplit, 512, 128, 128, true, R::ChunkedSplit),
        (Mode::ChunkedSplit, 512, 128, 128, false, R::Chunked),
        (Mode::ChunkedSplit, 1, 128, 128, true, R::Serial),
        (Mode::Chunked, 512, 128, 128, true, R::Chunked),
        (Mode::Chunked, 1, 128, 128, true, R::Serial),
        (Mode::Serial, 512, 128, 128, true, R::Serial),
    ];
    for (mode, rows, kd, vd, cm, want) in cases {
        assert_eq!(
            deltanet_route(mode, rows, kd, vd, cm),
            want,
            "{mode:?} rows={rows} kd={kd} vd={vd} coopmat={cm}"
        );
    }
}

/// `sample_topk.comp` gathers candidates into `shared float gval[KMAX]`; the `Op::Sample` guard
/// admits up to `gemm::SAMPLE_KMAX`.
#[test]
fn sample_kmax_matches_host() {
    let src = include_str!("../../shaders/sample_topk.comp");
    assert_eq!(
        glsl_define_u32(src, "KMAX") as usize,
        crate::gemm::SAMPLE_KMAX,
        "sample_topk.comp's KMAX drifted from SAMPLE_KMAX"
    );
    assert!(
        src.contains("shared float gval[KMAX];"),
        "sample_topk.comp's gval[] is no longer sized by KMAX"
    );
}

/// The resolved tuning set of the local integrated GPU (`true`) or the local discrete one.
fn tuned_for(integrated: bool) -> crate::tuning::Tuning {
    crate::tuning::tests::fixture_tuning(if integrated {
        "raphael-igpu-amdwin"
    } else {
        "rx7900xtx-amdwin"
    })
}

/// [`crate::recorder::MmvO4`] on the local integrated GPU (`true`) or the discrete one.
fn o4_of(integrated: bool) -> crate::recorder::MmvO4 {
    crate::recorder::MmvO4::of(&tuned_for(integrated))
}

/// The decode tier offers the int8 mrow kernel only when the EXACT build the recorder will
/// request exists: for every int8 decode dtype, layout knob and residual flag, on a discrete
/// and an integrated device, a `true` from `mmv_mw_choice` must name a variant
/// `mmv_mrow_variant` can load. The residual builds exist only at `mmv_m4`, so with that knob
/// off a fused decode must be declined, not offered.
#[test]
fn mmv_choice_offers_only_built_variants() {
    let mut declined_res = 0;
    for integrated in [false, true] {
        let caps = infr_core::backend::Capabilities {
            i8_dot: true,
            integrated,
            ..Default::default()
        };
        for &dt in &POLICY_DTYPES {
            for m4 in [false, true] {
                for o4 in [false, true] {
                    for res in [false, true] {
                        for in_f in [1024usize, 4096] {
                            let vk = infr_core::config::VulkanCfg {
                                mmv_m4: m4,
                                mmv_o4: o4,
                                ..Default::default()
                            };
                            let out_f = 4096;
                            let t = crate::tuning::tests::fixture_tuning_env(
                                if integrated {
                                    "raphael-igpu-amdwin"
                                } else {
                                    "rx7900xtx-amdwin"
                                },
                                &[("INFR_TUNE", "mmv_mw.decode_int8=true")],
                            );
                            let offered = mmv_mw_choice(&caps, &vk, &t, dt, in_f, out_f, res);
                            let built = crate::recorder::mmv_mrow_variant(
                                &vk,
                                dt,
                                1,
                                in_f,
                                res,
                                crate::recorder::MmvO4::of(&t),
                            )
                            .is_some();
                            if offered {
                                assert!(
                                    built,
                                    "{dt:?} integrated={integrated} m4={m4} o4={o4} \
                                     res={res} in_f={in_f}: offered a variant the recorder \
                                     has no build for"
                                );
                            } else if res && !m4 {
                                declined_res += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        declined_res > 0,
        "no fused decode was declined under mmv_m4=false — the check above never ran"
    );
}

/// An integrated GPU asks for the four-output (`o4`) int8 GEMV builds at every width, where a
/// discrete one asks for them only below 2048 wide; the m=2..16 tier gates on the plain build
/// alone and `linear_mmv_mrow_at` panics on a missing variant. So for every dtype with an int8
/// mrow build, every layout knob, width class and row tier an integrated device can reach, the
/// SPIR-V lookup must succeed; a fused-residual build must exist wherever the discrete device
/// at the same knobs has one; and the FUSE_QUANT table must cover every dtype it covers at all.
#[test]
fn integrated_mmv_selection_finds_every_build() {
    use crate::recorder::{mmv_mrow_fuseq_variant, mmv_mrow_variant};
    let mut o4_wide = 0;
    let mut fuseq = 0;
    for &dt in &POLICY_DTYPES {
        assert!(
            crate::gemm::native_mmv_mrow_kernel_name(dt).is_some(),
            "{dt:?} is listed in POLICY_DTYPES but has no int8 mrow build"
        );
        for m4 in [false, true] {
            for o4 in [false, true] {
                let vk = infr_core::config::VulkanCfg {
                    mmv_m4: m4,
                    mmv_o4: o4,
                    ..Default::default()
                };
                // Below, at and above the width where a discrete GPU drops the `o4` build.
                for in_f in [1024usize, 2048, 4096] {
                    for rows in 1..=16 {
                        let Some((name, _, outs)) =
                            mmv_mrow_variant(&vk, dt, rows, in_f, false, o4_of(true))
                        else {
                            panic!(
                                "{dt:?} m4={m4} o4={o4} in_f={in_f} rows={rows}: no int8 \
                                 mrow build for an integrated device"
                            );
                        };
                        if o4 && in_f >= 2048 && rows <= 8 {
                            assert_eq!(outs, 4, "{name}: integrated took a two-output build");
                            o4_wide += 1;
                        }
                    }
                    let res_integrated =
                        mmv_mrow_variant(&vk, dt, 1, in_f, true, o4_of(true)).is_some();
                    let res_discrete =
                        mmv_mrow_variant(&vk, dt, 1, in_f, true, o4_of(false)).is_some();
                    assert_eq!(
                        res_integrated, res_discrete,
                        "{dt:?} m4={m4} o4={o4} in_f={in_f}: the fused-residual build \
                         differs between an integrated and a discrete device"
                    );
                    for res in [false, true] {
                        if crate::gemm::native_mmv_mrow_variant_fuseq_spv(dt, false, true, res)
                            .is_some()
                        {
                            assert!(
                                mmv_mrow_fuseq_variant(&vk, dt, in_f, res, o4_of(true)).is_some(),
                                "{dt:?} o4={o4} in_f={in_f} res={res}: no FUSE_QUANT build \
                                 for an integrated device"
                            );
                            fuseq += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(o4_wide > 0, "no wide integrated lookup took the o4 build");
    assert!(
        fuseq > 0,
        "no dtype has a FUSE_QUANT build — that check never ran"
    );
}

/// `mmv_mrow.q4k_packed_meta` swaps in the packed-metadata twin exactly where one is built: a
/// Q4_K four-output build without the fused residual at the plain row cap, or at `m4` with or
/// without it. Everywhere else — the parameter off, another dtype, the two-output layout, rows
/// past 8, an OUTS4 residual without `m4` — the selection is the one the parameter-off lookup
/// makes.
#[test]
fn mmv_q4k_meta_selects_the_packed_twin() {
    use crate::recorder::{mmv_mrow_variant, MmvO4};
    let mut packed = std::collections::BTreeSet::new();
    let mut fell_back = 0;
    for integrated in [false, true] {
        for &dt in &POLICY_DTYPES {
            for m4 in [false, true] {
                for res in [false, true] {
                    for in_f in [1024usize, 4096] {
                        for rows in 1..=16 {
                            let vk = infr_core::config::VulkanCfg {
                                mmv_m4: m4,
                                ..Default::default()
                            };
                            let pick = |meta| {
                                let o4 = MmvO4 {
                                    q4k_packed_meta: meta,
                                    ..o4_of(integrated)
                                };
                                mmv_mrow_variant(&vk, dt, rows, in_f, res, o4)
                                    .map(|(n, _, outs)| (n, outs))
                            };
                            let (scalar, on) = (pick(false), pick(true));
                            let row_m4 = m4 && rows <= 4;
                            let has_twin = dt == DType::Q4K
                                && rows <= 8
                                && matches!(scalar, Some((_, 4)))
                                && (row_m4 || !res);
                            let at = format!(
                                "{dt:?} integrated={integrated} m4={m4} res={res} \
                                 in_f={in_f} rows={rows}"
                            );
                            if has_twin {
                                let (s, _) = scalar.unwrap();
                                let want = format!("{s}_packed_meta");
                                assert_eq!(
                                    on.map(|(n, outs)| (n.to_string(), outs)),
                                    Some((want, 4)),
                                    "{at}: the parameter did not select the packed twin"
                                );
                                packed.insert((row_m4, res));
                            } else {
                                assert_eq!(
                                    on, scalar,
                                    "{at}: the parameter changed a build with no twin"
                                );
                                if dt == DType::Q4K {
                                    fell_back += 1;
                                }
                            }
                            if let Some((n, _)) = scalar {
                                assert!(
                                    !n.ends_with("_packed_meta"),
                                    "{at}: the parameter off selected {n}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        packed.into_iter().collect::<Vec<_>>(),
        [(false, false), (true, false), (true, true)],
        "the packed twin was not selected for every (m4, res) build it has"
    );
    assert!(fell_back > 0, "no Q4_K lookup without a twin was checked");
}

/// Who gets the packed-metadata build: on by default across every device class (even with
/// `INFR_TUNE_NO_ROWS`), and toggled either way round when `mmv_mrow.q4k_packed_meta` is set.
#[test]
fn mmv_q4k_packed_meta_default_and_overrides() {
    use crate::tuning::tests::fixture_tuning_env;
    const IGPU: &str = "raphael-igpu-amdwin";
    const DGPU: &str = "rx7900xtx-amdwin";
    const INTEL_IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    // A Q4_K decode GEMV that takes the four-output build on both device classes.
    let name = |t: &crate::tuning::Tuning| {
        let vk = infr_core::config::VulkanCfg::default();
        crate::recorder::mmv_mrow_variant(
            &vk,
            DType::Q4K,
            1,
            1024,
            false,
            crate::recorder::MmvO4::of(t),
        )
        .map(|(n, _, _)| n)
    };
    // (fixture, environment layer, the parameter it should resolve to)
    type Case = (&'static str, &'static [(&'static str, &'static str)], bool);
    let cases: [Case; 7] = [
        (IGPU, &[], true),
        (DGPU, &[], true),
        (INTEL_IGPU, &[], true),
        (MX550, &[], true),
        (IGPU, &[("INFR_TUNE_NO_ROWS", "1")], true),
        (
            IGPU,
            &[("INFR_TUNE", "mmv_mrow.q4k_packed_meta=false")],
            false,
        ),
        (
            DGPU,
            &[("INFR_TUNE", "mmv_mrow.q4k_packed_meta=true")],
            true,
        ),
    ];
    for (id, env, want) in cases {
        let t = fixture_tuning_env(id, env);
        assert_eq!(
            t.mmv_q4k_packed_meta, want,
            "{id} {env:?}: resolved parameter"
        );
        let want_name = if want {
            "native_mmv_mrow_q4k_o4_m4_packed_meta"
        } else {
            "native_mmv_mrow_q4k_o4_m4"
        };
        assert_eq!(name(&t), Some(want_name), "{id} {env:?}: selected build");
    }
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
                    |on| crate::gemm::attn_nc_fa_spv(hd, on, 1, 32).map(|(n, _, bm)| (n, bm));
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
        crate::gemm::attn_nc_fa_spv(513, true, 1, 32).map(|(n, _, _)| n),
        None
    );
    assert_eq!(
        crate::gemm::attn_nc_fa_spv(513, false, 1, 32).map(|(n, _, _)| n),
        None
    );
}

/// Compile and execute `g` once over zero-filled buffers, one per bound (non-Internal) tensor,
/// `usage` naming any that need something other than Weights/Activations (KV caches, the
/// positions staging buffer). The refusal tests below only need `lower_op` to run.
fn run_zeroed(be_: &VulkanBackend, g: &Graph, usage: &[(TensorId, BufferUsage)]) -> Result<()> {
    let mut bufs = Vec::new();
    for (i, t) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        let u = match (usage.iter().find(|(u, _)| *u == id), &t.kind) {
            (_, TensorKind::Internal) => continue,
            (Some((_, u)), _) => *u,
            (None, TensorKind::Weight) => BufferUsage::Weights,
            (None, _) => BufferUsage::Activations,
        };
        let d = g.desc(id);
        let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(d.dtype);
        bufs.push((
            id,
            be_.alloc((d.numel() / blk_elems * blk_bytes).max(4), u)?,
        ));
    }
    let mut bind = Bindings::new();
    for (id, b) in &bufs {
        bind.bind(*id, b.as_ref());
    }
    let plan = be_.compile(g)?;
    be_.execute(plan.as_ref(), &bind)
}

/// Assert `res` is an error whose text contains `want`.
fn refused(res: Result<()>, want: &str) {
    let e = res
        .err()
        .unwrap_or_else(|| panic!("expected a refusal naming `{want}`, but it ran"))
        .to_string();
    assert!(e.contains(want), "refused for another reason: {e}");
}

/// Without `shaderFloat16` an f16-weight decode `Linear→Add` must stay unfused: the fused GEMV
/// (`linear_res.comp`) does f16 arithmetic the device was not created with. The pair must still
/// match the host, and the fused kernel must never have been built.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn f16_linear_add_stays_unfused_without_shader_float16() {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.f16 = false;
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    assert!(!be_.caps().f16, "`f16 = false` must clear caps.f16");
    let (in_f, out_f) = (64usize, 32usize);
    let x: Vec<f32> = (0..in_f).map(|i| i as f32 * 0.05 - 1.6).collect();
    let w: Vec<f32> = (0..out_f * in_f).map(|i| (i as f32 * 0.03).sin()).collect();
    let res: Vec<f32> = (0..out_f).map(|i| i as f32 * 0.25 - 4.0).collect();
    let wf16 = infr_testkit::f16_bytes(&w);
    let proj = infr_testkit::ref_linear(
        &x,
        &infr_testkit::dequant_oracle(DType::F16, &wf16),
        1,
        in_f,
        out_f,
    );
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
    let ri = g.input(TensorDesc::new(vec![1, out_f], DType::F32));
    let yi = g.internal(TensorDesc::new(vec![1, out_f], DType::F32));
    let oi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: yi,
        b: ri,
        dst: oi,
        n: out_f as u32,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (wi, wf16),
            (ri, infr_testkit::f32_bytes(&res)),
        ],
        oi,
        out_f,
    );
    for o in 0..out_f {
        let want = proj[o] + res[o];
        assert!(
            (got[o] - want).abs() < 1e-2,
            "linear+add mismatch at {o}: got {} want {want}",
            got[o]
        );
    }
    assert!(
        !be_.shared
            .kernels
            .lock()
            .unwrap()
            .contains_key("linear_res"),
        "the f16 Linear+Add fused onto linear_res.comp on a device without shaderFloat16"
    );
}

/// The int8 decode GEMV's opt-in knobs must never route a shape onto a build that does not
/// exist: `INFR_NO_MMV_M4` (no residual twin outside `m4`) on a fused decode `Linear→Add`, and
/// `mmv_mw.fuse_quant` (Q4_K/Q6_K builds only) on a default-set dtype outside that pair,
/// fused and plain. Each must run and match the host.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn int8_decode_knobs_never_request_a_missing_build() {
    type Knob = fn(&mut infr_core::config::VulkanCfg);
    let cases: [(&str, Knob, DType); 2] = [
        ("mmv_m4 off", |v| v.mmv_m4 = false, DType::Q4K),
        (
            "mmv_mw.fuse_quant",
            |v| v.tune.pin("mmv_mw.fuse_quant", "true"),
            DType::Q2K,
        ),
    ];
    // Above `mmv_mw_choice`'s size floor, so the int8 tier is the one taken.
    let (in_f, out_f) = (2048usize, 1024usize);
    for (name, knob, dt) in cases {
        let mut cfg = crate::test_config();
        knob(&mut cfg.kernels.vulkan);
        let Some(be_) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return; // no GPU — self-skip
        };
        if !be_.caps().i8_dot {
            eprintln!("skip {name}: the int8 decode tier needs packed int8 dot");
            continue;
        }
        let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(dt);
        // 0x00..=0x3F keeps every f16 scale finite and small.
        let wb: Vec<u8> = (0..out_f * in_f / blk_elems * blk_bytes)
            .map(|i| ((i.wrapping_mul(2654435761) >> 7) % 0x40) as u8)
            .collect();
        let x: Vec<f32> = (0..in_f)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
            .collect();
        let res: Vec<f32> = (0..out_f).map(|i| (i % 7) as f32 - 3.0).collect();
        let proj =
            infr_testkit::ref_linear(&x, &infr_testkit::dequant_oracle(dt, &wb), 1, in_f, out_f);
        for fused in [true, false] {
            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
            let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
            let ri = g.input(TensorDesc::new(vec![1, out_f], DType::F32));
            let oi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
            let yi = if fused {
                g.internal(TensorDesc::new(vec![1, out_f], DType::F32))
            } else {
                oi
            };
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: yi,
                m: 1,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            if fused {
                g.push(Op::Add {
                    a: yi,
                    b: ri,
                    dst: oi,
                    n: out_f as u32,
                });
            }
            let got = infr_testkit::run_graph(
                &be_,
                &g,
                &[
                    (xi, infr_testkit::f32_bytes(&x)),
                    (wi, wb.clone()),
                    (ri, infr_testkit::f32_bytes(&res)),
                ],
                oi,
                out_f,
            );
            let want: Vec<f32> = (0..out_f)
                .map(|o| proj[o] + if fused { res[o] } else { 0.0 })
                .collect();
            let rms =
                (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
            let worst = got.iter().zip(&want).fold(0f64, |a, (g, w)| {
                infr_testkit::nan_max64(a, (*g as f64 - *w as f64).abs())
            });
            assert!(
                worst / rms < 2e-2,
                "{name} {dt:?} fused={fused}: {:.2e} of the output RMS off the host",
                worst / rms
            );
        }
    }
}

/// `Op::QkNormRope` shapes no kernel serves are refused by name: a strided `x` together with
/// frequency factors (the strided builds take none), and a head wider than the kernels'
/// shared head buffer. The neighbouring shapes — strided without factors, a head exactly at
/// the bound — still run.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn qk_norm_rope_unservable_shapes_are_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let run = |hd: usize, strided: bool, ff: bool| {
        let nh = 2usize;
        let x_stride = if strided { 2 * nh * hd } else { 0 };
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![2 * nh * hd], DType::F32));
        let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let f = ff.then(|| g.weight(TensorDesc::new(vec![hd / 2], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![nh * hd], DType::F16));
        g.push(Op::QkNormRope {
            x,
            weight: w,
            positions: pos,
            dst,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            eps: 1e-6,
            freq_factors: f,
            x_stride: x_stride as u32,
        });
        run_zeroed(&be_, &g, &[])
    };
    let max = QK_NORM_ROPE_MAX_HD as usize;
    run(64, true, false).expect("strided x without factors must run");
    run(64, false, true).expect("factors without a stride must run");
    run(max, false, false).expect("a head at the bound must run");
    refused(run(64, true, true), "both x_stride and freq_factors");
    refused(run(max + 64, false, false), "exceeds the kernel's");
}

/// The record-once `_dyn` rope kernels without a ring row mapping (`rope_f16_dyn`, the
/// interleaved `qk_norm_rope`) must not take a fused K write into a cache a sliding-window
/// attention reads: once the position outran a ring's rows they would write past it. Refused
/// by name; the same graphs over a causal (full-context) cache still record and run.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn record_once_rope_into_a_ring_cache_is_refused() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd, rows) = (2usize, 1usize, 64usize, 4usize);
    let run = |interleaved: bool, mask: AttnMask| {
        let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
        let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
        let mut g = Graph::new();
        let pos = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(f16d(rows * nkv * hd));
        let vc = g.input(f16d(rows * nkv * hd));
        let q = g.input(f32d(nh * hd));
        let q16 = g.internal(f16d(nh * hd));
        let k16 = g.internal(f16d(nkv * hd));
        let dst = g.output(f32d(nh * hd));
        if interleaved {
            let kx = g.input(f32d(2 * nkv * hd));
            let kw = g.weight(f32d(hd));
            g.push(Op::QkNormRope {
                x: kx,
                weight: kw,
                positions: pos,
                dst: k16,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: None,
                x_stride: (2 * nkv * hd) as u32,
            });
        } else {
            let kx = g.input(f32d(nkv * hd));
            g.push(Op::Rope {
                x: kx,
                positions: pos,
                dst: k16,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e4,
                freq_factors: None,
                x_stride: 0,
                neox: false,
                backward: false,
            });
        }
        g.push(Op::WriteKv {
            src: k16,
            cache: kc,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: 0,
        });
        g.push(Op::Rope {
            x: q,
            positions: pos,
            dst: q16,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            neox: false,
            backward: false,
        });
        g.push(Op::Attention {
            q: q16,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        assert!(
            decode_eligible(&be_, &g),
            "the graph must take the record-once replay path"
        );
        run_zeroed(
            &be_,
            &g,
            &[
                (pos, BufferUsage::Staging),
                (kc, BufferUsage::KvCache),
                (vc, BufferUsage::KvCache),
            ],
        )
    };
    for interleaved in [false, true] {
        run(interleaved, AttnMask::Causal).unwrap_or_else(|e| {
            panic!("interleaved={interleaved}: a full-context cache must still run: {e}")
        });
        refused(
            run(interleaved, AttnMask::SlidingWindow(2)),
            "sliding-window ring KV cache",
        );
    }
}

/// Kernel limits that used to be debug-only assertions are refused by name from `lower_op`,
/// in a release build too: the DeltaNet key head, the chunked-split prep step, the GPU
/// sampler's top-k range, a Q8_0 KV row that is not whole blocks, a non-f16 MLA latent cache,
/// and a byte copy between dtypes. Each limit's admissible neighbour still runs.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn op_limits_are_refused_by_name() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let f32d = |d: Vec<usize>| TensorDesc::new(d, DType::F32);

    // DeltaNet: key head width.
    let deltanet = |rows: usize, kd: usize| {
        let (nv, nk, vd) = (1usize, 1usize, 32usize);
        let mut g = Graph::new();
        let q = g.input(f32d(vec![rows, nk * kd]));
        let k = g.input(f32d(vec![rows, nk * kd]));
        let v = g.input(f32d(vec![rows, nv * vd]));
        let b = g.input(f32d(vec![rows, nv]));
        let a = g.input(f32d(vec![rows, nv]));
        let a_coef = g.weight(f32d(vec![nv]));
        let dt_bias = g.weight(f32d(vec![nv]));
        let state = g.input(f32d(vec![nv * kd * vd]));
        let dst = g.output(f32d(vec![rows, nv * vd]));
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows: rows as u32,
            n_vhead: nv as u32,
            n_khead: nk as u32,
            head_k: kd as u32,
            head_v: vd as u32,
            eps: 1e-6,
            src_stride: 0,
        });
        run_zeroed(&be_, &g, &[])
    };
    deltanet(1, DN_MAX_KD).expect("a key head at the bound must run");
    refused(deltanet(1, DN_MAX_KD + 1), "Op::DeltaNet head_k");
    // A chunked batch on a key head that is not whole prep steps: the coopmat chunked-split
    // path refuses it, the other chunked paths serve it.
    let odd = DN_MAX_KD - DN_PREP_KSTEP / 2;
    if be_.caps().f16_coopmat() {
        refused(deltanet(2, odd), "chunked-split prep pass");
    } else {
        deltanet(2, odd).expect("no chunked-split path here: the monolithic kernel serves it");
    }

    // Sample: the GPU sampler's top-k range.
    let sample = |top_k: u32| {
        let n = 1024usize;
        let mut g = Graph::new();
        let x = g.input(f32d(vec![n]));
        let u = g.input(f32d(vec![1]));
        let dst = g.output(TensorDesc::new(vec![1], DType::I32));
        g.push(Op::Sample {
            x,
            u,
            dst,
            n: n as u32,
            top_k,
            temp: 1.0,
            top_p: 1.0,
        });
        run_zeroed(&be_, &g, &[])
    };
    let kmax = crate::gemm::SAMPLE_KMAX as u32;
    sample(2).expect("top_k 2 must run");
    sample(kmax).expect("top_k at the bound must run");
    refused(sample(kmax + 1), "Op::Sample top_k");
    refused(sample(1), "Op::Sample top_k");

    // WriteKv into a Q8_0 cache: whole blocks per row.
    let q8_block = infr_core::decode_spec::block_layout(DType::Q8_0).0;
    let write_q8 = |rs: usize| {
        let rows_cap = 4usize;
        let mut g = Graph::new();
        let src = g.input(f32d(vec![rs]));
        let cache = g.input(TensorDesc::new(vec![rows_cap * rs], DType::Q8_0));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: rs as u32,
            pos: 1,
        });
        run_zeroed(&be_, &g, &[(cache, BufferUsage::KvCache)])
    };
    write_q8(2 * q8_block).expect("a whole-block Q8_0 row must run");
    refused(write_q8(q8_block + q8_block / 2), "multiple of the");

    // Mla: the latent cache must be f16.
    let mla = |cache_dt: DType| {
        let (rows, n_head, kv_lora, rope, nope, vd) = (1usize, 1, 8usize, 4usize, 2usize, 2);
        let key_len = kv_lora + rope;
        let mut g = Graph::new();
        let q = g.input(f32d(vec![rows, n_head, nope + rope]));
        let k_cache = g.input(TensorDesc::new(vec![rows, key_len], cache_dt));
        let wk_b = g.weight(f32d(vec![n_head, kv_lora, nope]));
        let wv_b = g.weight(f32d(vec![n_head, kv_lora, vd]));
        let dst = g.output(f32d(vec![rows, n_head, vd]));
        g.push(Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows: rows as u32,
            kv_len: rows as u32,
            n_head: n_head as u32,
            q_head_dim: (nope + rope) as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: nope as u32,
            qk_rope_dim: rope as u32,
            v_head_dim: vd as u32,
            scale: 1.0,
            mask: AttnMask::Causal,
            pos: 0,
            theta: 10000.0,
            freq_factors: None,
            key_bias: None,
        });
        run_zeroed(&be_, &g, &[])
    };
    mla(DType::F16).expect("an f16 latent cache must run");
    refused(mla(DType::F32), "latent cache must be F16");

    // Copy: only identity copies and F32→F16 convert.
    let copy = |sdt: DType, ddt: DType| {
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![8], sdt));
        let dst = g.output(TensorDesc::new(vec![8], ddt));
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst,
            dst_off: 0,
            n: 8,
        });
        run_zeroed(&be_, &g, &[])
    };
    copy(DType::F16, DType::F16).expect("an identity copy must run");
    copy(DType::F32, DType::F16).expect("the F32→F16 conversion must run");
    refused(copy(DType::F16, DType::F32), "Op::Copy F16→F32");
    refused(copy(DType::I32, DType::F32), "Op::Copy I32→F32");
}

/// The one shape `quant_linear` keeps off the tiled GEMMs: a weight at the u32 addressing cap
/// (`bda_weight_breaches`, lowered here through `bda_chunk_elems`). A grid past the x limit is
/// not one of them any more: those GEMMs record through `dispatch_wide`.
#[test]
fn tiled_gemms_refuse_only_a_breaching_weight() {
    let (dt, in_f, out_f) = (DType::Q8_0, 256, 128);
    let mut vk = infr_core::config::Config::default().kernels.vulkan;
    assert!(!crate::recorder::bda_weight_breaches(dt, in_f, out_f, &vk));
    vk.bda_chunk_elems = Some((in_f * out_f) as u64);
    assert!(crate::recorder::bda_weight_breaches(dt, in_f, out_f, &vk));
}

/// Lowers a Q8_0 `Linear` of 16 outputs (Qwen3.5's `ssm_alpha`) at 34 and 33 rows and reads
/// back the dispatches the recorder was asked for: with `mmv_mrow.untiled_int8` on, the int8
/// multi-row GEMV runs once per chunk of `mmv_mrow.max_m` rows (two full chunks and a tail
/// of two and of one row), each with the grid and the build `mmv_mrow_variant` gives its row
/// count; with it off, no such dispatch is recorded. The route is the `Linear`'s own lowering,
/// so a predicate that returns no chunk fails here, not only in `untiled_int8_chunk`'s tests.
#[test]
#[ignore = "requires a Vulkan GPU with an accelerated int8 dot"]
fn an_untiled_q8_linear_dispatches_the_int8_gemv_in_chunks() {
    let (dt, in_f, out_f) = (DType::Q8_0, 1024usize, 16usize);
    let w: Vec<f32> = (0..in_f * out_f)
        .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
        .collect();
    let wq = q8_0(&w);
    let x: Vec<f32> = (0..34 * in_f).map(|i| (i as f32 * 0.013).cos()).collect();
    for untiled_int8 in [true, false] {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("mmv_mrow.min_elems", "0");
        cfg.kernels.vulkan.tune.pin("mmv_mrow.min_m", "2");
        // The fp32 K-quant tile's demotion would otherwise take the route off, and the chunk
        // and build names below assume the m16 band's height.
        cfg.kernels.vulkan.tune.pin("gemm.kq_fma", "false");
        cfg.kernels.vulkan.tune.pin("mmv_mrow.max_m", "16");
        cfg.kernels.vulkan.tune.pin(
            "mmv_mrow.untiled_int8",
            if untiled_int8 { "true" } else { "false" },
        );
        let Some(be_) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        if !be_.caps().i8_dot {
            eprintln!("skip: device lacks accelerated int8 dot");
            return;
        }
        let o4 = crate::recorder::MmvO4::of(be_.tuning());
        for (m, tail) in [(34usize, 2usize), (33, 1)] {
            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
            let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
            let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: yi,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let xb = be_.alloc(m * in_f * 4, BufferUsage::Activations).unwrap();
            be_.upload(xb.as_ref(), bytemuck::cast_slice(&x[..m * in_f]))
                .unwrap();
            let wb = be_.alloc(wq.len(), BufferUsage::Weights).unwrap();
            be_.upload(wb.as_ref(), &wq).unwrap();
            let yb = be_.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xi, xb.as_ref());
            bind.bind(wi, wb.as_ref());
            bind.bind(yi, yb.as_ref());
            let (res, grids) =
                crate::recorder::capture_test_grids(|| be_.execute(plan.as_ref(), &bind));
            res.unwrap();
            let got: Vec<_> = grids
                .iter()
                .filter(|(name, _)| name.starts_with("native_mmv_mrow"))
                .collect();
            if !untiled_int8 {
                assert!(got.is_empty(), "m = {m}: {got:?} with the route off");
                continue;
            }
            let want: Vec<(&str, [u32; 3])> = [16, 16, tail]
                .into_iter()
                .map(|rows| {
                    let (name, _, outs) = crate::recorder::mmv_mrow_variant(
                        &be_.cfg().kernels.vulkan,
                        dt,
                        rows,
                        in_f,
                        false,
                        o4,
                    )
                    .expect("an int8 build for every chunk's row count");
                    (name, [(out_f as u32).div_ceil(outs), 1, 1])
                })
                .collect();
            assert_eq!(
                got.iter().map(|&&(n, g)| (n, g)).collect::<Vec<_>>(),
                want,
                "m = {m}: chunk dispatches"
            );
            // The full chunks are the m16 build, the tail is not.
            assert!(
                want[0].0.ends_with("m16") && want[1].0 == want[0].0,
                "{want:?}"
            );
            assert!(!want[2].0.ends_with("m16"), "{want:?}");
        }
    }
}

/// Plan 23 S5i GPU verification on a real int8 MoE prefill:
/// 1. `Op::MoeRoute` + `Op::MoeFfn` with an F32 router (`linear_f32r*`) and Q4_K int8 experts
///    reports `mixed == false`, `router == [Math::F32]`, `linear` strictly Int8, zero
///    conflicts, and every dispatch tag passes `precision_table::check_tag`.
/// 2. Adding a dense F32 `Op::Linear` (running the exact same `linear_f32r*` kernel!) to the
///    same int8 phase files it as an F32-stored Linear (`f32_weight`), not as the router, and
///    reports `mixed == false` while still passing `check_tag`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn router_exemption_in_int8_moe_phase() {
    use infr_core::precision::{Math, MathClass, Phase};
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("quant_q8.experts_hi", "false");
    let Some(be_) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    if !be_.caps().i8_dot {
        eprintln!("skip: device lacks accelerated int8 dot (experts would not run int8)");
        return;
    }
    let (rows, ne, nff, n_expert, n_used) = (32usize, 256usize, 256usize, 4usize, 2usize);
    let fill = |n: usize, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * seed + 0.13).sin()) * 0.25)
            .collect()
    };
    let x = fill(rows * ne, 0.07);
    let r_f32 = fill(n_expert * ne, 0.11);
    let (gq, uq, dq) = (
        q4k(&fill(n_expert * nff * ne, 0.17)),
        q4k(&fill(n_expert * nff * ne, 0.23)),
        q4k(&fill(n_expert * ne * nff, 0.29)),
    );
    let dense_w_f32 = fill(n_expert * ne, 0.31);

    let run_case = |with_dense_f32: bool| -> (
        infr_core::precision::PrecisionReport,
        Vec<infr_core::precision::DispatchTag>,
    ) {
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("quant_q8.experts_hi", "false");
        let be_ = VulkanBackend::new_with(std::sync::Arc::new(cfg)).expect("GPU checked above");
        be_.record_precision();
        be_.op_phase(Phase::Prefill);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let route_ids = g.output(TensorDesc::new(vec![rows, n_used], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeRoute {
            router_x: xi,
            router: ri,
            exp_probs_b: None,
            dst_ids: route_ids,
            dst_scores: None,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            gating: infr_core::graph::MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        });
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gi,
            up_exps: ui,
            down_exps: di,
            down_scale: None,
            fused_gate_up: false,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let dense_pair = with_dense_f32.then(|| {
            let dwi = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
            let dyi = g.output(TensorDesc::new(vec![rows, n_expert], DType::F32));
            g.push(Op::Linear {
                x: xi,
                weight: dwi,
                dst: dyi,
                m: rows as u32,
                in_f: ne as u32,
                out_f: n_expert as u32,
                w_off: 0,
            });
            (dwi, dyi)
        });
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(bytemuck::cast_slice(&r_f32), BufferUsage::Weights);
        let (gb, ub, db) = (
            mk(&gq, BufferUsage::Weights),
            mk(&uq, BufferUsage::Weights),
            mk(&dq, BufferUsage::Weights),
        );
        let route_ids_b = be_
            .alloc(rows * n_used * 4, BufferUsage::Activations)
            .unwrap();
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let dense_bufs = dense_pair.map(|(dwi, dyi)| {
            let dwb = mk(bytemuck::cast_slice(&dense_w_f32), BufferUsage::Weights);
            let dyb = be_
                .alloc(rows * n_expert * 4, BufferUsage::Activations)
                .unwrap();
            (dwi, dwb, dyi, dyb)
        });
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        for (t, b) in [
            (xi, &xb),
            (ri, &rb),
            (gi, &gb),
            (ui, &ub),
            (di, &db),
            (route_ids, &route_ids_b),
            (yi, &yb),
        ] {
            bind.bind(t, b.as_ref());
        }
        if let Some((dwi, ref dwb, dyi, ref dyb)) = dense_bufs {
            bind.bind(dwi, dwb.as_ref());
            bind.bind(dyi, dyb.as_ref());
        }
        be_.execute(plan.as_ref(), &bind).unwrap();
        (be_.precision(), be_.precision_log().tags())
    };

    // 1. Int8 experts + F32 router -> NOT mixed.
    let (clean, clean_tags) = run_case(false);
    eprintln!("clean int8 MoE + f32 router:\n{clean}");
    assert!(clean.prefill.untagged.is_empty(), "{clean}");
    assert!(clean.prefill.inconsistent.is_empty(), "{clean}");
    assert!(clean.prefill.conflicts.is_empty(), "{clean}");
    assert_eq!(clean.prefill.router, vec![Math::F32], "{clean}");
    assert!(
        !clean.prefill.linear.is_empty()
            && clean
                .prefill
                .linear
                .iter()
                .all(|m| m.class() == MathClass::Int8),
        "expected strictly Int8 experts: {clean}"
    );
    assert!(
        !clean.prefill.mixed(),
        "int8 experts + f32 router must not be mixed: {clean}"
    );
    for t in clean_tags.iter().filter(|t| t.kernel != "zero_fill") {
        crate::precision_table::check_tag(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }

    // 2. Adding a dense F32 Linear on the same kernel -> exempt as F32-stored, not mixed.
    let (with_dense, dense_tags) = run_case(true);
    eprintln!("int8 MoE + f32 router + f32 dense Linear:\n{with_dense}");
    assert!(with_dense.prefill.untagged.is_empty(), "{with_dense}");
    assert!(with_dense.prefill.inconsistent.is_empty(), "{with_dense}");
    assert!(with_dense.prefill.conflicts.is_empty(), "{with_dense}");
    assert!(
        !with_dense.prefill.mixed(),
        "a dense Linear over an F32-stored weight must not mix the int8 phase: {with_dense}"
    );
    let router_tag = dense_tags
        .iter()
        .find(|t| t.role == infr_core::precision::OpRole::Router && t.prec.is_some())
        .expect("router dispatch tag");
    let dense_f32_tag = dense_tags
        .iter()
        .find(|t| t.op == "Linear" && t.prec.is_some())
        .expect("dense f32 Linear dispatch tag");
    assert!(router_tag.router_row && router_tag.is_router_exempt());
    assert_eq!(dense_f32_tag.role, infr_core::precision::OpRole::Linear);
    assert!(dense_f32_tag.router_row && !dense_f32_tag.is_router_exempt());
    assert!(dense_f32_tag.is_f32_weight_exempt());
    assert_eq!(
        with_dense.prefill.f32_weight,
        vec![dense_f32_tag.kernel],
        "{with_dense}"
    );
    assert_eq!(
        dense_f32_tag.kernel, router_tag.kernel,
        "dense f32 Linear must dispatch the exact same router-marked kernel"
    );
    for t in dense_tags.iter().filter(|t| t.kernel != "zero_fill") {
        crate::precision_table::check_tag(t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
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
    use infr_core::graph::Op;
    use infr_core::AttnMask;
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
            eprintln!("skip: the {arm} arm needs f16 cooperative matrices");
            continue;
        }
        let kernels = |mtp_verify: bool| -> Vec<&'static str> {
            let n = rows * nh * hd;
            let mut g = Graph::new();
            g.mtp_verify = mtp_verify;
            let qin = g.input(TensorDesc::new(vec![n], DType::F32));
            let q = g.internal(TensorDesc::new(vec![n], DType::F16));
            let kc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
            let vc = g.input(TensorDesc::new(vec![cap * nkv * hd], DType::F16));
            let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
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
