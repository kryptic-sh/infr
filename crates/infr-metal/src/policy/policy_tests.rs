use super::*;

#[test]
fn deltanet_picks_only_an_exact_lane_width() {
    for (i, kpl) in DELTANET_KPL.iter().enumerate() {
        assert_eq!(deltanet_kpl_index(kpl * 32), Some(i));
    }
    // Multiples of 32 between the instantiations: each would have run the 8-per-lane kernel.
    for kd in [96, 160, 192, 224] {
        assert_eq!(deltanet_kpl_index(kd), None, "head_k {kd}");
    }
    for kd in [0, 16, 100, 288, 512] {
        assert_eq!(deltanet_kpl_index(kd), None, "head_k {kd}");
    }
}

/// One past the highest KV row `kernel` reads, by walking the shader's own loops (no
/// sliding window: a window only raises where the loops start). The cooperative kernel is
/// walked at all three of its KV step widths (64, 128, 256).
fn simulated_rows_read(kernel: FlashKernel, pos: usize, rows: usize) -> usize {
    let mut end = 0;
    let mut r0 = 0;
    match kernel {
        FlashKernel::Single => {
            // attnflash_f16kv: full tiles step 16-row blocks while `j0 <= abs_max`; a partial
            // tile runs per query up to `abs`.
            while r0 + 8 <= rows {
                let abs_max = pos + r0 + 7;
                let mut j0 = 0;
                while j0 <= abs_max {
                    end = end.max(j0 + 16);
                    j0 += 16;
                }
                r0 += 8;
            }
            for ti in r0..rows {
                end = end.max(pos + ti + 1);
            }
        }
        FlashKernel::Coop => {
            for c in [64, 128, 256] {
                let mut r0 = 0;
                while r0 < rows {
                    let abs_max = pos + (rows - 1).min(r0 + 7);
                    let mut ic = 0;
                    while ic <= abs_max {
                        // K: fragments starting at or before the newest key.
                        for f in 0..c / 8 {
                            if ic + 8 * f <= abs_max {
                                end = end.max(ic + 8 * f + 8);
                            }
                        }
                        // V: `nblk` 8-row blocks.
                        let nblk = (c / 8).min((abs_max - ic) / 8 + 1);
                        end = end.max(ic + 8 * nblk);
                        ic += c;
                    }
                    r0 += 8;
                }
            }
        }
    }
    end
}

/// `flash_kv_rows_read` is the exact read extent: never short of a row the loops touch (that
/// would admit a launch reading past the buffer), never past one (that would refuse a launch
/// that fits).
#[test]
fn flash_reads_match_the_kernel_loops() {
    for kernel in [FlashKernel::Single, FlashKernel::Coop] {
        for pos in 0..600 {
            for rows in 1..=40 {
                assert_eq!(
                    flash_kv_rows_read(kernel, pos, rows),
                    simulated_rows_read(kernel, pos, rows),
                    "{kernel:?} pos {pos} rows {rows}"
                );
            }
        }
    }
    // The `attention_flash_hd72_matches_reference` shape: the single-simdgroup kernel's last
    // full tile ends at key 134 and its 16-row block runs to row 143, past a 136-row cache.
    assert_eq!(flash_kv_rows_read(FlashKernel::Single, 119, 17), 144);
    assert!(!flash_kv_reads_fit(FlashKernel::Single, 119, 17, 136));
    assert!(flash_kv_reads_fit(FlashKernel::Coop, 119, 17, 136));
    // A partial last tile stops at its newest key: 17 rows from 0 read 17, not 32.
    assert!(flash_kv_reads_fit(FlashKernel::Single, 0, 17, 17));
}

/// The prefill chunks, `(pos, rows)`, of a `p`-token prompt at chunk height `ubatch`.
fn chunks(p: usize, ubatch: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..p)
        .step_by(ubatch)
        .map(move |pos| (pos, ubatch.min(p - pos)))
}

/// A one-shot run sizes its cache at `prompt + max_new + 1` rows; padded to `KV_ROW_ALIGN`,
/// every prefill chunk fits both flash kernels whatever the reply length — including the
/// short replies (TTFT, `-n 0`) where the cache ends within a block of the prompt.
#[test]
fn a_padded_cache_holds_every_flash_read() {
    for p in 1usize..=600 {
        for max_new in 0..=16 {
            let cap = (p + max_new + 1).next_multiple_of(KV_ROW_ALIGN);
            for ubatch in [8, 64, 512] {
                for (pos, rows) in chunks(p, ubatch) {
                    for kernel in [FlashKernel::Single, FlashKernel::Coop] {
                        assert!(
                            flash_kv_reads_fit(kernel, pos, rows, cap),
                            "{kernel:?}: prompt {p}, max_new {max_new}, chunk {pos}+{rows}, \
                                 cache {cap}"
                        );
                    }
                }
            }
        }
    }
}

fn shape(f16: bool, rows: usize, nh: usize, kv_len: usize, hd: usize) -> AttnShape {
    AttnShape {
        f16,
        rows,
        n_head: nh,
        n_kv: nh,
        kv_len,
        head_dim: hd,
        pos: kv_len - rows,
        window: 0,
        cap_rows: 0,
        kv_cap_rows: kv_len.next_multiple_of(KV_ROW_ALIGN),
    }
}

fn pick(s: AttnShape, usable: impl Fn(AttnPipe) -> bool) -> AttnKernel {
    select_attention(&s, |p| Ok::<bool, ()>(usable(p))).unwrap()
}

fn any(_: AttnPipe) -> bool {
    true
}

#[test]
fn wide_f16_prefill_takes_flash_per_head_size() {
    for hd in [64, 128, 256] {
        assert_eq!(
            pick(shape(true, 512, 32, 512, hd), any),
            AttnKernel::Flash2,
            "hd {hd}"
        );
    }
    assert_eq!(pick(shape(true, 512, 32, 512, 72), any), AttnKernel::Flash);
    // A quantised cache reads the f16 dequant scratch, padded the same way.
    assert_eq!(
        pick(shape(true, 100, 32, 300, 128), any),
        AttnKernel::Flash2
    );
    // Without its pipeline the cooperative kernel's head sizes up to 128 fall back to the
    // single-simdgroup one; hd 256 has none and leaves flash.
    let no_flash2 =
        |p| p != AttnPipe::Flash2 && p != AttnPipe::Flash2C128 && p != AttnPipe::Flash2C256;
    assert_eq!(
        pick(shape(true, 512, 32, 512, 128), no_flash2),
        AttnKernel::Flash
    );
    assert_eq!(
        pick(shape(true, 512, 32, 512, 256), no_flash2),
        AttnKernel::Vec
    );
}

/// The read-fit gate: an exactly-sized buffer refuses the kernel whose blocks run past it.
#[test]
fn flash_needs_the_rows_it_reads() {
    let exact = |mut s: AttnShape| {
        s.kv_cap_rows = s.kv_len;
        s
    };
    // hd 72 (single-simdgroup only), 17 rows at pos 119: reads to row 143.
    assert_eq!(pick(shape(true, 17, 8, 136, 72), any), AttnKernel::Flash);
    assert_eq!(
        pick(exact(shape(true, 17, 8, 136, 72)), any),
        AttnKernel::Split32
    );
    // hd 128, 129 rows from 0: the cooperative kernel reads to 136, the single one to 129.
    assert_eq!(pick(shape(true, 129, 8, 129, 128), any), AttnKernel::Flash2);
    assert_eq!(
        pick(exact(shape(true, 129, 8, 129, 128)), any),
        AttnKernel::Flash
    );
    // hd 256 has no single-simdgroup flash: it leaves flash entirely.
    assert_eq!(
        pick(exact(shape(true, 129, 8, 129, 256)), any),
        AttnKernel::Vec
    );
}

#[test]
fn wrapped_swa_ring_takes_cooperative_flash_when_aligned_and_wide_enough() {
    let wrapped = |rows, nh, hd, pos, window, cap_rows| AttnShape {
        f16: true,
        rows,
        n_head: nh,
        n_kv: nh,
        kv_len: pos + rows,
        head_dim: hd,
        pos,
        window,
        cap_rows,
        kv_cap_rows: cap_rows,
    };
    // Aligned to 64 and wide enough for the live key span (512 + 512 - 1 = 1023 <= 1024).
    for hd in [64, 128, 256] {
        assert_eq!(
            pick(wrapped(512, 4, hd, 16384, 512, 1024), any),
            AttnKernel::Flash2,
            "hd {hd}"
        );
    }
    // C128 four-row prefill requires rows * n_head >= 256 on wrapped rings; it takes Flash2C128
    // when aligned to 128, and falls back to Flash2 (C=64) when aligned only to 64.
    assert_eq!(
        pick(wrapped(4, 64, 128, 16384, 512, 1024), any),
        AttnKernel::Flash2C128
    );
    assert_eq!(
        pick(wrapped(4, 64, 128, 16384, 512, 576), any),
        AttnKernel::Flash2
    );
    // Wrapped 4-row launches below 256 rows*heads stay on Vec across all head sizes.
    for hd in [64, 128, 256] {
        assert_eq!(
            pick(wrapped(4, 16, hd, 16384, 512, 1024), any),
            AttnKernel::Vec,
            "wrapped 4x16 hd {hd}"
        );
    }
    // Exact-capacity slot reuse: lo_call = 162, live_span = 289 - 162 = 127 <= 128.
    assert_eq!(
        pick(wrapped(32, 8, 256, 257, 96, 128), any),
        AttnKernel::Flash2
    );
    // Wrapped rings require rows * n_head >= 256; narrower wrapped launches stay on Vec while
    // the same shape unwrapped still takes Flash2. Use cap_rows=1024 so live_span fits for both.
    assert!(flash_coop_ring_fits(4096, 32, 512, 64, 1024, 1024));
    assert_eq!(
        pick(wrapped(32, 4, 256, 4096, 512, 1024), any),
        AttnKernel::Vec
    );
    assert_eq!(
        pick(wrapped(64, 4, 256, 4096, 512, 1024), any),
        AttnKernel::Flash2
    );
    assert_eq!(
        pick(wrapped(32, 4, 256, 64, 512, 1024), any),
        AttnKernel::Flash2
    );
    // Non-cooperative head dim (72) never uses a wrapped ring on single-simdgroup flash.
    assert_eq!(
        pick(wrapped(32, 8, 72, 16384, 512, 1024), any),
        AttnKernel::Split32
    );
}

#[test]
fn wrapped_ring_refuses_flash_when_causal_unaligned_or_too_small() {
    let wrapped = |rows, nh, hd, pos, window, cap_rows, buf_rows| AttnShape {
        f16: true,
        rows,
        n_head: nh,
        n_kv: nh,
        kv_len: pos + rows,
        head_dim: hd,
        pos,
        window,
        cap_rows,
        kv_cap_rows: buf_rows,
    };
    // Full causal (window = 0): live_span > cap_rows.
    assert_eq!(
        pick(wrapped(17, 16, 256, 520, 0, 256, 256), any),
        AttnKernel::Vec
    );
    // Unaligned capacity (200 % 64 != 0).
    assert_eq!(
        pick(wrapped(17, 16, 256, 520, 64, 200, 200), any),
        AttnKernel::Vec
    );
    // Too small for live key span: lo_call = 258 - 96 = 162, live_span = 291 - 162 = 129 > 128.
    assert_eq!(
        pick(wrapped(34, 8, 256, 257, 96, 128, 128), any),
        AttnKernel::Vec
    );
    // Bound buffer smaller than logical ring capacity.
    assert_eq!(
        pick(wrapped(32, 8, 256, 257, 96, 128, 127), any),
        AttnKernel::Vec
    );
    // Direct helper check for zero kv_block.
    assert!(!flash_coop_ring_fits(520, 17, 64, 0, 256, 256));
}

#[test]
fn wrapped_swa_ring_never_takes_gqa_split_flash_and_plain_causal_cache_does() {
    let wrapped_swa = AttnShape {
        f16: true,
        rows: 8,
        n_head: 32,
        n_kv: 8,
        kv_len: 4104,
        head_dim: 64,
        pos: 4096,
        window: 512,
        cap_rows: 1024,
        kv_cap_rows: 1024,
    };
    assert_eq!(pick(wrapped_swa, any), AttnKernel::Flash2);

    let plain_causal = AttnShape {
        f16: true,
        rows: 8,
        n_head: 32,
        n_kv: 8,
        kv_len: 4104,
        head_dim: 64,
        pos: 4096,
        window: 0,
        cap_rows: 0,
        kv_cap_rows: 4104,
    };
    assert_eq!(
        pick(plain_causal, any),
        AttnKernel::Flash2Gqa {
            n_splits: attn_gqa_splits(&plain_causal)
        }
    );
}

#[test]
fn four_row_launches_take_the_c128_flash_only_where_it_runs() {
    let no_gqa = |p| p != AttnPipe::Flash2Gqa;
    assert_eq!(
        pick(shape(true, 4, 16, 4096, 128), no_gqa),
        AttnKernel::Flash2C128
    );
    let no_c128 = |p| p != AttnPipe::Flash2Gqa && p != AttnPipe::Flash2C128;
    assert_eq!(
        pick(shape(true, 4, 16, 4096, 128), no_c128),
        AttnKernel::Flash2
    );
    // No cooperative pipeline at all: 64 head-rows is not a wide launch, so no flash.
    let no_flash2 =
        |p| p != AttnPipe::Flash2Gqa && p != AttnPipe::Flash2 && p != AttnPipe::Flash2C128;
    assert_eq!(
        pick(shape(true, 4, 16, 4096, 128), no_flash2),
        AttnKernel::Vec
    );
    // Eight rows never ask for the C128 pipeline, so a device never builds it for them.
    let asked = std::cell::Cell::new(false);
    let k = pick(shape(true, 8, 16, 4096, 128), |p| {
        asked.set(asked.get() || p == AttnPipe::Flash2C128);
        p != AttnPipe::Flash2Gqa
    });
    assert_eq!(k, AttnKernel::Flash2);
    assert!(
        !asked.get(),
        "non-four-row shapes must not build the C128 pipeline"
    );
}

#[test]
fn deep_wide_f16_prefill_takes_c256_flash_and_degrades_cleanly() {
    let deep = |rows: usize, nh: usize, nkv: usize, pos: usize, hd: usize, window: usize| {
        let kv_len = pos + rows;
        AttnShape {
            f16: true,
            rows,
            n_head: nh,
            n_kv: nkv,
            kv_len,
            head_dim: hd,
            pos,
            window,
            cap_rows: 0,
            kv_cap_rows: kv_len.next_multiple_of(KV_ROW_ALIGN),
        }
    };
    let check_not_asked = |s: AttnShape, want: AttnKernel, msg: &str| {
        let asked = std::cell::Cell::new(false);
        let got = pick(s, |p| {
            asked.set(asked.get() || p == AttnPipe::Flash2C256);
            true
        });
        assert_eq!(got, want, "{msg}");
        assert!(!asked.get(), "{msg}: must not query Flash2C256");
    };

    // Constants match attention.metal and the chosen M3 Pro crossovers.
    assert_eq!(ATTN_FLASH2_C256_KV_BLOCK, 256);
    assert_eq!(ATTN_FLASH2_C256_MIN_ROWS, 256);
    assert_eq!(ATTN_FLASH2_C256_HD64_MIN_KV, 4096);
    assert_eq!(ATTN_FLASH2_C256_HD128_MIN_KV, 8192);

    // hd=64 threshold: pos + rows / 2 >= 4096 takes C=256; 4095 does not query it.
    assert_eq!(
        pick(deep(256, 4, 1, 3968, 64, 0), any),
        AttnKernel::Flash2C256
    );
    check_not_asked(
        deep(256, 4, 1, 3967, 64, 0),
        AttnKernel::Flash2,
        "hd=64 avg_prefix 4095",
    );
    // hd=128 threshold: pos + rows / 2 >= 8192 takes C=256; 8191 does not query it.
    assert_eq!(
        pick(deep(256, 4, 1, 8064, 128, 0), any),
        AttnKernel::Flash2C256
    );
    check_not_asked(
        deep(256, 4, 1, 8063, 128, 0),
        AttnKernel::Flash2,
        "hd=128 avg_prefix 8191",
    );
    check_not_asked(
        deep(512, 16, 8, 4096, 128, 0),
        AttnKernel::Flash2,
        "hd=128 at d4096",
    );
    // hd=256 never takes or queries C=256.
    check_not_asked(
        deep(512, 4, 1, 16384, 256, 0),
        AttnKernel::Flash2,
        "hd=256 at d16384",
    );
    // Launches below MIN_ROWS (e.g. 255 or 16) never take or query C=256.
    check_not_asked(
        deep(255, 8, 2, 16384, 64, 0),
        AttnKernel::Flash2,
        "rows=255 deep causal",
    );
    check_not_asked(
        deep(16, 32, 8, 16384, 64, 0),
        AttnKernel::Flash2Gqa {
            n_splits: attn_gqa_splits(&deep(16, 32, 8, 16384, 64, 0)),
        },
        "rows=16 deep causal",
    );
    // pp2048@d0 and pp4096@d0 have avg_prefix < 4096, so they stay on C=64.
    check_not_asked(
        deep(2048, 32, 8, 0, 64, 0),
        AttnKernel::Flash2,
        "pp2048@d0 hd=64",
    );
    check_not_asked(
        deep(4096, 32, 8, 0, 64, 0),
        AttnKernel::Flash2,
        "pp4096@d0 hd=64",
    );
    // Windowed SWA (unwrapped or wrapped) stays on C=64 until timed.
    check_not_asked(
        deep(512, 32, 8, 16384, 64, 512),
        AttnKernel::Flash2,
        "SWA window=512",
    );
    check_not_asked(
        deep(512, 32, 8, 16384, 64, 4096),
        AttnKernel::Flash2,
        "SWA window=4096",
    );
    let wrapped = |cap_rows: usize| AttnShape {
        f16: true,
        rows: 256,
        n_head: 16,
        n_kv: 4,
        kv_len: 5256,
        head_dim: 64,
        pos: 5000,
        window: 4096,
        cap_rows,
        kv_cap_rows: cap_rows,
    };
    check_not_asked(
        wrapped(4608),
        AttnKernel::Flash2,
        "wrapped ring window=4096",
    );
    check_not_asked(wrapped(4672), AttnKernel::Flash2, "wrapped ring % 256 != 0");
    // Unwindowed launches still require coop_fits(256) to hold every tail row and reject wrapped
    // causal caches.
    check_not_asked(
        AttnShape {
            kv_cap_rows: 4362,
            ..deep(259, 4, 1, 4103, 64, 0)
        },
        AttnKernel::Vec,
        "buffer too short for C=256 tail read",
    );
    check_not_asked(
        AttnShape {
            window: 0,
            ..wrapped(4608)
        },
        AttnKernel::Vec,
        "causal launch on a wrapped cache",
    );
    // Missing C=256 pipeline falls back cleanly to C=64.
    assert_eq!(
        pick(deep(512, 32, 8, 16384, 64, 0), |p| p
            != AttnPipe::Flash2C256),
        AttnKernel::Flash2
    );
}

#[test]
fn small_batch_long_kv_f16_takes_gqa_split_flash_and_degrades_cleanly() {
    let gqa_shape =
        |rows: usize, nh: usize, nkv: usize, kv_len: usize, hd: usize, window: usize| AttnShape {
            f16: true,
            rows,
            n_head: nh,
            n_kv: nkv,
            kv_len,
            head_dim: hd,
            pos: kv_len - rows,
            window,
            cap_rows: 0,
            kv_cap_rows: kv_len.next_multiple_of(KV_ROW_ALIGN),
        };
    let s = gqa_shape(4, 32, 8, 32768, 64, 0);
    assert_eq!(
        pick(s, any),
        AttnKernel::Flash2Gqa {
            n_splits: attn_gqa_splits(&s)
        }
    );
    assert!(attn_gqa_splits(&s) > 1);
    // Without the reduce pipeline, GQA flash runs unsplit rather than dropping back.
    assert_eq!(
        pick(s, |p| p != AttnPipe::Flash2Reduce),
        AttnKernel::Flash2Gqa { n_splits: 1 }
    );
    // Without the GQA pipeline, routing falls back to the standard cooperative flash.
    assert_eq!(pick(s, |p| p != AttnPipe::Flash2Gqa), AttnKernel::Flash2);
    // Sliding-window launches (`window > 0`) decline GQA flash, even above 4,096 keys.
    assert_eq!(
        pick(gqa_shape(4, 16, 8, 454, 128, 300), any),
        AttnKernel::Flash2C128
    );
    // Non-divisible GQA head count (`n_head % n_kv != 0`) declines GQA flash.
    assert_eq!(
        pick(gqa_shape(4, 10, 3, 16384, 128, 0), any),
        AttnKernel::Vec
    );
    assert_eq!(
        pick(gqa_shape(4, 16, 8, 4096, 128, 1024), any),
        AttnKernel::Flash2C128
    );
    assert_eq!(
        pick(gqa_shape(4, 4, 1, 16384, 256, 512), any),
        AttnKernel::Vec
    );
    assert_eq!(
        pick(gqa_shape(4, 4, 1, 16384, 256, 1024), any),
        AttnKernel::Vec
    );
    // Causal context shorter than 4,096 (`pos + rows < 4096`) declines GQA flash; 4,096 accepts.
    for short_len in [516, 1024, 2048, 4095] {
        assert_eq!(
            pick(gqa_shape(4, 16, 8, short_len, 128, 0), any),
            AttnKernel::Flash2C128
        );
    }
    assert_eq!(
        pick(gqa_shape(4, 16, 8, 4096, 128, 0), any),
        AttnKernel::Flash2Gqa {
            n_splits: attn_gqa_splits(&gqa_shape(4, 16, 8, 4096, 128, 0))
        }
    );
    assert_eq!(pick(gqa_shape(4, 4, 2, 200, 256, 0), any), AttnKernel::Vec);
    // Split count respects the exported shader constants and targets 144 TGs for hd <= 128,
    // 72 TGs for hd == 256.
    assert_eq!(ATTN_GQA_QT, 8);
    assert_eq!(ATTN_GQA_KV_BLOCK, 32);
    assert_eq!(ATTN_GQA_MAX_SPLITS, 32);
    assert_eq!(ATTN_GQA_MIN_CAUSAL_END, 4096);
    assert_eq!(ATTN_GQA_DEEP_MIN_CAUSAL_END, 8192);
    // Wide 9..=16-row hd<=128 (rows * nh >= 128) and narrow 2..=3-row hd==256 launches require
    // causal_end >= 8192; 4..=8-row launches and 4..=16-row hd==256 stay at 4096.
    assert_eq!(
        pick(gqa_shape(16, 16, 8, 4096 + 16, 128, 0), any),
        AttnKernel::Flash2
    );
    assert_eq!(
        pick(gqa_shape(16, 16, 8, 8192 - 1, 128, 0), any),
        AttnKernel::Flash2
    );
    assert!(matches!(
        pick(gqa_shape(16, 16, 8, 8192 + 16, 128, 0), any),
        AttnKernel::Flash2Gqa { .. }
    ));
    assert!(matches!(
        pick(gqa_shape(8, 16, 8, 4096 + 8, 128, 0), any),
        AttnKernel::Flash2Gqa { .. }
    ));
    assert!(matches!(
        pick(gqa_shape(16, 4, 1, 4096 + 16, 256, 0), any),
        AttnKernel::Flash2Gqa { .. }
    ));
    for narrow_rows in [2, 3] {
        assert!(!matches!(
            pick(
                gqa_shape(narrow_rows, 4, 1, 4096 + narrow_rows, 256, 0),
                any
            ),
            AttnKernel::Flash2Gqa { .. }
        ));
        assert!(!matches!(
            pick(gqa_shape(narrow_rows, 4, 1, 8192 - 1, 256, 0), any),
            AttnKernel::Flash2Gqa { .. }
        ));
        assert!(matches!(
            pick(
                gqa_shape(narrow_rows, 4, 1, 8192 + narrow_rows, 256, 0),
                any
            ),
            AttnKernel::Flash2Gqa { .. }
        ));
    }
    assert!(matches!(
        pick(gqa_shape(4, 4, 1, 4096 + 4, 256, 0), any),
        AttnKernel::Flash2Gqa { .. }
    ));
    let s128 = gqa_shape(8, 16, 8, 16384, 128, 0);
    assert_eq!(attn_gqa_splits(&s128), 9); // 16 base tiles -> ceil(144 / 16) = 9
    let s256 = gqa_shape(4, 8, 2, 32768, 256, 0);
    assert_eq!(attn_gqa_splits(&s256), 18); // 4 base tiles -> ceil(72 / 4) = 18
    // Odd and high GQA ratios are admitted when n_head % n_kv == 0.
    let gqa3 = gqa_shape(4, 9, 3, 4096, 64, 0);
    assert!(matches!(pick(gqa3, any), AttnKernel::Flash2Gqa { .. }));
    let gqa16 = gqa_shape(4, 32, 2, 4096, 64, 0);
    assert!(matches!(pick(gqa16, any), AttnKernel::Flash2Gqa { .. }));
    assert!(attn_gqa_splits(&gqa_shape(2, 1, 1, 65536, 128, 0)) <= ATTN_GQA_MAX_SPLITS);
    // Enough base tiles already -> unsplit (n_splits == 1).
    let unsplit = gqa_shape(16, 64, 16, 4096, 256, 0);
    assert_eq!(attn_gqa_splits(&unsplit), 1);
    assert_eq!(pick(unsplit, any), AttnKernel::Flash2Gqa { n_splits: 1 });
    // Wrapped / exact-sized buffers that fail the cooperative read-fit or wrap gate decline GQA.
    let mut exact = gqa_shape(3, 32, 8, 4097, 64, 0);
    exact.kv_cap_rows = 4097;
    assert_eq!(pick(exact, any), AttnKernel::Vec);
    let mut wrapped_causal = gqa_shape(4, 32, 8, 4096, 64, 0);
    wrapped_causal.cap_rows = 2048;
    assert!(!matches!(
        pick(wrapped_causal, any),
        AttnKernel::Flash2Gqa { .. }
    ));
    // Single-row decode stays on Vec.
    assert_eq!(pick(gqa_shape(1, 32, 8, 4096, 64, 0), any), AttnKernel::Vec);
}

#[test]
fn narrow_short_or_f32_launches_never_take_flash() {
    // Three rows x 16 heads (with GQA unavailable), one row x 64 heads: not wide.
    let no_gqa = |p| p != AttnPipe::Flash2Gqa;
    assert_eq!(pick(shape(true, 3, 16, 4096, 128), no_gqa), AttnKernel::Vec);
    assert_eq!(pick(shape(true, 1, 64, 4096, 128), any), AttnKernel::Vec);
    // Short context: the plain kernel (no split either, at a wide launch).
    assert_eq!(pick(shape(true, 32, 16, 63, 128), any), AttnKernel::Plain);
    // f32 cache: the split family by context length.
    assert_eq!(
        pick(shape(false, 512, 32, 512, 128), any),
        AttnKernel::Split32
    );
    assert_eq!(
        pick(shape(false, 512, 32, 512, 256), any),
        AttnKernel::Split
    );
    // Heads up to 512 (Gemma 4 global layers, DeepSeek V4 / V4.1) take the 8-way hd512 split-KV
    // kernel when usable, and degrade to Plain when its pipeline does not fit; widths past 512
    // never take split-KV (and are refused by the executor's MAX_HD cap).
    assert_eq!(pick(shape(true, 1, 64, 512, 512), any), AttnKernel::Split);
    assert_eq!(pick(shape(false, 8, 64, 512, 512), any), AttnKernel::Split);
    assert_eq!(
        pick(shape(true, 1, 64, 512, 512), |p| p != AttnPipe::Split),
        AttnKernel::Plain
    );
    assert_eq!(pick(shape(true, 32, 16, 63, 512), any), AttnKernel::Plain);
    assert_eq!(pick(shape(true, 1, 64, 512, 544), any), AttnKernel::Plain);
}

/// Decode degrades through the split family as pipelines go missing.
#[test]
fn decode_degrades_through_the_split_family() {
    let s = shape(true, 1, 32, 4096, 128);
    assert_eq!(pick(s, any), AttnKernel::Vec);
    assert_eq!(pick(s, |p| p != AttnPipe::Vec), AttnKernel::Split32);
    assert_eq!(
        pick(s, |p| p != AttnPipe::Vec && p != AttnPipe::Split32),
        AttnKernel::Split
    );
    assert_eq!(pick(s, |_| false), AttnKernel::Plain);
}

/// With the cache padded as `kv_row_align` asks, an ordinary one-shot prefill — one chunk of
/// the whole prompt, a cache of `prompt + max_new + 1` rows — runs on flash for any reply
/// length, at every head size.
#[test]
fn an_ordinary_prefill_runs_on_flash_with_the_padding() {
    for p in 64usize..=300 {
        for max_new in 0..=16 {
            for (hd, want) in [
                (64, AttnKernel::Flash2),
                (128, AttnKernel::Flash2),
                (256, AttnKernel::Flash2),
                (72, AttnKernel::Flash),
            ] {
                let s = AttnShape {
                    f16: true,
                    rows: p,
                    n_head: 32,
                    n_kv: 32,
                    kv_len: p,
                    head_dim: hd,
                    pos: 0,
                    window: 0,
                    cap_rows: 0,
                    kv_cap_rows: (p + max_new + 1).next_multiple_of(KV_ROW_ALIGN),
                };
                assert_eq!(pick(s, any), want, "prompt {p}, max_new {max_new}, hd {hd}");
            }
        }
    }
}

/// A device limit no test request comes near.
const ROOMY: usize = usize::MAX;

#[test]
fn scratch_reuses_a_buffer_that_fits() {
    assert_eq!(scratch_capacity(None, 10, ROOMY), Some(10));
    assert_eq!(scratch_capacity(Some(10), 10, ROOMY), None);
    assert_eq!(scratch_capacity(Some(10), 3, ROOMY), None);
}

#[test]
fn scratch_growth_doubles_or_takes_the_jump() {
    assert_eq!(scratch_capacity(Some(10), 11, ROOMY), Some(20));
    assert_eq!(scratch_capacity(Some(10), 50, ROOMY), Some(50));
    assert_eq!(
        scratch_capacity(Some(usize::MAX - 1), usize::MAX, ROOMY),
        Some(usize::MAX)
    );
}

/// A tag holding 55% of the device maximum that is asked for 60%: doubling would ask for 110%
/// and fail where the request itself fits, so the growth stops at the maximum.
#[test]
fn scratch_growth_stops_at_the_device_maximum() {
    let max = 1000;
    assert_eq!(scratch_capacity(Some(550), 600, max), Some(max));
    assert_eq!(scratch_capacity(Some(550), max, max), Some(max));
    // A request past the maximum is passed through, for the allocation to refuse by size.
    assert_eq!(scratch_capacity(Some(550), 1200, max), Some(1200));
    assert_eq!(scratch_capacity(None, 1200, max), Some(1200));
}

/// The growth shape: one tag asked for a size that grows by one row per decode token. The pool
/// must reallocate a logarithmic number of times, and end within double the largest request.
#[test]
fn a_per_token_growing_request_reallocates_logarithmically() {
    let row = 8 * 128;
    let mut cap = None;
    let mut allocs = 0;
    for kv_len in 1..=4096 {
        if let Some(c) = scratch_capacity(cap, kv_len * row, ROOMY) {
            cap = Some(c);
            allocs += 1;
        }
    }
    // One per doubling of kv_len from 1, plus the first allocation.
    assert_eq!(allocs, 4096usize.ilog2() as usize + 1);
    let cap = cap.unwrap();
    assert!(cap >= 4096 * row && cap < 2 * 4096 * row);
}

#[test]
fn canvas_hd512_q4_is_gated_to_kv_len_at_least_512() {
    assert!(!prefer_canvas_hd512_q4(true, 512, 128, 135));
    assert!(!prefer_canvas_hd512_q4(true, 512, 4, 511));
    assert!(prefer_canvas_hd512_q4(true, 512, 4, 512));
    assert!(prefer_canvas_hd512_q4(true, 512, 128, 1024));
    assert!(!prefer_canvas_hd512_q4(true, 512, 3, 512));
    assert!(!prefer_canvas_hd512_q4(true, 256, 4, 512));
    assert!(!prefer_canvas_hd512_q4(false, 512, 4, 512));
}

#[test]
fn canvas_flash2_takes_wide_f16_hd256_launches_whose_buffers_hold_its_reads() {
    // DiffusionGemma's canvas shape: 128 rows, kv_len 135 over a cache padded to 144 rows.
    assert!(prefer_canvas_flash2(true, 256, 128, 16, 135, 144));
    // The K fragments read to the 8-row boundary past the last key.
    assert!(prefer_canvas_flash2(true, 256, 128, 16, 135, 136));
    assert!(!prefer_canvas_flash2(true, 256, 128, 16, 135, 135));
    assert!(prefer_canvas_flash2(true, 256, 32, 4, 64, 64));
    // Narrow launches and shallow contexts keep the split kernel.
    assert!(!prefer_canvas_flash2(true, 256, 31, 4, 200, 208));
    assert!(!prefer_canvas_flash2(true, 256, 128, 16, 63, 64));
    // Only the f16 hd 256 instantiation exists.
    assert!(!prefer_canvas_flash2(false, 256, 128, 16, 135, 144));
    assert!(!prefer_canvas_flash2(true, 128, 128, 16, 135, 144));
    assert!(!prefer_canvas_flash2(true, 512, 128, 16, 135, 144));
}

#[test]
fn pooled_dev_dst_picks_best_fit_without_stealing_oversized_buffers() {
    const BIG_BYTES: usize = 128 * 262_144 * 4;
    let small_cap = POOL_SMALL_REQUEST_MAX_BYTES;
    assert_eq!(pick_pooled_buf_index([], small_cap), None);
    // A small request must not steal a 134 MiB buffer.
    assert_eq!(pick_pooled_buf_index([BIG_BYTES], small_cap), None);
    // A 134 MiB request picks the exact match over a larger one.
    assert_eq!(
        pick_pooled_buf_index([small_cap, BIG_BYTES + small_cap, BIG_BYTES], BIG_BYTES),
        Some(2)
    );
    // Small requests reuse buffers up to `POOL_SMALL_REQUEST_MAX_BYTES`.
    assert_eq!(
        pick_pooled_buf_index([small_cap, 256, BIG_BYTES], 16),
        Some(1)
    );
    assert_eq!(pick_pooled_buf_index([small_cap * 2, BIG_BYTES], 16), None);
}

#[test]
fn pool_entry_survives_up_to_idle_forward_limit() {
    for idle in 0..=POOL_IDLE_FORWARDS_MAX {
        assert!(
            pool_entry_survives(1, 1 + idle),
            "entry idle for {idle} forwards must survive"
        );
    }
    assert!(!pool_entry_survives(1, 1 + POOL_IDLE_FORWARDS_MAX + 1));
}

/// The static walk's live-position decision (`static_walk_live_positions`) on graphs shaped
/// like a llama decode step: plain `Rope` for Q and K, one f16 KV write and one causal
/// attention row. `with` adds or changes ops before the graph is judged.
mod static_walk {
    use super::super::{
        check_decode_position, check_kv_index, one_positions_tensor, static_walk_live_positions,
        topk_mask_slots,
    };
    use infr_core::graph::{AttnMask, Graph, Op};
    use infr_core::tensor::TensorId;
    use infr_core::{DType, TensorDesc};

    /// The handles a test may wire extra ops to.
    struct Ids {
        positions: TensorId,
        q: TensorId,
        k_cache: TensorId,
        scratch: TensorId,
    }

    const HD: usize = 64;

    fn llama_decode(with: impl FnOnce(&mut Graph, &Ids)) -> Graph {
        let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
        let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
        let mut g = Graph::new();
        let x = g.input(f32d(HD));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let k_cache = g.input(f16d(16 * HD));
        let v_cache = g.input(f16d(16 * HD));
        let q = g.internal(f16d(HD));
        let k = g.internal(f16d(HD));
        let scratch = g.internal(f32d(16 * HD));
        let dst = g.output(f32d(HD));
        for (x, dst) in [(x, q), (x, k)] {
            g.push(Op::Rope {
                x,
                positions,
                dst,
                rows: 1,
                n_head: 1,
                head_dim: HD as u32,
                rope_dim: HD as u32,
                theta: 1e4,
                freq_factors: None,
                x_stride: 0,
                neox: false,
                backward: false,
                x_off: 0,
                bias: None,
            });
        }
        g.push(Op::WriteKv {
            src: k,
            cache: k_cache,
            rows: 1,
            row_stride: HD as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q,
            k_cache,
            v_cache,
            dst,
            rows: 1,
            kv_len: 1,
            n_head: 1,
            n_kv: 1,
            head_dim: HD as u32,
            scale: 0.125,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let ids = Ids {
            positions,
            q,
            k_cache,
            scratch,
        };
        with(&mut g, &ids);
        g
    }

    /// [`llama_decode`]'s caches hold 16 rows.
    #[test]
    fn a_decode_position_outside_the_kv_cache_is_refused() {
        let g = llama_decode(|_, _| {});
        check_decode_position(&g, 0, 1).expect("the first row");
        check_decode_position(&g, 15, 1).expect("the last row");
        check_decode_position(&g, 0, 16).expect("a chain to the last row");
        for (pos, steps) in [(16, 1), (15, 2), (0, 17), (i32::MAX, 1), (1, usize::MAX)] {
            let e = check_decode_position(&g, pos, steps).expect_err("past the cache");
            assert!(e.contains("16-row KV cache"), "{e}");
        }
        for pos in [-1, i32::MIN] {
            let e = check_decode_position(&g, pos, 1).expect_err("negative");
            assert!(e.contains("is negative"), "{e}");
        }
    }

    #[test]
    fn every_cache_and_written_row_bounds_the_decode_position() {
        // A V cache shallower than K.
        let g = llama_decode(|g, _| {
            let short = g.input(TensorDesc::new(vec![12 * HD], DType::F16));
            for op in &mut g.ops {
                if let Op::Attention { v_cache, .. } = op {
                    *v_cache = short;
                }
            }
        });
        check_decode_position(&g, 11, 1).expect("the last row");
        check_decode_position(&g, 12, 1).expect_err("past V");
        // A K cache shallower than V and than the written one.
        let g = llama_decode(|g, _| {
            let short = g.input(TensorDesc::new(vec![12 * HD], DType::F16));
            for op in &mut g.ops {
                if let Op::Attention { k_cache, .. } = op {
                    *k_cache = short;
                }
            }
        });
        check_decode_position(&g, 11, 1).expect("the last row");
        check_decode_position(&g, 12, 1).expect_err("past K");
        // A written cache shallower than the attended ones.
        let g = llama_decode(|g, ids| {
            let short = g.input(TensorDesc::new(vec![8 * HD], DType::F16));
            for op in &mut g.ops {
                if let Op::WriteKv { cache, .. } = op {
                    assert_eq!(*cache, ids.k_cache);
                    *cache = short;
                }
            }
        });
        check_decode_position(&g, 8, 1).expect_err("past the written cache");
        // A write of more than one row ends further on.
        let g = llama_decode(|g, _| {
            for op in &mut g.ops {
                if let Op::WriteKv { rows, .. } = op {
                    *rows = 2;
                }
            }
        });
        check_decode_position(&g, 14, 1).expect("two rows up to the end");
        check_decode_position(&g, 15, 1).expect_err("the second row is past the end");
        // An SWA ring cache whose capacity covers its window wraps modulo `cap_rows`.
        let g = llama_decode(|g, _| {
            for op in &mut g.ops {
                if let Op::Attention { mask, .. } = op {
                    *mask = AttnMask::SlidingWindow(4);
                }
            }
        });
        check_decode_position(&g, 16, 1).expect("SWA ring wraps past cap_rows");
        check_decode_position(&g, 1000, 64).expect("SWA ring wraps arbitrarily");
        // An SWA cache shallower than its window cannot wrap without clobbering live keys.
        let g = llama_decode(|g, _| {
            for op in &mut g.ops {
                if let Op::Attention { mask, .. } = op {
                    *mask = AttnMask::SlidingWindow(32);
                }
            }
        });
        check_decode_position(&g, 15, 1).expect("unwrapped position still fits");
        check_decode_position(&g, 16, 1).expect_err("cap_rows < window cannot wrap");
    }

    #[test]
    fn a_kv_index_past_32_bits_is_refused() {
        check_kv_index(1, 1 << 16, 1 << 16).expect("the last index is u32::MAX");
        check_kv_index(1, (1 << 16) + 1, 1 << 16).expect_err("an index of 2^32");
        check_kv_index(1 << 16, 1 << 16, 1 << 16).expect_err("2^32 elements in one write");
        check_kv_index(1, usize::MAX, 2).expect_err("overflows");
    }

    #[test]
    fn a_top_k_mask_past_32_bits_is_refused() {
        assert_eq!(topk_mask_slots(1, u32::MAX), Ok(u32::MAX as usize));
        topk_mask_slots(1 << 16, 1 << 16).expect_err("2^32 slots");
    }

    #[test]
    fn a_score_bias_bounds_the_decode_position() {
        let with_bias = |rows_now: u32| {
            llama_decode(|g, _| {
                let bias = g.input(TensorDesc::new(vec![4], DType::F32));
                for op in &mut g.ops {
                    if let Op::Attention { rows, key_bias, .. } = op {
                        *rows = rows_now;
                        *key_bias = Some(bias);
                    }
                }
            })
        };
        let g = with_bias(1);
        check_decode_position(&g, 3, 1).expect("the last key");
        let e = check_decode_position(&g, 4, 1).expect_err("past the bias");
        assert!(e.contains("4-key score bias"), "{e}");
        check_decode_position(&g, 2, 3).expect_err("a later step past the bias");
        // More than one row keeps its baked length.
        check_decode_position(&with_bias(2), 4, 1).expect("the live position is not used");
    }

    #[test]
    fn a_tape_needs_one_positions_tensor() {
        assert!(one_positions_tensor(&llama_decode(|_, _| {})));
        let g = llama_decode(|g, _| {
            let other = g.input(TensorDesc::new(vec![1], DType::I32));
            let last = g.ops.iter_mut().rev().find_map(|op| match op {
                Op::Rope { positions, .. } => Some(positions),
                _ => None,
            });
            *last.expect("a rope") = other;
        });
        assert!(!one_positions_tensor(&g));
    }

    #[test]
    fn a_llama_decode_step_takes_its_position_from_the_bound_buffer() {
        let mut positions = None;
        let g = llama_decode(|_, ids| positions = Some(ids.positions));
        assert_eq!(static_walk_live_positions(&g), Ok(positions.unwrap()));
        let g = llama_decode(|g, _| {
            for op in &mut g.ops {
                if let Op::Attention { mask, .. } = op {
                    *mask = AttnMask::SlidingWindow(4);
                }
            }
        });
        assert!(static_walk_live_positions(&g).is_ok(), "a sliding window");
    }

    #[test]
    fn a_multi_row_kv_write_keeps_its_baked_position() {
        let g = llama_decode(|g, _| {
            for op in &mut g.ops {
                if let Op::WriteKv { rows, .. } = op {
                    *rows = 2;
                }
            }
        });
        assert!(static_walk_live_positions(&g).is_err());
    }

    #[test]
    fn a_canvas_window_is_a_baked_position() {
        let g = llama_decode(|g, _| {
            for op in &mut g.ops {
                if let Op::Attention { mask, .. } = op {
                    *mask = AttnMask::Canvas { lo: 0 };
                }
            }
        });
        assert!(static_walk_live_positions(&g).is_err());
    }

    #[test]
    fn single_row_mla_takes_live_position_and_multi_row_keeps_baked() {
        let g = llama_decode(|g, ids| {
            g.push(Op::Mla {
                q: ids.q,
                k_cache: ids.k_cache,
                wk_b: ids.scratch,
                wv_b: ids.scratch,
                dst: ids.scratch,
                rows: 1,
                kv_len: 1,
                n_head: 1,
                q_head_dim: HD as u32,
                kv_lora_rank: 32,
                qk_nope_dim: 32,
                qk_rope_dim: 32,
                v_head_dim: 32,
                scale: 0.125,
                mask: AttnMask::Causal,
                pos: 0,
                theta: 1e4,
                freq_factors: None,
                key_bias: None,
                sinks: None,
            })
        });
        assert!(static_walk_live_positions(&g).is_ok());

        let g_multi = llama_decode(|g, ids| {
            g.push(Op::Mla {
                q: ids.q,
                k_cache: ids.k_cache,
                wk_b: ids.scratch,
                wv_b: ids.scratch,
                dst: ids.scratch,
                rows: 2,
                kv_len: 2,
                n_head: 1,
                q_head_dim: HD as u32,
                kv_lora_rank: 32,
                qk_nope_dim: 32,
                qk_rope_dim: 32,
                v_head_dim: 32,
                scale: 0.125,
                mask: AttnMask::Causal,
                pos: 0,
                theta: 1e4,
                freq_factors: None,
                key_bias: None,
                sinks: None,
            })
        });
        assert!(static_walk_live_positions(&g_multi).is_err());

        let g_canvas = llama_decode(|g, ids| {
            g.push(Op::Mla {
                q: ids.q,
                k_cache: ids.k_cache,
                wk_b: ids.scratch,
                wv_b: ids.scratch,
                dst: ids.scratch,
                rows: 1,
                kv_len: 1,
                n_head: 1,
                q_head_dim: HD as u32,
                kv_lora_rank: 32,
                qk_nope_dim: 32,
                qk_rope_dim: 32,
                v_head_dim: 32,
                scale: 0.125,
                mask: AttnMask::Canvas { lo: 0 },
                pos: 0,
                theta: 1e4,
                freq_factors: None,
                key_bias: None,
                sinks: None,
            })
        });
        assert!(static_walk_live_positions(&g_canvas).is_err());
    }

    #[test]
    fn single_row_topk_mask_and_indexers_take_live_position() {
        let g = llama_decode(|g, ids| {
            g.push(Op::TopkMask {
                idx: ids.scratch,
                dst: ids.scratch,
                rows: 1,
                kv_len: 1,
                top_k: 1,
                block_ratio: 1,
                pos: 0,
                select_tail: false,
            });
            g.push(Op::LightningIndexer {
                q: ids.q,
                k_cache: ids.k_cache,
                weights: ids.scratch,
                dst: ids.scratch,
                rows: 1,
                kv_len: 1,
                n_head: 1,
                head_dim: HD as u32,
                top_k: 1,
                scale: 0.125,
                pos: 0,
                block_ratio: 1,
            });
            g.push(Op::AttnTemp {
                x: ids.q,
                dst: ids.scratch,
                rows: 1,
                n: HD as u32,
                pos: 0,
                floor_scale: 8,
                scale: 0.1,
                offset: 0,
            });
            g.push(Op::Ssmax {
                x: ids.q,
                s: ids.scratch,
                b: ids.scratch,
                dst: ids.scratch,
                rows: 1,
                n_head: 1,
                head_dim: HD as u32,
                pos: 0,
            });
            g.push(Op::Penalties {
                x: ids.scratch,
                hist: ids.positions,
                state: ids.scratch,
                n: 16,
                prompt_len: 1,
                seed_len: 1,
                last_n: 8,
                repeat: 1.1,
                presence: 0.0,
                frequency: 0.0,
                pos: 0,
            });
        });
        assert!(static_walk_live_positions(&g).is_ok());

        let g_multi = llama_decode(|g, ids| {
            g.push(Op::TopkMask {
                idx: ids.scratch,
                dst: ids.scratch,
                rows: 2,
                kv_len: 2,
                top_k: 1,
                block_ratio: 1,
                pos: 0,
                select_tail: false,
            })
        });
        assert!(static_walk_live_positions(&g_multi).is_err());

        let g_multi_lidx = llama_decode(|g, ids| {
            g.push(Op::LightningIndexer {
                q: ids.q,
                k_cache: ids.k_cache,
                weights: ids.scratch,
                dst: ids.scratch,
                rows: 2,
                kv_len: 2,
                n_head: 1,
                head_dim: HD as u32,
                top_k: 1,
                scale: 0.125,
                pos: 0,
                block_ratio: 1,
            })
        });
        assert!(static_walk_live_positions(&g_multi_lidx).is_err());
    }

    #[test]
    fn penalties_history_bounds_decode_position() {
        let g = llama_decode(|g, ids| {
            let hist = g.input(TensorDesc::new(vec![8], DType::U32));
            let state = g.input(TensorDesc::new(vec![16], DType::U32));
            g.push(Op::Penalties {
                x: ids.scratch,
                hist,
                state,
                n: 16,
                prompt_len: 4,
                seed_len: 4,
                last_n: 8,
                repeat: 1.1,
                presence: 0.0,
                frequency: 0.0,
                pos: 3,
            });
        });
        // pos=7 => cursor = 4 + (7 - 3) = 8 <= 8: fits.
        check_decode_position(&g, 7, 1).expect("cursor equals hist len");
        // pos=8 => cursor = 9 > 8: refused.
        let e = check_decode_position(&g, 8, 1).expect_err("past penalty history");
        assert!(e.contains("8-entry penalty history"), "{e}");
    }

    #[test]
    fn without_a_single_row_attention_the_walk_takes_no_live_position() {
        let g = llama_decode(|g, _| g.ops.retain(|op| !matches!(op, Op::Attention { .. })));
        assert!(static_walk_live_positions(&g).is_err());
    }
}

mod moe_routing {
    use super::super::check_moe_routing;
    use infr_core::graph::{Activation, MoeGating, Op};
    use infr_core::tensor::TensorId;

    /// A `MoeFfn` routed the way the Metal paths implement, then changed by `edit`.
    fn moe(edit: impl FnOnce(&mut Op)) -> Op {
        let t = TensorId(0);
        let mut op = Op::MoeFfn {
            x: t,
            router_x: t,
            router: t,
            gate_exps: t,
            up_exps: t,
            down_exps: t,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst: t,
            ne: 32,
            n_expert: 4,
            n_used: 2,
            n_ff_exp: 32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        };
        edit(&mut op);
        op
    }

    #[test]
    fn supported_moe_routing_variants_are_accepted() {
        for gating in [
            MoeGating::Softmax,
            MoeGating::Sigmoid,
            MoeGating::SqrtSoftplus,
            MoeGating::SoftmaxWeight,
        ] {
            assert_eq!(
                check_moe_routing(&moe(|op| {
                    if let Op::MoeFfn {
                        gating: g,
                        norm_w,
                        weight_before,
                        n_expert_groups,
                        n_expert_groups_used,
                        ungated,
                        router_ne,
                        ..
                    } = op
                    {
                        *g = gating;
                        *norm_w = false;
                        *weight_before = true;
                        *n_expert_groups = 2;
                        *n_expert_groups_used = 1;
                        *ungated = true;
                        *router_ne = 16;
                    }
                })),
                Ok(()),
                "{gating:?}"
            );
        }
    }

    #[test]
    fn invalid_moe_routing_combinations_are_refused_by_name() {
        let refused = |edit: fn(&mut Op)| check_moe_routing(&moe(edit)).unwrap_err();
        let groups = refused(|op| {
            if let Op::MoeFfn {
                n_expert_groups,
                n_expert_groups_used,
                ..
            } = op
            {
                *n_expert_groups = 3;
                *n_expert_groups_used = 1;
            }
        });
        assert!(groups.contains("not divisible"), "{groups}");
        let hash = refused(|op| {
            if let Op::MoeFfn {
                expert_ids,
                exp_probs_b,
                ..
            } = op
            {
                *expert_ids = Some(TensorId(1));
                *exp_probs_b = Some(TensorId(2));
            }
        });
        assert!(hash.contains("exp_probs_b"), "{hash}");
        let ungated_fused = refused(|op| {
            if let Op::MoeFfn {
                ungated,
                fused_gate_up,
                ..
            } = op
            {
                *ungated = true;
                *fused_gate_up = true;
            }
        });
        assert!(ungated_fused.contains("fused_gate_up"), "{ungated_fused}");
        let too_many_used = refused(|op| {
            if let Op::MoeFfn { n_used, .. } = op {
                *n_used = 5;
            }
        });
        assert!(
            too_many_used.contains("exceeds n_expert"),
            "{too_many_used}"
        );
        let zero_ne = refused(|op| {
            if let Op::MoeFfn { ne, .. } = op {
                *ne = 0;
            }
        });
        assert!(zero_ne.contains("non-zero"), "{zero_ne}");
    }

    #[test]
    fn moe_route_routing_validation_accepts_valid_and_refuses_invalid() {
        let t = TensorId(0);
        let route =
            |ne: u32, n_expert: u32, n_used: u32, groups: u32, used_groups: u32| Op::MoeRoute {
                router_x: t,
                router: t,
                exp_probs_b: None,
                router_b: None,
                dst_ids: t,
                dst_scores: Some(t),
                ne,
                n_expert,
                n_used,
                gating: MoeGating::Sigmoid,
                n_expert_groups: groups,
                n_expert_groups_used: used_groups,
            };
        assert_eq!(check_moe_routing(&route(32, 8, 2, 4, 2)), Ok(()));
        assert!(
            check_moe_routing(&route(32, 8, 9, 0, 0))
                .unwrap_err()
                .contains("exceeds n_expert")
        );
        assert!(
            check_moe_routing(&route(0, 8, 2, 0, 0))
                .unwrap_err()
                .contains("non-zero")
        );
        assert!(
            check_moe_routing(&route(32, 8, 2, 3, 1))
                .unwrap_err()
                .contains("not divisible")
        );
    }
}

mod implemented_fields {
    use super::super::check_implemented_fields;
    use infr_core::graph::Op;
    use infr_core::tensor::TensorId;

    const T: TensorId = TensorId(0);

    fn qk_norm(x_stride: u32) -> Op {
        Op::QkNorm {
            x: T,
            weight: None,
            dst: T,
            rows: 1,
            n_head: 1,
            head_dim: 32,
            eps: 1e-6,
            x_stride,
        }
    }

    fn rope(x_stride: u32) -> Op {
        Op::Rope {
            x: T,
            positions: T,
            dst: T,
            rows: 1,
            n_head: 1,
            head_dim: 32,
            rope_dim: 32,
            theta: 1e4,
            freq_factors: None,
            x_stride,
            neox: false,
            backward: false,
            x_off: 0,
            bias: None,
        }
    }

    fn delta_net(src_stride: u32, grouped_heads: bool) -> Op {
        Op::DeltaNet {
            q: T,
            k: T,
            v: T,
            b: T,
            a: T,
            a_coef: T,
            dt_bias: T,
            state: T,
            dst: T,
            rows: 1,
            n_vhead: 1,
            n_khead: 1,
            head_k: 32,
            head_v: 32,
            eps: 1e-6,
            grouped_heads,
            src_stride,
        }
    }

    fn softmax(scale_buf: Option<TensorId>) -> Op {
        Op::Softmax {
            x: T,
            dst: T,
            rows: 1,
            dim: 4,
            scale: 1.0,
            scale_buf,
        }
    }

    fn conv1d_silu(bias: Option<TensorId>) -> Op {
        Op::Conv1dSilu {
            x: T,
            weight: T,
            bias,
            state: T,
            dst: T,
            rows: 1,
            channels: 8,
            kernel: 4,
        }
    }

    #[test]
    fn packed_rows_and_a_constant_scale_are_accepted() {
        for op in [
            qk_norm(0),
            rope(0),
            delta_net(0, false),
            delta_net(0, true),
            conv1d_silu(None),
            conv1d_silu(Some(T)),
            softmax(None),
        ] {
            assert_eq!(check_implemented_fields(&op), Ok(()));
        }
    }

    #[test]
    fn strided_inputs_and_scale_buf_are_accepted() {
        for op in [
            qk_norm(64),
            rope(64),
            delta_net(64, false),
            delta_net(64, true),
            softmax(Some(T)),
        ] {
            assert_eq!(check_implemented_fields(&op), Ok(()));
        }
    }
}

mod buffer_owner {
    use super::super::BackendId;

    #[test]
    fn a_backend_takes_its_own_buffers_and_refuses_anothers() {
        let (mine, theirs) = (BackendId::fresh(), BackendId::fresh());
        assert_eq!(mine.check_owns(mine), Ok(()));
        let why = mine.check_owns(theirs).unwrap_err();
        assert!(why.contains("another MetalBackend"), "{why}");
    }
}

#[test]
fn decode_split_admits_only_undersubscribed_hd256_long_window_f16_decode() {
    assert_eq!(decode_split_splits(true, 1, 1, 256, 0), Some(32));
    assert_eq!(decode_split_splits(true, 1, 2, 256, 0), Some(16));
    assert_eq!(decode_split_splits(true, 1, 4, 256, 0), Some(8));
    assert_eq!(decode_split_splits(true, 1, 4, 256, 2048), Some(8));
    assert_eq!(decode_split_splits(true, 1, 8, 256, 0), Some(4));
    assert_eq!(decode_split_splits(true, 1, 8, 256, 4096), Some(4));

    assert_eq!(decode_split_splits(false, 1, 4, 256, 0), None);
    for rows in [0, 2, 4] {
        assert_eq!(decode_split_splits(true, rows, 4, 256, 0), None);
    }
    for nh in [0, 9, 16, 32] {
        assert_eq!(decode_split_splits(true, 1, nh, 256, 0), None);
    }
    for hd in [64, 128, 512] {
        assert_eq!(decode_split_splits(true, 1, 4, hd, 0), None);
    }
    for window in [1, 50, 512, 2047] {
        assert_eq!(decode_split_splits(true, 1, 4, 256, window), None);
    }
}

#[test]
fn quant_cmm_ksplit_splits_only_mid_m_within_scratch_budget() {
    const MAX_PARTIAL_BYTES: usize = 160 * 32 * 64 * 4; // 1.25 MiB bound from TARGET_TGS=160
    // Small/mid M with underfilled grid splits along K up to 8 ways.
    for m in [2, 12, 16, 17, 24, 32, 48, 64] {
        let (ks, kc) = quant_cmm_ksplit(m, 2048, 1024).expect("should split");
        assert!((2..=8).contains(&ks), "m={m} ks={ks}");
        assert_eq!(kc % 32, 0);
        assert!(ks * kc >= 2048);
        assert!(ks * m * 1024 * 4 <= MAX_PARTIAL_BYTES);
    }
    assert_eq!(quant_cmm_ksplit(12, 2048, 256), Some((8, 256)));
    assert_eq!(quant_cmm_ksplit(16, 2048, 256), Some((8, 256)));
    assert_eq!(quant_cmm_ksplit(17, 2048, 256), Some((8, 256)));
    assert_eq!(quant_cmm_ksplit(32, 256, 256), Some((2, 128)));
    // Non-divisible K rounds kchunk up so ksplit * kchunk still covers in_f; the last split may
    // cover fewer than 4 K-steps (or none).
    let (ks, kc) = quant_cmm_ksplit(24, 1536, 1280).expect("should split");
    assert_eq!(kc % 32, 0);
    assert!(ks * kc >= 1536);
    assert_eq!(quant_cmm_ksplit(32, 1152, 1152), Some((8, 160)));
    let (ks, kc) = quant_cmm_ksplit(32, 1056, 1024).expect("should split");
    assert_eq!(kc % 32, 0);
    assert!(ks * kc >= 1056);

    // Out-of-band M, zero dims, non-aligned shapes, and short K (< 8 steps = 256) stay on cmm.
    assert_eq!(quant_cmm_ksplit(0, 2048, 256), None);
    assert_eq!(quant_cmm_ksplit(65, 2048, 256), None);
    assert_eq!(quant_cmm_ksplit(32, 2048, 0), None);
    assert_eq!(quant_cmm_ksplit(32, 2047, 256), None);
    assert_eq!(quant_cmm_ksplit(32, 2048, 120), None);
    assert_eq!(quant_cmm_ksplit(32, 224, 256), None);
    assert_eq!(quant_cmm_ksplit(32, 128, 256), None);

    // Large out_f fills the 160-TG target without splitting.
    assert_eq!(quant_cmm_ksplit(64, 2048, 131_072), None);
    assert_eq!(quant_cmm_ksplit(64, 2048, 128_256), None);
}
