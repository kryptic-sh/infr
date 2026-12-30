//! Split-KV decode attention, the rows-batched pass included.

use super::*;

/// One row of `attn_kv_split` on `be`: its output, and the CPU's.
fn record_attn_kv_split(
    be: &VulkanBackend,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    win: usize,
) -> (Vec<f32>, Vec<f32>) {
    let chunk = 512usize;
    let n_chunks = kv_len.div_ceil(chunk);
    let pos_offset = kv_len - 1; // decode: one new token at the end
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&synth(nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let bq = upf16(be, &q);
    let bk = upf16(be, &k);
    let bv = upf16(be, &v);
    let bo = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_kv_split(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        pm.as_ref(),
        pl.as_ref(),
        pacc.as_ref(),
        1,          // rows (decode shape)
        kv_len - 1, // pos of the single query row
        kv_len,
        nh,
        nkv,
        hd,
        chunk,
        n_chunks,
        scale,
        win,
        None,  // canvas_lo: causal decode, not DiffusionGemma canvas
        false, // k f16
        false, // v f16
        0,     // cap (unused for f16)
        false, // batched: decode shape stays on the per-row grid
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let want = attn_kv_cpu(&q, &k, &v, 1, nh, nkv, hd, pos_offset, win, scale);
    (bytemuck::cast_slice(&bytes).to_vec(), want)
}

fn run_attn_kv_split(kv_len: usize, nh: usize, nkv: usize, hd: usize, scale: f32, win: usize) {
    let be = VulkanBackend::new().unwrap();
    let _ = be.llc();
    let n_chunks = kv_len.div_ceil(512);
    let (got, want) = record_attn_kv_split(&be, kv_len, nh, nkv, hd, scale, win);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_kv_split kv_len={kv_len} n_chunks={n_chunks} win={win} max_err={err:e}");
    assert!(err < 5e-3, "split mismatch: {err}");
}

fn run_attn_kv_split_dynac(
    kv_len: usize,
    cap: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    win: usize,
) {
    run_attn_kv_split_dynac_args(
        kv_len,
        cap,
        nh,
        nkv,
        hd,
        scale,
        win,
        BufferUsage::Activations,
    );
}

/// The replay pass over arguments allocated as `args_usage`: a `Weights` allocation is a sub-range
/// of an arena block, placed here behind another so it does not start the block.
#[expect(
    clippy::too_many_arguments,
    reason = "one test case's shape, each read on its own"
)]
fn run_attn_kv_split_dynac_args(
    kv_len: usize,
    cap: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    win: usize,
    args_usage: BufferUsage,
) {
    let be = VulkanBackend::new().unwrap();
    // Settle the cache figure before recording (the ladder reads it; the sweep must not run
    // with the recording open).
    let _ = be.llc();
    let chunk = cap.div_ceil(1024).max(64);
    let n_chunks = cap.div_ceil(chunk);
    let pos_offset = kv_len - 1;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&synth(nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let bq = upf16(&be, &q);
    let bk = upf16(&be, &k);
    let bv = upf16(&be, &v);
    let bo = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[pos_offset as u32, kv_len as u32]),
    )
    .unwrap();
    // A word of zeros where the block starts: a pass that read there would dispatch nothing.
    let ahead = be.alloc(16, args_usage).unwrap();
    be.upload(ahead.as_ref(), &[0; 16]).unwrap();
    let args = be.alloc(16, args_usage).unwrap();
    if args_usage == BufferUsage::Weights {
        let at = crate::as_vk_buf(args.as_ref()).unwrap().sub_offset;
        assert_ne!(at, 0, "the arguments start their block");
    }
    let rec = be.recorder().unwrap();
    let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, win, false, false);
    rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, win);
    // SAFETY: the prologue above wrote `args` for this call, `kv_len` is within `n_chunks * chunk`,
    // and `finish` waits while the buffers are held.
    unsafe {
        rec.attn_kv_split_dynac(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            params.as_ref(),
            args.as_ref(),
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            win,
            false, // f16 KV cache
            0,     // cap (unused for f16)
        )
    };
    rec.finish().unwrap();
    let mut bytes = vec![0u8; nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, 1, nh, nkv, hd, pos_offset, win, scale);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!(
        "attn_kv_split_dynac kv={kv_len} cap={cap} n_chunks={n_chunks} win={win} max_err={err:e}"
    );
    assert!(err < 5e-3, "dynac split mismatch: {err}");
}

/// The barrier that orders the prologue's arguments before an indirect read is recorded though
/// another barrier comes first.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_barrier_between_the_prologue_and_the_pass_covers_the_indirect_read() {
    let be = VulkanBackend::new().unwrap();
    let buf = |n: usize| be.alloc(n, BufferUsage::Activations).unwrap();
    let (params, args, y) = (buf(8), buf(16), buf(64 * 4));
    be.upload(params.as_ref(), bytemuck::cast_slice(&[0u32, 1]))
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_live_prologue(params.as_ref(), args.as_ref(), 1, 64, 0);
    assert_eq!(rec.indirect_barriers.get(), 0);
    // Two writes of one buffer: a barrier between them.
    rec.scale(y.as_ref(), 2.0, 64);
    rec.scale(y.as_ref(), 2.0, 64);
    assert_eq!(rec.indirect_barriers.get(), 1);
    rec.finish().unwrap();
}

/// `y *= 2` through an indirect dispatch whose arguments `args` holds.
fn scale_indirect(rec: &Recorder, y: &dyn Buffer, args: &dyn Buffer) {
    let k = rec.be.kernel("scale", crate::kernels::scale_spv(), 1, 8);
    let mut push = [0u8; 8];
    push[..4].copy_from_slice(&64u32.to_ne_bytes());
    push[4..].copy_from_slice(&2.0f32.to_ne_bytes());
    let args = Recorder::vk_of(args);
    // SAFETY: the prologue wrote `[1, 1, 1, _]` at the start of `args` earlier in this
    // recording, and the caller holds it until the recording has run.
    unsafe {
        rec.dispatch_indirect(
            k,
            &[Recorder::vkb(y)],
            1,
            &push,
            args.buffer,
            args.sub_offset as u64,
        );
    };
}

/// The one-chunk arguments of a one-group pass, and `y`, 64 ones.
fn one_group_args(be: &VulkanBackend) -> [Box<dyn Buffer>; 3] {
    let buf = |n: usize| be.alloc(n, BufferUsage::Activations).unwrap();
    let all = [buf(8), buf(16), buf(64 * 4)];
    be.upload(all[0].as_ref(), bytemuck::cast_slice(&[0u32, 1]))
        .unwrap();
    be.upload(all[2].as_ref(), bytemuck::cast_slice(&[1.0f32; 64]))
        .unwrap();
    all
}

fn expect_all(be: &VulkanBackend, y: &dyn Buffer, want: f32) {
    let mut got = [0.0f32; 64];
    be.download(y, bytemuck::cast_slice_mut(&mut got)).unwrap();
    assert_eq!(got, [want; 64]);
}

/// One barrier covers the indirect read of one prologue's arguments, however many passes read them:
/// the barriers between the passes order only their storage. New arguments get a covering one again.
/// Recorded with the barrier of a device without `synchronization2` too.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn later_passes_over_the_same_arguments_add_no_indirect_barrier() {
    let be = VulkanBackend::new().unwrap();
    later_passes(&be);
    let _no_sync2 = NoSync2::set();
    later_passes(&be);
}

fn later_passes(be: &VulkanBackend) {
    let [params, args, y] = one_group_args(be);
    let rec = be.recorder().unwrap();
    for prologue in 1..=2 {
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), 1, 64, 0);
        for _ in 0..3 {
            scale_indirect(&rec, y.as_ref(), args.as_ref());
        }
        assert_eq!(rec.indirect_barriers.get(), prologue);
    }
    // Between the prologue and its first pass, between two passes, and before the second prologue.
    assert!(*rec.barriers.borrow() >= 6, "the passes were not ordered");
    rec.finish().unwrap();
    expect_all(be, y.as_ref(), 64.0);
}

/// Arguments that are a sub-range of an arena block are read where the prologue wrote them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_dynac_reads_its_arguments_at_their_offset() {
    run_attn_kv_split_dynac_args(600, 8065, 9, 3, 64, 0.0, 0, BufferUsage::Weights);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_dynac_matches_cpu() {
    run_attn_kv_split_dynac(20, 68, 16, 8, 128, 0.0, 0); // shallow: 1 live chunk, tiny cap
    run_attn_kv_split_dynac(600, 8065, 9, 3, 64, 0.0, 0); // wide bake, few live
    run_attn_kv_split_dynac(8000, 8065, 16, 8, 128, 0.0, 0); // deep: 32 live chunks
    run_attn_kv_split_dynac(130, 40960, 4, 2, 128, 0.0, 0); // huge cap (chunk floor rises)
    // gemma-family replay shapes: SWA windows (span-chunked grid) + explicit scale.
    run_attn_kv_split_dynac(2050, 8065, 16, 8, 256, 0.0, 512); // gemma3 SWA deep (window << kv)
    run_attn_kv_split_dynac(300, 8065, 16, 8, 256, 0.0, 512); // SWA shallow (kv < window)
    run_attn_kv_split_dynac(700, 8065, 16, 8, 256, 0.0, 640); // window not chunk-aligned
    run_attn_kv_split_dynac(4000, 8065, 8, 2, 512, 1.0, 1024); // gemma4 hd=512, scale=1.0, SWA
    run_attn_kv_split_dynac(900, 8065, 8, 4, 256, 1.0, 0); // gemma4 full-attn (scale only)
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_matches_cpu() {
    run_attn_kv_split(600, 9, 3, 64, 0.0, 0); // 2 chunks
    run_attn_kv_split(2050, 9, 3, 64, 0.0, 0); // 5 chunks, partial last
    run_attn_kv_split(8000, 4, 2, 32, 0.0, 0); // 16 chunks
    run_attn_kv_split(830, 16, 2, 256, 0.0, 0); // qwen35 full-attn decode (hd=256 general path)
    run_attn_kv_split(2050, 16, 8, 256, 0.0, 0); // gemma SWA-shape decode (hd=256, GQA 16:8)
    run_attn_kv_split(2050, 16, 8, 256, 0.0, 512); // SWA window (chunks below lo → empty)
    run_attn_kv_split(4000, 8, 2, 512, 1.0, 1024); // gemma4 hd=512, scale=1.0, SWA
}

/// The rows-batched split-K pass (`attn_partial_mrows_c256`, `attn_mrows.mode`)
/// sums one V stream into four rows' accumulators, so a key one row masks (past its causal
/// end, or below its window base) is still read for it with p = 0. A non-finite V there must
/// leave that row finite, as it leaves the host reference. Planted: `+inf` and NaN rows of V
/// inside the groups' spans; every row whose reference is finite must match it. Checks the
/// batched kernel ran.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_mrows_masked_nonfinite_v() {
    mrows_masked_nonfinite_v(1, 4, 32);
}

/// [`attn_kv_split_mrows_masked_nonfinite_v`] on the 16-lane builds (`attn_mrows.subgroup` 16),
/// whose masked-key re-sum is its own code: one-, two- and four-head builds. Skipped, and
/// said so, where the device cannot pin 16 (it then runs the 32-lane builds).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_mrows_sg16_masked_nonfinite_v() {
    mrows_masked_nonfinite_v(1, 4, 16);
    mrows_masked_nonfinite_v(2, 4, 16);
    mrows_masked_nonfinite_v(4, 8, 16);
}

/// [`attn_kv_split_mrows_masked_nonfinite_v`] on the `-DGQA_G` builds (`attn_mrows.gqa_heads`
/// 2 over four heads and 4 over eight, two kv heads each): each head's masked-key re-sum
/// must read its own row's causal end and window base, and the shared build must have run.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_split_mrows_gqa_masked_nonfinite_v() {
    mrows_masked_nonfinite_v(2, 4, 32);
    mrows_masked_nonfinite_v(4, 8, 32);
}

/// The body of the three tests above: the batched pass on a backend with
/// `attn_mrows.gqa_heads` = `gqa_heads` over `nh` heads and two kv heads, against the host
/// reference, and the build that name selects must have run.
fn mrows_masked_nonfinite_v(gqa_heads: usize, nh: usize, subgroup: u32) {
    let gqa = gqa_heads.to_string();
    let sg = subgroup.to_string();
    let be = be_with(|cfg| {
        cfg.tune.pin("attn_mrows.gqa_heads", &gqa);
        cfg.tune.pin("attn_mrows.subgroup", &sg);
    });
    assert_eq!(be.tuning().attn_mrows_gqa_heads, gqa_heads);
    if be.tuning().attn_mrows_subgroup != subgroup {
        infr_testkit::note_skip(&format_args!("this device cannot pin subgroup {subgroup}"));
        return;
    }
    let (rows, kv_len, nkv, hd, chunk) = (8usize, 600usize, 2usize, 128usize, 256);
    // A device whose shared memory cannot hold the build runs the narrower one: say so.
    let max_shared = be.max_shared_memory_bytes();
    let taken = crate::kernels::attn_mrows_gqa_heads(gqa_heads, nh, 2, max_shared, subgroup, hd);
    if crate::kernels::attn_mrows_shared_bytes(gqa_heads, subgroup, hd) > max_shared {
        assert!(taken < gqa_heads, "narrowing ignored {max_shared} bytes");
        infr_testkit::note_skip(&format_args!(
            "gqa_heads {gqa_heads} needs more than {max_shared} shared bytes"
        ));
        return;
    }
    assert_eq!(taken, gqa_heads);
    let n_chunks = kv_len.div_ceil(chunk);
    let pos = kv_len - rows;
    let rw = nkv * hd;
    for window in [0usize, 64] {
        // Causal: masked for rows 0-1 of group 0 and row 4 of group 1, live for the rest.
        // Windowed: one below row 5's window base, live for row 4 only.
        let mut plants = vec![(pos + 2, f32::NAN), (pos + 5, f32::INFINITY)];
        if window > 0 {
            plants.push((pos + 5 - window, f32::NAN));
        }
        for &(p, x) in &plants {
            let (q, k, mut v) = nc_fa_inputs((rows, kv_len, nh, nkv, hd, 0, 0.0, None));
            plant_row(&mut v, rw, p, x);
            let want = attn_kv_cpu(&q, &k, &v, rows, nh, nkv, hd, pos, window, 0.0);
            let bq = upf16(&be, &q);
            let bk = upf16(&be, &k);
            let bv = upf16(&be, &v);
            let o = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
            let pm = be
                .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                .unwrap();
            let pl = be
                .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                .unwrap();
            let pacc = be
                .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.attn_kv_split(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                window,
                None,
                false,
                false,
                0,
                true,
            );
            rec.finish().unwrap();
            let mut bytes = vec![0u8; rows * nh * hd * 4];
            be.download(o.as_ref(), &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            let label = format!(
                "attn_partial_mrows_c256 sg={subgroup} gqa_heads={gqa_heads} nh={nh} window={window} \
                 planted={p}"
            );
            let (compared, poisoned) =
                finite_rows_match(&label, got, &want, hd, nh, 5e-3, |_| false);
            println!("{label}: {compared} slices match, {poisoned} poisoned");
            assert!(compared > 0 && poisoned > 0, "{label}: nothing planted");
        }
    }
    let name = format!(
        "attn_partial_mrows_c256{}{}",
        if gqa_heads == 1 {
            String::new()
        } else {
            format!("_g{gqa_heads}")
        },
        if subgroup == 16 { "_sg16" } else { "" }
    );
    let built = be
        .shared
        .kernels
        .lock()
        .unwrap()
        .contains_key(name.as_str());
    assert!(built, "{name} never ran");
}

/// `attn_split.rows_x`: the `-DROWS_X` row-major pass-1 grid
/// `(rows * group, n_chunks, nkv)` must be bit-identical (`to_bits()`) to the default grid on
/// both bound and BDA paths across shallow, deep, GQA (`group = 2, 4, 8`), causal, windowed,
/// and masked-nonfinite-V shapes at head sizes 128, 256, and 512, while leaving `rows == 1`
/// decode untouched.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_partial_rows_x_matches_bitwise() {
    run_attn_partial_rows_x_matches_bitwise(true);
}

/// `attn_split.rows_x` with `attn_split.hd_spec = false` (`attn_partial_nohd_rx` and
/// `attn_partial_nohd_bda_rx`) must be bit-identical (`to_bits()`) to the default grid across
/// head sizes 128, 256, and 512 on both bound and BDA paths.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_partial_rows_x_without_hd_spec_matches_bitwise() {
    run_attn_partial_rows_x_matches_bitwise(false);
}

fn run_attn_partial_rows_x_matches_bitwise(hd_spec: bool) {
    let hd_spec_str = if hd_spec { "true" } else { "false" };
    let be_off = be_with(|cfg| {
        cfg.tune.pin("attn_split.rows_x", "false");
        cfg.tune.pin("attn_split.hd_spec", hd_spec_str);
    });
    let be_on = be_with(|cfg| {
        cfg.tune.pin("attn_split.rows_x", "true");
        cfg.tune.pin("attn_split.hd_spec", hd_spec_str);
    });
    assert!(!be_off.tuning().attn_split_rows_x);
    assert!(be_on.tuning().attn_split_rows_x);
    assert_eq!(be_off.tuning().attn_split_hd_spec, hd_spec);
    assert_eq!(be_on.tuning().attn_split_hd_spec, hd_spec);

    let run_one = |be: &VulkanBackend,
                   q: &[f32],
                   k: &[f32],
                   v: &[f32],
                   rows: usize,
                   pos: usize,
                   kv_len: usize,
                   nh: usize,
                   nkv: usize,
                   hd: usize,
                   chunk: usize,
                   n_chunks: usize,
                   window: usize,
                   bda: bool|
     -> Vec<f32> {
        let bq = upf16(be, q);
        let bk = if bda { upf16_kv(be, k) } else { upf16(be, k) };
        let bv = if bda { upf16_kv(be, v) } else { upf16(be, v) };
        let o = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
        let pm = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        if bda {
            let ka = bk.device_addr().expect("KvCache has BDA");
            let va = bv.device_addr().expect("KvCache has BDA");
            rec.attn_kv_split_at(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                ka,
                va,
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                window,
                None,
                false,
                false,
                0,
                false,
                None,
            );
        } else {
            rec.attn_kv_split(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                rows,
                pos,
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                0.0,
                window,
                None,
                false,
                false,
                0,
                false,
            );
        }
        rec.finish().unwrap();
        let mut bytes = vec![0u8; rows * nh * hd * 4];
        be.download(o.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice(&bytes).to_vec()
    };

    // (rows, kv_len, nh, nkv, hd, window, masked_v_plant)
    type Case = (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<(usize, f32)>,
    );
    let cases: &[Case] = &[
        // Shallow causal across GQA group = 2, 4, 8
        (2, 128, 8, 4, 128, 0, None),
        (4, 256, 16, 4, 128, 0, None),
        (3, 192, 16, 2, 128, 0, None),
        (4, 256, 16, 4, 256, 0, None),
        (4, 256, 8, 2, 512, 0, None),
        // Deep causal (multi-chunk)
        (4, 4096, 16, 4, 128, 0, None),
        (2, 4096, 16, 2, 128, 0, None),
        (4, 4096, 8, 2, 256, 0, None),
        (2, 4096, 8, 2, 512, 0, None),
        // Windowed (SWA)
        (4, 600, 16, 4, 128, 64, None),
        (4, 600, 8, 2, 256, 64, None),
        (4, 600, 8, 4, 512, 64, None),
        // Masked non-finite V (causal and windowed)
        (4, 512, 8, 4, 128, 0, Some((510, f32::NAN))),
        (4, 512, 16, 2, 128, 64, Some((512 - 4 - 64, f32::INFINITY))),
        (4, 512, 8, 4, 256, 0, Some((510, f32::NAN))),
        (4, 512, 8, 2, 512, 64, Some((512 - 4 - 64, f32::INFINITY))),
        // Decode (rows == 1): must stay untouched and bit-identical
        (1, 512, 16, 4, 128, 0, None),
        (1, 512, 8, 4, 256, 0, None),
        (1, 512, 8, 4, 512, 0, None),
    ];

    for &(rows, kv_len, nh, nkv, hd, window, plant) in cases {
        let pos = kv_len - rows;
        let swa_base = if window > 0 && pos + 1 > window {
            pos + 1 - window
        } else {
            0
        };
        let span = kv_len - swa_base;
        let chunk = crate::attn_chunk::static_chunk(span, crate::adapter::ATTN_SPLIT.min_chunk);
        let n_chunks = span.div_ceil(chunk);
        let (q, k, mut v) = nc_fa_inputs((rows, kv_len, nh, nkv, hd, 0, 0.0, None));
        if let Some((p, x)) = plant {
            plant_row(&mut v, nkv * hd, p, x);
        }
        for bda in [false, true] {
            let off = run_one(
                &be_off, &q, &k, &v, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, window, bda,
            );
            let on = run_one(
                &be_on, &q, &k, &v, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, window, bda,
            );
            assert_eq!(off.len(), on.len());
            for (i, (&a, &b)) in off.iter().zip(on.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "rows_x mismatch at rows={rows} kv_len={kv_len} nh={nh} nkv={nkv} hd={hd} \
                     hd_spec={hd_spec} window={window} bda={bda} plant={plant:?} elem={i}: \
                     off={a} ({:#x}) vs on={b} ({:#x})",
                    a.to_bits(),
                    b.to_bits(),
                );
            }
        }
    }

    // Verify the expected `_rx` kernels actually dispatched on `be_on` and never on `be_off`.
    let (bound_rx, bda_rx, other_bound_rx, other_bda_rx) = if hd_spec {
        (
            "attn_partial_rx",
            "attn_partial_bda_rx",
            "attn_partial_nohd_rx",
            "attn_partial_nohd_bda_rx",
        )
    } else {
        (
            "attn_partial_nohd_rx",
            "attn_partial_nohd_bda_rx",
            "attn_partial_rx",
            "attn_partial_bda_rx",
        )
    };
    let on_kernels = be_on.shared.kernels.lock().unwrap();
    assert!(
        on_kernels.contains_key(bound_rx),
        "{bound_rx} never ran on rows_x=true (hd_spec={hd_spec})"
    );
    assert!(
        on_kernels.contains_key(bda_rx),
        "{bda_rx} never ran on rows_x=true (hd_spec={hd_spec})"
    );
    assert!(
        !on_kernels.contains_key(other_bound_rx) && !on_kernels.contains_key(other_bda_rx),
        "wrong hd_spec rows_x kernel ran for hd_spec={hd_spec}"
    );
    let off_kernels = be_off.shared.kernels.lock().unwrap();
    assert!(
        !off_kernels.contains_key(bound_rx)
            && !off_kernels.contains_key(bda_rx)
            && !off_kernels.contains_key(other_bound_rx)
            && !off_kernels.contains_key(other_bda_rx),
        "rows_x kernel ran with attn_split.rows_x=false (hd_spec={hd_spec})"
    );
}

/// The combine's grid split in two dimensions gives the same bits as the same combine in one.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_split_attention_combine_matches_the_unsplit_one() {
    let be = be_with(|_| {});
    let _ = be.llc();
    let (kv_len, nh, nkv, hd) = (2050, 9, 3, 64);
    let run = |split: Option<u32>| {
        WIDE_SPLIT_AT.with(|c| c.set(split));
        let (out, grids) = crate::recorder::capture_test_grids(|| {
            record_attn_kv_split(&be, kv_len, nh, nkv, hd, 0.0, 0).0
        });
        WIDE_SPLIT_AT.with(|c| c.set(None));
        let combine: Vec<[u32; 3]> = grids
            .iter()
            .filter(|(k, _)| *k == "attn_combine")
            .map(|&(_, g)| g)
            .collect();
        (out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), combine)
    };
    let (one, grid_one) = run(None);
    // Four tiles a head: 36 workgroups, 7 across, so the last row has padding.
    let (two, grid_two) = run(Some(7));
    assert_eq!(grid_one, [[36, 1, 1]]);
    assert_eq!(grid_two, [[7, 6, 1]]);
    assert_eq!(one, two);
}

/// A replay recording whose prologue could write a grid past the device's group count (played
/// smaller here) is not recorded.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_replay_grid_past_the_group_count_fails_the_recording() {
    let be = be_with(|_| {});
    let (nh, nkv, hd, chunk, n_chunks) = (16usize, 8usize, 128usize, 64usize, 64usize);
    let kv_len = chunk * n_chunks;
    let buf = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let (q, k, v) = (
        buf(nh * hd / 2),
        buf(kv_len * nkv * hd / 2),
        buf(kv_len * nkv * hd / 2),
    );
    let (o, pm, pl) = (buf(nh * hd), buf(nh * n_chunks), buf(nh * n_chunks));
    let (pacc, params, args) = (buf(nh * n_chunks * hd), buf(2), buf(4));
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[kv_len as u32 - 1, kv_len as u32]),
    )
    .unwrap();
    let run = |limit: Option<u32>| {
        crate::TEST_KERNEL_LIMITS.with(|l| {
            l.set(limit.map(|x| crate::caps::KernelLimits {
                workgroup_count: [x, u32::MAX, u32::MAX],
                ..be.shared.kernel_limits
            }))
        });
        let rec = be.recorder().unwrap();
        let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, 0, false, false);
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, 0);
        // SAFETY: the prologue above wrote `args` for this call, `kv_len` is within
        // `n_chunks * chunk`, and `finish` waits while the buffers are held.
        unsafe {
            rec.attn_kv_split_dynac(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                o.as_ref(),
                pm.as_ref(),
                pl.as_ref(),
                pacc.as_ref(),
                params.as_ref(),
                args.as_ref(),
                kv_len,
                nh,
                nkv,
                hd,
                chunk,
                n_chunks,
                1.0,
                0,
                false,
                0,
            )
        };
        let res = rec.finish();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        (res, (nh / gqa) as u32)
    };
    let (ok, per_chunk) = run(None);
    ok.expect("within the device's limit");
    let most = per_chunk * 63;
    run(Some(most)).0.expect("a grid at the limit");
    let e = run(Some(most - 1)).0.expect_err("recorded").to_string();
    assert!(e.contains("maxComputeWorkGroupCount[0]"), "{e}");
}
