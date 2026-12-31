//! The embed gather and Hadamard.

use super::*;

/// The embed gather folds a table into its 64-bit base once either u32 addressing unit runs
/// out. A 16-bit table's BYTE offsets wrap at half its element cap (two bytes per element), so
/// the element count alone would keep a wrapping table on the u32 path.
#[test]
fn embed_gather_folds_on_either_addressing_cap() {
    let caps = (BDA_CHUNK_UNIT_MAX, BDA_CHUNK_UNIT_MAX);
    let ne = 4096usize;
    let f16_rows = (BDA_CHUNK_UNIT_MAX / (ne as u64 * 2)) as usize;
    assert!(
        embed_gather_folds(f16_rows, ne, ne * 2, caps),
        "f16 at the byte cap"
    );
    assert!(
        !embed_gather_folds(f16_rows - 1, ne, ne * 2, caps),
        "f16 under both caps"
    );
    // Q8_0 (34 bytes per 32 elements) reaches the byte cap first too.
    let q8_stride = ne / 32 * 34;
    let q8_rows = BDA_CHUNK_UNIT_MAX.div_ceil(q8_stride as u64) as usize;
    assert!((q8_rows as u64) * (ne as u64) < BDA_CHUNK_UNIT_MAX);
    assert!(embed_gather_folds(q8_rows, ne, q8_stride, caps), "Q8_0");
    // A 4-bit table reaches the element cap long before the byte cap.
    let q4_stride = ne / 32 * 18;
    assert!(embed_gather_folds(
        (BDA_CHUNK_UNIT_MAX / ne as u64) as usize,
        ne,
        q4_stride,
        caps
    ));
    assert!(!embed_gather_folds(1000, ne, q4_stride, caps));
}

/// `embed_transpose` writes the transposed f16 table (`dst[e, v] = f16(table[v, e])`): bit for
/// bit the host build's for an f16 and an f32 table (the f32 one carrying exact f16 midpoints, so
/// a cast that truncates as `packHalf2x16` does on RADV fails), and for a Q6_K table (the real
/// 26B model's format) bit for bit the GPU gather decode's transposition — the host dequant's f16
/// rounding except at exact zeros with a negative scale, where the kernel's `dsc * 0` is `-0.0`
/// and the host's `a + (-a)` is `+0.0`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_transpose_writes_the_transposed_f16_table() {
    use infr_core::DType;
    use infr_core::backend::BufferUsage;
    let be = be_with(|_| {});
    let run = |dtype: DType, bytes: &[u8], ne: usize, vocab: usize| -> Vec<u16> {
        let t = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(t.as_ref(), bytes).unwrap();
        let d = be.alloc(ne * vocab * 2, BufferUsage::Weights).unwrap();
        let rec = be.recorder().unwrap();
        rec.embed_transpose(dtype, t.as_ref(), d.as_ref(), ne, vocab)
            .unwrap();
        rec.finish().unwrap();
        let mut out = vec![0u8; ne * vocab * 2];
        be.download(d.as_ref(), &mut out).unwrap();
        out.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    };
    let transpose = |decoded: &[f32], ne: usize, vocab: usize| -> Vec<u16> {
        (0..ne * vocab)
            .map(|i| {
                let (e, v) = (i / vocab, i % vocab);
                half::f16::from_f32(decoded[v * ne + e]).to_bits()
            })
            .collect()
    };
    // F16 table: values with a sign and a fraction, so the transpose cannot be a copy.
    let (ne, vocab) = (64usize, 5usize);
    let f16_vals: Vec<f32> = (0..vocab * ne)
        .map(|i| ((i * 7) % 53) as f32 * 0.25 - 6.5)
        .collect();
    let f16_bytes: Vec<u8> = f16_vals
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
        .collect();
    assert_eq!(
        run(DType::F16, &f16_bytes, ne, vocab),
        transpose(&f16_vals, ne, vocab),
        "an f16 table"
    );
    // F32 table: exact f16 midpoints (round-to-nearest-even decides each) and plain values.
    let f32_vals: Vec<f32> = (0..vocab * ne)
        .map(|i| match i % 4 {
            0 => 1.0 + 2f32.powi(-11) + 2f32.powi(-10) * (i % 3) as f32, // exact midway values
            1 => -(2.0 + 2f32.powi(-10) * (i % 5) as f32 + 2f32.powi(-11)),
            2 => ((i * 13) % 97) as f32 / 37.0,
            _ => 1e-6 * i as f32,
        })
        .collect();
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        run(DType::F32, &f32_bytes, ne, vocab),
        transpose(&f32_vals, ne, vocab),
        "an f32 table at f16 midpoints"
    );
    // Q6_K table (the real 26B model's table format): 210-byte blocks of 256 elements, d = 1.0,
    // deterministic payload bytes. The transpose is held to the GPU's own gather decode
    // (`embed_gather`, the same `dqblk`) bit for bit, and to the host dequant's f16 rounding
    // except where the two decoders' f32 product order rounds an f16 differently.
    let (ne, vocab) = (256usize, 3usize);
    let (block_elems, block_bytes) = infr_gguf::block_layout(DType::Q6K);
    assert_eq!((block_elems, block_bytes), (256, 210));
    let mut q6 = vec![0u8; vocab * ne / block_elems * block_bytes];
    for (i, b) in q6.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for v in 0..vocab {
        q6[v * block_bytes + 208..v * block_bytes + 210].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let got = run(DType::Q6K, &q6, ne, vocab);
    // `embed_gather` over the same table with every row's id: the GPU's f32 decode,
    // f16-rounded by the host, transposed.
    let t = be.alloc(q6.len(), BufferUsage::Weights).unwrap();
    be.upload(t.as_ref(), &q6).unwrap();
    let ids: Vec<i32> = (0..vocab as i32).collect();
    let id_buf = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(id_buf.as_ref(), bytemuck::cast_slice(&ids))
        .unwrap();
    let y = be.alloc(vocab * ne * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.embed_gather(
        DType::Q6K,
        t.as_ref(),
        id_buf.as_ref(),
        y.as_ref(),
        vocab,
        ne,
        1.0,
    )
    .unwrap();
    rec.finish().unwrap();
    let mut decoded = vec![0f32; vocab * ne];
    be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut decoded))
        .unwrap();
    assert_eq!(
        got,
        transpose(&decoded, ne, vocab),
        "the Q6_K transpose is not the GPU gather decode's transposition"
    );
    let host_decode: Vec<f32> = q6
        .as_chunks::<210>()
        .0
        .iter()
        .flat_map(|b| infr_gguf::dequant::dequant_block(DType::Q6K, b).unwrap())
        .collect();
    let host = transpose(&host_decode, ne, vocab);
    let apart: Vec<(usize, u16, u16, f32)> = got
        .iter()
        .zip(&host)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| {
            let (e, v) = (i / vocab, i % vocab);
            (i, *a, *b, host_decode[v * ne + e])
        })
        .collect();
    for &(i, a, b, v) in &apart {
        assert_eq!(
            (a, b, v),
            (0x8000, 0x0000, 0.0),
            "entry {i}: the Q6_K decode differs from the host's beyond the sign of zero"
        );
    }
}

/// The 64-bit row fold an f16 table takes at the BYTE cap gathers the same rows as the u32
/// element path. The byte cap is lowered under the table's size (elements left at the real
/// cap), so the small table takes the fold `embed_gather_folds` now routes byte-capped tables
/// to.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_gather_f16_byte_cap_fold_matches_the_element_path() {
    use infr_core::backend::BufferUsage;
    let be = be_with(|_| {});
    let (n_rows, ne) = (16usize, 256usize);
    let table: Vec<half::f16> = (0..n_rows * ne)
        .map(|i| half::f16::from_f32((i as f32 * 0.37).sin()))
        .collect();
    let w = be.alloc(n_rows * ne * 2, BufferUsage::Weights).unwrap();
    let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    be.upload(w.as_ref(), &bytes).unwrap();
    let ids: [i32; 4] = [3, 0, 7, 12];
    let id_buf = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(id_buf.as_ref(), bytemuck::cast_slice(&ids))
        .unwrap();
    let byte_cap = (n_rows * ne * 2 / 2) as u64;
    assert!(embed_gather_folds(
        n_rows,
        ne,
        ne * 2,
        (BDA_CHUNK_UNIT_MAX, byte_cap)
    ));
    let run = |fold: bool| -> Vec<f32> {
        let y = be
            .alloc(ids.len() * ne * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        let go = || {
            rec.embed_gather(
                infr_core::DType::F16,
                w.as_ref(),
                id_buf.as_ref(),
                y.as_ref(),
                ids.len(),
                ne,
                1.0,
            )
            .unwrap()
        };
        if fold {
            with_bda_chunk_caps(BDA_CHUNK_UNIT_MAX, byte_cap, go);
        } else {
            go();
        }
        rec.finish().unwrap();
        let mut out = vec![0f32; ids.len() * ne];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };
    let want: Vec<f32> = ids
        .iter()
        .flat_map(|&r| table[r as usize * ne..(r as usize + 1) * ne].iter())
        .map(|v| v.to_f32())
        .collect();
    assert_eq!(run(false), want, "element-offset path");
    assert_eq!(run(true), want, "64-bit row fold");
}

/// Lowered addressing caps (`INFR_BDA_CHUNK_BYTES`) can push any table onto the 64-bit row
/// fold; one whose row stride is not word-aligned (Q4_0 at ne=32: 18 bytes) is refused with an
/// error the caller can return, never a panic.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_gather_refuses_a_forced_fold_on_an_unaligned_row() {
    use infr_core::backend::BufferUsage;
    let be = be_with(|_| {});
    let (n_rows, ne) = (16usize, 32usize);
    let (be_blk, bb) = infr_gguf::block_layout(infr_core::DType::Q4_0);
    let stride = ne / be_blk * bb;
    assert!(!stride.is_multiple_of(4));
    let w = be.alloc(n_rows * stride, BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), &vec![0u8; n_rows * stride]).unwrap();
    let ids = be.alloc(4, BufferUsage::Activations).unwrap();
    be.upload(ids.as_ref(), &0i32.to_le_bytes()).unwrap();
    let y = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let err = with_bda_chunk_caps(BDA_CHUNK_UNIT_MAX, 64, || {
        rec.embed_gather(
            infr_core::DType::Q4_0,
            w.as_ref(),
            ids.as_ref(),
            y.as_ref(),
            1,
            ne,
            1.0,
        )
    })
    .expect_err("a forced fold on an unaligned row must be refused");
    assert!(
        err.to_string().contains("non-word-aligned row stride"),
        "{err}"
    );
}

/// A row the gather kernels cannot read is refused by `embed_gather` itself, with an error: one
/// off the 32-element grid, and one on it that splits a block of its dtype.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn embed_gather_refuses_a_row_its_kernels_cannot_read() {
    use infr_core::DType;
    use infr_core::backend::BufferUsage;
    let be = be_with(|_| {});
    let buf = |usage| be.alloc(1 << 12, usage).unwrap();
    let w = buf(BufferUsage::Weights);
    let (ids, y) = (buf(BufferUsage::Activations), buf(BufferUsage::Activations));
    let rec = be.recorder().unwrap();
    for (dtype, ne) in [(DType::F16, 8), (DType::Q4K, 32)] {
        let err = rec
            .embed_gather(dtype, w.as_ref(), ids.as_ref(), y.as_ref(), 1, ne, 1.0)
            .expect_err("a row the kernels cannot read")
            .to_string();
        assert!(err.contains(&format!("table row (ne={ne})")), "{err}");
    }
    rec.finish().unwrap();
}

/// The host picks `hadamard.comp`'s build by `HADAMARD_NARROW_BLOCK`,
/// `HADAMARD_S512_BLOCK`, `HADAMARD_S1024_BLOCK` and `HADAMARD_MAX_BLOCK`, and a `-DHAD_S`
/// narrower than the block it is handed would leave output unwritten: the build list
/// (`build/shaders/misc.rs`) must compile each build with those exact limits, the wide one taking
/// a block per workgroup (the host dispatches a workgroup per block for it). It checks only the
/// build list's defines against the host constants, not the shader's thread count or the
/// accessor list's stems.
#[test]
fn hadamard_builds_hold_the_host_chunks() {
    let build: String = include_str!("../../../build/shaders/misc.rs")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .replace(",)", ")")
        .replace(",]", "]");
    for (name, chunk, extra) in [
        ("hadamard_s128", HADAMARD_NARROW_BLOCK, ""),
        (
            "hadamard_s512",
            HADAMARD_S512_BLOCK,
            ",\"-DHAD_ONE_BLOCK\",\"-DHAD_SHUFFLE\"",
        ),
        (
            "hadamard_s1024",
            HADAMARD_S1024_BLOCK,
            ",\"-DHAD_ONE_BLOCK\",\"-DHAD_SHUFFLE\"",
        ),
        (
            "hadamard",
            infr_core::graph::HADAMARD_MAX_BLOCK as usize,
            ",\"-DHAD_ONE_BLOCK\"",
        ),
    ] {
        let entry = format!("(\"hadamard\",\"{name}\",&[\"-DHAD_S={chunk}\"{extra}])");
        assert!(
            build.contains(&entry),
            "build/shaders/misc.rs no longer builds {name} with a {chunk}-element workgroup \
             limit and defines [{extra}]"
        );
    }
}

/// The narrow build's block, the shuffle builds' blocks, and wide-build blocks between and past
/// them.
const HADAMARD_TEST_BLOCKS: [usize; 5] = [128, 256, 512, 1024, 2048];
/// Blocks (a workgroup each) a [`run_hadamard`] case transforms, one more than
/// [`HADAMARD_TEST_SPLIT`] so the grid has a second row.
const HADAMARD_TEST_ROWS: usize = HADAMARD_TEST_SPLIT as usize + 1;
/// `dispatch_wide`'s split point for [`run_hadamard`].
const HADAMARD_TEST_SPLIT: u32 = 4;
/// Workgroups of [`run_hadamard`]'s split grid past the last block.
const HADAMARD_TEST_PADDING: usize = 2 * HADAMARD_TEST_SPLIT as usize - HADAMARD_TEST_ROWS;

/// Whether `be` takes the shuffle build for `block`: the device has subgroup shuffle and the
/// build's workgroup is within its limits. Read from the device, not from `hadamard_build`, which
/// the tests hold to it.
pub fn takes_shuffle_build(be: &VulkanBackend, block: usize, q8: bool) -> bool {
    let spv = match (block, q8) {
        (HADAMARD_S512_BLOCK, false) => crate::kernels::hadamard_s512_spv(),
        (HADAMARD_S512_BLOCK, true) => crate::kernels::hadamard_s512_q8_spv(),
        (HADAMARD_S1024_BLOCK, false) => crate::kernels::hadamard_s1024_spv(),
        (HADAMARD_S1024_BLOCK, true) => crate::kernels::hadamard_s1024_q8_spv(),
        _ => return false,
    };
    be.shared.subgroup_shuffle
        && be.kernel_limits().admits(
            spv,
            crate::spec::Shape::Params(Recorder::hadamard_params(be, 256)),
            be.shared.wave64,
        )
}

/// One transform of [`HADAMARD_TEST_ROWS`] one-block rows with `dispatch_wide`'s split point at
/// `split`: the grids it recorded, and `dst`, `qa`, `dact` and `sact` whole. Every buffer has
/// room for what the [`HADAMARD_TEST_PADDING`] workgroups of a [`HADAMARD_TEST_SPLIT`] grid
/// would reach, so a write of theirs lands in the tail instead of outside the buffer.
fn run_hadamard(
    be: &VulkanBackend,
    block: usize,
    inverse: bool,
    q8: bool,
    split: Option<u32>,
) -> (crate::recorder::TestGrids, [Vec<u8>; 4]) {
    let (rows, n) = (HADAMARD_TEST_ROWS, block);
    let total = rows * n;
    let room = total + HADAMARD_TEST_PADDING * block;
    let x: Vec<f32> = (0..room)
        .map(|i| (((i * 13 + 9) % 29) as f32 - 14.0) * 0.05)
        .collect();
    let s = 1.0 / (block as f32).sqrt();
    let signs: Vec<f32> = (0..n)
        .map(|i| if (i * 7 + i / 3) % 5 < 2 { -s } else { s })
        .collect();
    let upload = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let (xb, sb) = (upload(&x), upload(&signs));
    let sizes = [room * 4, room, room / 32 * 2, room / 32 * 2];
    let out = sizes.map(|bytes| nan_buffer(be, bytes, BufferUsage::Activations));
    let [y, qa, dact, sact] = &out;
    let (_, grids) = record_counting_grids(be, split, |rec| {
        let (x, signs, y) = (xb.as_ref(), sb.as_ref(), y.as_ref());
        if q8 {
            rec.hadamard_q8(
                x,
                signs,
                y,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                rows,
                n,
                block,
                inverse,
                None,
            )
        } else {
            rec.hadamard(x, signs, y, rows, n, block, inverse, None)
        }
        .unwrap();
    });
    let bytes = std::array::from_fn(|i| {
        let mut v = vec![0u8; sizes[i]];
        be.download(out[i].as_ref(), &mut v).unwrap();
        v
    });
    (grids, bytes)
}

/// Each block dispatches the build its size picks, the one `hadamard_build` names: the narrow
/// one up to `HADAMARD_NARROW_BLOCK`, the shuffle ones for their blocks where the device can run
/// them, the wide one for the rest.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn each_hadamard_block_dispatches_the_build_picked_for_it() {
    let be = be_with(|_| {});
    for q8 in [false, true] {
        for block in HADAMARD_TEST_BLOCKS {
            let shuffle = takes_shuffle_build(&be, block, q8);
            if !shuffle && [HADAMARD_S512_BLOCK, HADAMARD_S1024_BLOCK].contains(&block) {
                infr_testkit::note_skip(&format_args!(
                    "no subgroup shuffle, or the workgroup is past the device's limits; \
                     block {block} q8={q8} runs wide"
                ));
            }
            let stem = match block {
                128 => "hadamard_s128",
                512 if shuffle => "hadamard_s512",
                1024 if shuffle => "hadamard_s1024",
                _ => "hadamard",
            };
            let want = format!("{stem}{}", if q8 { "_q8" } else { "" });
            let (grids, _) = run_hadamard(&be, block, false, q8, None);
            let ran: Vec<&str> = grids.iter().map(|(name, _)| *name).collect();
            assert_eq!(ran, [want.as_str()], "block {block} q8={q8}");
            assert_eq!(
                ran,
                [Recorder::hadamard_build(&be, block, q8).0],
                "block {block} q8={q8}: not the build `hadamard_build` names"
            );
        }
    }
}

/// A split grid writes what the unsplit one does: its second row takes the blocks past the split
/// and its padding workgroups write nothing. A padding workgroup would write past the output, so
/// the whole buffers are compared, with the room behind it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_split_hadamard_grid_writes_what_the_unsplit_one_does() {
    let be = be_with(|_| {});
    for q8 in [false, true] {
        for block in HADAMARD_TEST_BLOCKS {
            let (_, whole) = run_hadamard(&be, block, true, q8, None);
            let (grids, split) = run_hadamard(&be, block, true, q8, Some(HADAMARD_TEST_SPLIT));
            let [(name, grid)] = grids[..] else {
                panic!("block {block}: {grids:?} is not one dispatch");
            };
            assert_eq!(grid, [HADAMARD_TEST_SPLIT, 2, 1], "{name}: not split");
            let total = HADAMARD_TEST_ROWS * block;
            let written = [total * 4, total, total / 32 * 2, total / 32 * 2];
            // Equal bytes prove nothing if neither run wrote them.
            assert!(
                whole[0][..written[0]]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|c| f32::from_ne_bytes(*c).is_finite()),
                "{name} block={block}: the unsplit grid left dst unwritten"
            );
            let outputs = if q8 { 4 } else { 1 };
            let untouched = 0x7FC0u16.to_ne_bytes();
            for (i, what) in ["dst", "qa", "dact", "sact"]
                .iter()
                .enumerate()
                .take(outputs)
            {
                assert!(
                    whole[i][..written[i]]
                        .iter()
                        .zip(untouched.iter().cycle())
                        .any(|(a, b)| a != b),
                    "{name} block={block}: the unsplit grid left {what} unwritten"
                );
                assert!(
                    split[i][written[i]..]
                        .iter()
                        .zip(untouched.iter().cycle())
                        .all(|(a, b)| a == b),
                    "{name} block={block}: a padding workgroup wrote {what}"
                );
                assert!(
                    split[i] == whole[i],
                    "{name} block={block}: the split grid's {what} differs from the unsplit one's"
                );
            }
        }
    }
}

/// Where the shuffle builds run, the wide build a device without them falls back to gives the
/// same bits.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_wide_hadamard_fallback_is_the_shuffle_build_bit_for_bit() {
    let be = be_with(|_| {});
    let mut wide = be_with(|_| {});
    std::sync::Arc::get_mut(&mut wide.shared)
        .expect("nothing else holds a new backend's shared state")
        .subgroup_shuffle = false;
    for q8 in [false, true] {
        for block in [HADAMARD_S512_BLOCK, HADAMARD_S1024_BLOCK] {
            if !takes_shuffle_build(&be, block, q8) {
                infr_testkit::note_skip(&format_args!(
                    "no subgroup shuffle, or the workgroup is past the device's limits; \
                     block {block} q8={q8} runs wide"
                ));
                continue;
            }
            for inverse in [false, true] {
                let (shuffle_grids, shuffle_out) = run_hadamard(&be, block, inverse, q8, None);
                let (wide_grids, wide_out) = run_hadamard(&wide, block, inverse, q8, None);
                let suffix = if q8 { "_q8" } else { "" };
                assert_eq!(shuffle_grids[0].0, format!("hadamard_s{block}{suffix}"));
                assert_eq!(wide_grids[0].0, format!("hadamard{suffix}"));
                for ((what, a), b) in ["dst", "qa", "dact", "sact"]
                    .iter()
                    .zip(&shuffle_out)
                    .zip(&wide_out)
                {
                    assert!(
                        a == b,
                        "block={block} q8={q8} inverse={inverse}: the wide build's {what} differs"
                    );
                }
            }
        }
    }
}
