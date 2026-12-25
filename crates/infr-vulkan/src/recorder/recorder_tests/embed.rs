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
