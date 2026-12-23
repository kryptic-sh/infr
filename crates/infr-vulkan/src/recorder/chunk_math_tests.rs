//! Pure geometry tests for the chunked-dispatch split (`bda_out_f_chunks`) — no GPU. Proves the
//! output-row chunking stays under both u32 addressing caps, covers every row exactly once,
//! keeps chunk starts binding-offset aligned, and fails loudly (never loops) on an un-chunkable
//! single row. This is the math a `>= 2^32`-element lm_head/embed relies on to run at all.
use super::{bda_out_f_chunks, check_bda_chunk_cap, OutRowChunk, BDA_CHUNK_ROW_ALIGN};
use infr_core::DType;

const CHUNK_MAX_SIZE: u64 = 1 << 32; // the production element/byte cap

fn assert_covers(chunks: &[OutRowChunk], out_f: usize, in_f: usize, dtype: DType, byte_cap: u64) {
    assert_covers_with_base(chunks, out_f, in_f, 0, dtype, CHUNK_MAX_SIZE, byte_cap);
}

fn assert_covers_with_base(
    chunks: &[OutRowChunk],
    out_f: usize,
    in_f: usize,
    w_base: usize,
    dtype: DType,
    elem_cap: u64,
    byte_cap: u64,
) {
    let (be, bb) = infr_gguf::block_layout(dtype);
    let row_bytes = ((in_f / be) * bb) as u64;
    let base_bytes = ((w_base / be) * bb) as u64;
    // Contiguous, gap-free cover of [0, out_f) with aligned, cap-respecting chunks.
    let mut next = 0usize;
    for c in chunks {
        assert_eq!(c.o0, next, "chunks must be contiguous");
        assert_eq!(
            c.o0 % BDA_CHUNK_ROW_ALIGN,
            0,
            "chunk start must be row-aligned"
        );
        assert_eq!(
            c.byte_off % 4,
            0,
            "chunk byte_off must stay 4-byte aligned for ArenaWords"
        );
        assert_eq!(
            c.w_base % be,
            0,
            "residual chunk w_base must be a whole number of blocks"
        );
        let rem_bytes = ((c.w_base / be) * bb) as u64;
        assert_eq!(
            c.byte_off + rem_bytes,
            base_bytes + (c.o0 as u64) * row_bytes,
            "byte_off + rem_bytes must equal exact byte offset of slice row o0"
        );
        assert!(c.n >= 1);
        assert!(
            c.w_base as u64 + (c.n as u64) * (in_f as u64) < elem_cap,
            "chunk elements under the cap"
        );
        assert!(
            rem_bytes + (c.n as u64) * row_bytes < byte_cap,
            "chunk bytes under the cap"
        );
        next += c.n;
    }
    assert_eq!(
        next, out_f,
        "chunks must cover every output row exactly once"
    );
}

#[test]
fn whole_tensor_is_one_chunk_at_production_caps() {
    // A real 151936-vocab x 5120 lm_head (778M elems, ~1.5 GiB Q4_K) fits under both caps: one
    // chunk, byte_off 0 — byte-identical to the unchunked dispatch. Every shipping model.
    let c = bda_out_f_chunks(DType::Q4K, 5120, 151936, 0, CHUNK_MAX_SIZE, CHUNK_MAX_SIZE).unwrap();
    assert_eq!(
        c,
        vec![OutRowChunk {
            o0: 0,
            n: 151936,
            byte_off: 0,
            w_base: 0,
        }]
    );
}

#[test]
fn breaching_lm_head_splits_and_covers() {
    // 262144-vocab x 16384 hidden = 4.295G elems (> 2^32) at Q4_K (~2.3 GiB, under the byte
    // cap): the first plausible real breach. Must split on element boundaries and cover fully.
    let (in_f, out_f) = (16384, 262144);
    let c = bda_out_f_chunks(DType::Q4K, in_f, out_f, 0, CHUNK_MAX_SIZE, CHUNK_MAX_SIZE).unwrap();
    assert!(c.len() >= 2, "a 4.3G-element tensor must split");
    assert_covers(&c, out_f, in_f, DType::Q4K, CHUNK_MAX_SIZE);
}

#[test]
fn exact_cap_and_one_below() {
    // `< cap` is strict: a whole-tensor element count of exactly 2^32 splits; 2^32 - align does
    // not. Use F16 (1 elem/row-unit) with in_f == align so out_f is the element count / align.
    let in_f = BDA_CHUNK_ROW_ALIGN; // 64
    let at_cap = (CHUNK_MAX_SIZE / in_f as u64) as usize; // out_f * in_f == 2^32 exactly
    let split = bda_out_f_chunks(DType::F16, in_f, at_cap, 0, CHUNK_MAX_SIZE, u64::MAX).unwrap();
    assert!(split.len() >= 2, "exactly-at-cap must split");
    assert_covers(&split, at_cap, in_f, DType::F16, u64::MAX);
    // One aligned group of rows below the cap still fits in a single chunk.
    let below =
        bda_out_f_chunks(DType::F16, in_f, at_cap - in_f, 0, CHUNK_MAX_SIZE, u64::MAX).unwrap();
    assert_eq!(below.len(), 1);
}

#[test]
fn one_over_cap_splits() {
    let in_f = 1024usize;
    let out_f = (CHUNK_MAX_SIZE / in_f as u64) as usize + 1; // one row past 2^32 elements
    let c = bda_out_f_chunks(DType::F16, in_f, out_f, 0, CHUNK_MAX_SIZE, u64::MAX).unwrap();
    assert!(c.len() >= 2);
    assert_covers(&c, out_f, in_f, DType::F16, u64::MAX);
}

#[test]
fn non_divisible_row_count_has_remainder_tail() {
    // A forced-small cap that yields max_rows = 640, out_f = 2000 → 640,640,640,80.
    let (in_f, out_f) = (1024usize, 2000usize);
    let elem_cap = 640 * 1024 + 5; // by_elem floor(645/1024*... )-> 640 rows
    let c = bda_out_f_chunks(DType::F16, in_f, out_f, 0, elem_cap as u64, u64::MAX).unwrap();
    assert_covers(&c, out_f, in_f, DType::F16, u64::MAX);
    assert_eq!(
        c.last().unwrap().n,
        out_f % 640,
        "the tail chunk is the remainder"
    );
    assert!(c.last().unwrap().n < 640);
}

#[test]
fn byte_cap_binds_before_element_cap_for_f16() {
    // F16 is 2 bytes/elem, so the 4 GiB byte cap trips at 2^31 elements — half the element cap.
    // With the element cap lifted, chunking is driven purely by bytes.
    let (in_f, out_f) = (2048usize, 1_500_000usize); // 3.07G elems, 6.14 GiB
    let c = bda_out_f_chunks(DType::F16, in_f, out_f, 0, u64::MAX, CHUNK_MAX_SIZE).unwrap();
    assert!(
        c.len() >= 2,
        "the byte cap must force a split even below the element cap"
    );
    assert_covers(&c, out_f, in_f, DType::F16, CHUNK_MAX_SIZE);
}

#[test]
fn single_row_too_big_errors_no_infinite_loop() {
    // A single row that already breaches (in_f itself past the element cap) is un-chunkable —
    // it must Err, not loop forever trying to fit a zero-row chunk.
    let huge_in_f = (CHUNK_MAX_SIZE as usize) + 4096; // one row >= 2^32 elements
    assert!(bda_out_f_chunks(DType::F16, huge_in_f, 10, 0, CHUNK_MAX_SIZE, u64::MAX).is_err());
    // Same guard under a forced-tiny cap smaller than one aligned group of rows.
    assert!(bda_out_f_chunks(DType::F16, 4096, 10, 0, 4096, u64::MAX).is_err());
}

#[test]
fn nonzero_slice_offset_folds_into_chunk_base() {
    // Fused-QKV decode (e.g. K slice at w_base = qrow * in_f, V slice at (qrow + kvrow) * in_f)
    // under a lowered element cap: `w_base` folds cleanly into each chunk's 4-byte-aligned
    // `byte_off` with `chunk.w_base == 0`.
    let (in_f, qrow, kvrow) = (1024usize, 1024usize, 256usize);
    let k_base = qrow * in_f;
    let v_base = (qrow + kvrow) * in_f;
    let elem_cap = (128 * in_f + 1) as u64; // fits 128 rows per chunk
    for (dt, base) in [
        (DType::Q4K, k_base),
        (DType::Q4K, v_base),
        (DType::Q8_0, v_base),
        (DType::F16, k_base),
    ] {
        let chunks = bda_out_f_chunks(dt, in_f, kvrow, base, elem_cap, u64::MAX).unwrap();
        assert_eq!(chunks.len(), 2, "{dt:?}: 256 rows at 128/chunk -> 2 chunks");
        assert!(
            chunks.iter().all(|c| c.w_base == 0),
            "{dt:?}: 4-byte aligned w_base folds completely"
        );
        assert_covers_with_base(&chunks, kvrow, in_f, base, dt, elem_cap, u64::MAX);
    }

    // When `w_base` alone pushes the slice past the cap while the slice itself fits, folding
    // `w_base` into `byte_off` produces a single chunk without splitting `out_f`.
    let single_cap = (kvrow * in_f + 1) as u64;
    let single = bda_out_f_chunks(DType::Q4K, in_f, kvrow, v_base, single_cap, u64::MAX).unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].w_base, 0);
    assert_covers_with_base(
        &single,
        kvrow,
        in_f,
        v_base,
        DType::Q4K,
        single_cap,
        u64::MAX,
    );

    // Sub-dword block offset (Q8_0 has 34-byte blocks, so 1 block = 34 bytes is not 4-byte
    // aligned): the aligned prefix folds into `byte_off`, leaving 1 block (32 elems) in
    // `chunk.w_base` so `ArenaWords` stays 4-byte aligned.
    let odd_block_base = 3 * 32; // 3 blocks = 102 bytes -> 2 blocks (68 bytes) folded, 1 block (32 elems) residual
    let odd_cap = (128 * in_f + 33) as u64;
    let odd = bda_out_f_chunks(DType::Q8_0, in_f, 256, odd_block_base, odd_cap, u64::MAX).unwrap();
    assert_eq!(odd.len(), 2);
    assert!(odd.iter().all(|c| c.w_base == 32 && c.byte_off % 4 == 0));
    assert_covers_with_base(
        &odd,
        256,
        in_f,
        odd_block_base,
        DType::Q8_0,
        odd_cap,
        u64::MAX,
    );

    // A nonzero offset on a NON-breaching tensor keeps the zero-cost single-chunk path.
    let unsplit =
        bda_out_f_chunks(DType::F16, 1024, 4096, 512, CHUNK_MAX_SIZE, CHUNK_MAX_SIZE).unwrap();
    assert_eq!(
        unsplit,
        vec![OutRowChunk {
            o0: 0,
            n: 4096,
            byte_off: 0,
            w_base: 512,
        }]
    );
}

#[test]
fn in_f_or_w_base_not_block_multiple_errors() {
    // A row or slice offset that isn't a whole number of blocks would mis-map byte offsets.
    assert!(bda_out_f_chunks(DType::Q4K, 100, 4096, 0, CHUNK_MAX_SIZE, CHUNK_MAX_SIZE).is_err());
    assert!(bda_out_f_chunks(DType::Q4K, 1024, 4096, 100, CHUNK_MAX_SIZE, CHUNK_MAX_SIZE).is_err());
}

#[test]
fn check_bda_chunk_cap_refuses_too_small_and_accepts_minimum() {
    let mut vk = infr_core::config::VulkanCfg::default();
    // Default caps accept normal dense weights.
    check_bda_chunk_cap("blk.0.ffn_down.weight", DType::Q4K, 1024, 4096, &vk).unwrap();

    // Minimum element cap for in_f = 1024 is 64 * 1024 + 1 = 65537.
    vk.bda_chunk_elems = Some(65536);
    let err = check_bda_chunk_cap("blk.0.ffn_down.weight", DType::Q4K, 1024, 4096, &vk)
        .expect_err("cap below 64-row minimum must fail");
    assert!(err.contains("kernels.vulkan.bda_chunk_elems"), "{err}");
    assert!(err.contains("65537"), "{err}");

    vk.bda_chunk_elems = Some(65537);
    check_bda_chunk_cap("blk.0.ffn_down.weight", DType::Q4K, 1024, 4096, &vk).unwrap();

    // Minimum byte cap for in_f = 1024 Q4K (row_bytes = 4 * 144 = 576) is 64 * 576 + 1 = 36865.
    vk.bda_chunk_elems = None;
    vk.bda_chunk_bytes = Some(36864);
    let err = check_bda_chunk_cap("blk.0.attn_q.weight", DType::Q4K, 1024, 4096, &vk)
        .expect_err("byte cap below 64-row minimum must fail");
    assert!(err.contains("kernels.vulkan.bda_chunk_bytes"), "{err}");
    assert!(err.contains("36865"), "{err}");

    vk.bda_chunk_bytes = Some(36865);
    check_bda_chunk_cap("blk.0.attn_q.weight", DType::Q4K, 1024, 4096, &vk).unwrap();
}
