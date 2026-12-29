use super::*;

/// EXL3 trellis tiles are not a per-row block format: every row-wise entry point refuses the
/// dtype by name rather than size or decode it wrongly.
#[test]
fn exl3_has_no_row_wise_block_path() {
    assert_eq!(block_layout(DType::Exl3), (0, 0));
    assert_eq!(checked_tensor_nbytes(DType::Exl3, 256), None);
    let e = dequant::dequant_block(DType::Exl3, &[0u8; 64])
        .expect_err("EXL3 has no per-row dequant")
        .to_string();
    assert!(
        e.contains("EXL3 trellis tiles have no per-row dequant"),
        "{e}"
    );
    let Err(e) = dequant::dequant_factored(DType::Exl3, &[0u8; 64]) else {
        panic!("EXL3 has no factored form");
    };
    assert!(e.to_string().contains("Exl3"), "{e}");
}

#[test]
#[should_panic(expected = "EXL3, which has no per-row block size")]
fn nbytes_of_exl3_is_refused_loudly() {
    let _ = nbytes(DType::Exl3, 256);
}

use std::io::Write;

/// An error's text and that of every source under it, as a caller that prints the chain reads it.
pub fn chain(e: &(dyn std::error::Error + 'static)) -> String {
    std::iter::successors(Some(e), |&e| e.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
}

// ── fixture builder ───────────────────────────────────────────────────────

fn u32_le(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}
fn u64_le(v: u64) -> [u8; 8] {
    v.to_le_bytes()
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&u32_le(v));
}
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&u64_le(v));
}
fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    push_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

/// Build a minimal valid GGUF v3 file in memory: 2 metadata KVs
/// (`test.block_count` = UINT32 30, `general.architecture` = STRING "diffusion-gemma")
/// and 1 tensor (`tensor0`, F32, shape [4], 16 bytes of zeros).
pub fn build_fixture() -> Vec<u8> {
    let mut b: Vec<u8> = Vec::new();

    // header
    push_u32(&mut b, GGUF_MAGIC); // magic
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 1); // tensor_count
    push_u64(&mut b, 2); // kv_count

    // KV 1: "test.block_count" = UINT32 30
    push_gguf_str(&mut b, "test.block_count");
    push_u32(&mut b, 4); // GGUF_TYPE_UINT32
    push_u32(&mut b, 30);

    // KV 2: "general.architecture" = STRING "diffusion-gemma"
    push_gguf_str(&mut b, "general.architecture");
    push_u32(&mut b, 8); // GGUF_TYPE_STRING
    push_gguf_str(&mut b, "diffusion-gemma");

    // tensor info: "tensor0" F32 [4] offset=0
    push_gguf_str(&mut b, "tensor0");
    push_u32(&mut b, 1); // n_dims
    push_u64(&mut b, 4); // dim[0] = 4 elements
    push_u32(&mut b, 0); // ggml_type = F32
    push_u64(&mut b, 0); // offset = 0

    // pad to 32-byte alignment
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }

    // tensor data: 4 × f32 = 16 bytes
    b.extend_from_slice(&[0u8; 16]);

    b
}

// ── helper: write fixture to a named temp file ────────────────────────────

/// A fixture file with no handle left open on it, deleted on drop. Windows refuses to open a model
/// that somebody still holds open for writing.
pub struct TempFile(tempfile::TempPath);

impl TempFile {
    pub fn path(&self) -> &Path {
        &self.0
    }
}

pub fn write_temp_gguf(bytes: &[u8]) -> TempFile {
    let mut f =
        infr_plat::test_support::retry_denied(tempfile::NamedTempFile::new).expect("tempfile");
    f.write_all(bytes).expect("write fixture");
    f.flush().expect("flush");
    TempFile(f.into_temp_path())
}

/// Closing the helper's handle keeps the delete on drop, of a file that has been mapped too.
#[test]
fn a_fixture_file_is_deleted_on_drop() {
    let path;
    {
        let tmp = write_temp_gguf(&build_fixture());
        let _gguf = Gguf::open(tmp.path()).expect("open fixture");
        path = tmp.path().to_path_buf();
        assert!(path.exists());
    }
    assert!(!path.exists(), "{} was left behind", path.display());
}

/// Move `path`'s modification time well clear of the original and change nothing else: a test
/// writes fast enough to land in the same mtime tick on a coarse filesystem. Windows is asked for
/// the right to set attributes alone, which the share mode of a mapped model does not refuse.
fn bump_mtime(path: &Path) {
    let mut options = std::fs::OpenOptions::new();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
        options.access_mode(FILE_WRITE_ATTRIBUTES);
    }
    #[cfg(not(windows))]
    options.write(true);
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
    options
        .open(path)
        .expect("open to set the time")
        .set_times(std::fs::FileTimes::new().set_modified(later))
        .expect("bump mtime");
}

/// Windows refuses a new writer of a model that is open (`ERROR_SHARING_VIOLATION`), a truncation
/// included.
#[cfg(windows)]
pub fn assert_writer_refused(path: &Path) {
    let e = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect_err("a writer of an open model must be refused");
    assert_eq!(
        e.raw_os_error(),
        Some(crate::mapping::ERROR_SHARING_VIOLATION),
        "{e}"
    );
}

// ── offline fixture test ──────────────────────────────────────────────────

#[test]
fn fixture_gguf_round_trip() {
    let bytes = build_fixture();
    let tmp = write_temp_gguf(&bytes);
    let gguf = Gguf::open(tmp.path()).expect("open fixture");

    // metadata
    assert_eq!(
        gguf.metadata().u64("test.block_count"),
        Some(30),
        "test.block_count should be 30"
    );
    assert_eq!(
        gguf.metadata().str("general.architecture"),
        Some("diffusion-gemma"),
        "general.architecture should be 'diffusion-gemma'"
    );

    // tensor directory
    let tensors = gguf.tensors();
    assert_eq!(tensors.len(), 1, "should have 1 tensor");
    let t = &tensors[0];
    assert_eq!(t.name, "tensor0");
    assert_eq!(t.dtype, DType::F32);
    assert_eq!(t.shape, vec![4]);
    assert_eq!(t.nbytes, 16);

    // data region
    let data = gguf.tensor_bytes("tensor0").expect("tensor_bytes");
    assert_eq!(data.len(), 16, "tensor bytes should be 16");

    // chat_template absent → None
    assert!(gguf.chat_template().is_none());
}

// ── madvise hints are transparent ─────────────────────────────────────────

/// The best-effort `madvise` hints applied to the weight mmap in `Gguf::open`
/// (`WillNeed`, and `HugePage` on Linux) must not change what the mapping reads
/// back. Open the fixture and assert the tensor bytes are byte-for-byte identical
/// to the raw tensor-data region of the source buffer — i.e. the hint is a no-op
/// on observable content. This is the only path that exercises the advise() calls.
///
/// Deliberately NOT asserted here: that the mapping keeps reading the ORIGINAL bytes
/// after the file is rewritten. It does not, and cannot — see the unenforced invariant
/// on [`Gguf::open`].
#[test]
fn madvise_hints_are_transparent() {
    let bytes = build_fixture();
    let tmp = write_temp_gguf(&bytes);
    let gguf = Gguf::open(tmp.path()).expect("open fixture");

    // tensor0 is F32 [4] at data offset 0 → the last 16 bytes of the buffer.
    let expected = &bytes[bytes.len() - 16..];
    let data = gguf.tensor_bytes("tensor0").expect("tensor_bytes");
    assert_eq!(
        data, expected,
        "mmap read must be byte-for-byte with the source"
    );
}

/// The mapping starts at file byte 0, which is what lets a mapped view's offset double as a
/// FILE offset ([`TensorBytes::file_range`]). `Mmap::map` maps the whole file, so this holds by
/// construction — but it is the assumption every descriptor the disk tier builds rests on, and
/// a future partial mapping would break it silently, shifting every streamed weight.
#[test]
fn mapping_covers_the_whole_file() {
    let bytes = build_fixture();
    let tmp = write_temp_gguf(&bytes);
    let gguf = Gguf::open(tmp.path()).expect("open fixture");
    let view = gguf.tensor_bytes_arc("tensor0").expect("view");
    let (off, len) = view.file_range().expect("a mapped tensor has a file range");
    assert_eq!(
        (off, len),
        gguf.tensor_file_range("tensor0").expect("range"),
        "a view's file range must agree with the by-name range"
    );
    // And it really is a file offset: the same bytes are there when read through the file.
    assert_eq!(&bytes[off as usize..off as usize + len], &view[..]);
}

/// A released view leaves the resident set and still reads the file's bytes. The platform
/// helper's own tests cover a multi-page range; this one covers the path through a `Gguf`.
#[test]
fn a_released_view_reads_back_the_same() {
    let bytes = build_fixture();
    let tmp = write_temp_gguf(&bytes);
    let gguf = Gguf::open(tmp.path()).expect("open fixture");
    let view = gguf.tensor_bytes_arc("tensor0").expect("view");
    let expected = &bytes[bytes.len() - 16..];
    assert_eq!(&view[..], expected);
    match view.release_resident() {
        Ok(()) => {
            assert_eq!(view.resident_bytes().expect("residency"), 0);
            assert_eq!(
                &view[..],
                expected,
                "a released view must read back the file"
            );
        }
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
            infr_testkit::note_skip(&"mapped-page release is not implemented on this platform");
        }
        Err(e) => panic!("release failed: {e}"),
    }
}

/// The pager's disk tier reads a tensor by `(offset, len)` taken from
/// [`Gguf::tensor_file_range`] through the files [`Gguf::shard_handles`] hands out. Both halves must
/// land on exactly the bytes the MAPPING serves — an off-by-one against `data_region_start`
/// here is weights shifted by a few bytes, which decodes to plausible garbage rather than
/// failing.
#[test]
fn the_file_range_reads_what_the_mapping_reads() {
    use std::io::{Read, Seek};
    let bytes = build_fixture();
    let tmp = write_temp_gguf(&bytes);
    let gguf = Gguf::open(tmp.path()).expect("open fixture");

    // A single-file model is one shard, at base 0, of its own full length.
    assert_eq!(shard_list(&gguf), vec![(tmp.path(), bytes.len() as u64)]);

    let mapped = gguf.tensor_bytes("tensor0").expect("tensor_bytes").to_vec();
    let (off, len) = gguf
        .tensor_file_range("tensor0")
        .expect("tensor_file_range");
    assert_eq!(len, mapped.len());

    let mut f = std::fs::File::open(gguf.shard_handles()[0].path).expect("re-open by path");
    let mut from_file = vec![0u8; len];
    f.seek(std::io::SeekFrom::Start(off)).expect("seek");
    f.read_exact(&mut from_file).expect("read");
    assert_eq!(
        from_file, mapped,
        "a file read at the reported range must match the mapping"
    );

    // A name the file does not carry is an error, not a range into nothing.
    assert!(gguf.tensor_file_range("nope").is_err());
}

// ── malformed / truncated header hardening ────────────────────────────────

/// A bogus near-`usize::MAX` string length prefix must surface as `Error::Malformed`,
/// never overflow `pos + n` (debug panic / release wrap → slice panic).
#[test]
fn oversized_string_length_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 1); // kv_count
    push_u64(&mut b, u64::MAX); // key string length = absurd
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    assert!(
        matches!(err, Err(Error::Malformed { .. })),
        "oversized string length should be Error::Malformed, got {err:?}"
    );
}

/// `general.alignment == 0` must be rejected: there is no multiple of zero to round the data
/// region's start up to.
#[test]
fn zero_alignment_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 1); // kv_count
    push_gguf_str(&mut b, "general.alignment");
    push_u32(&mut b, 4); // GGUF_TYPE_UINT32
    push_u32(&mut b, 0); // alignment = 0
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    assert!(
        matches!(err, Err(Error::Malformed { .. })),
        "zero alignment should be Error::Malformed, got {err:?}"
    );
}

/// A non-power-of-two alignment must be rejected.
#[test]
fn non_pow2_alignment_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0);
    push_u64(&mut b, 1);
    push_gguf_str(&mut b, "general.alignment");
    push_u32(&mut b, 4);
    push_u32(&mut b, 33); // not a power of two
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    assert!(
        matches!(err, Err(Error::Malformed { .. })),
        "non-pow2 alignment should be Error::Malformed, got {err:?}"
    );
}

/// A `UINT32` power-of-two alignment above `MAX_ALIGNMENT` (such as `1 << 31`, 2 GiB) passes
/// the type and lower-bound checks, and must be rejected with an `Error::Malformed` naming the
/// value and the cap.
#[test]
fn oversized_alignment_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0);
    push_u64(&mut b, 1);
    push_gguf_str(&mut b, "general.alignment");
    push_u32(&mut b, 4); // GGUF_TYPE_UINT32
    push_u32(&mut b, 1u32 << 31); // power of two, above MAX_ALIGNMENT
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Malformed { what: msg, .. }) = err else {
        panic!("oversized alignment should be Error::Malformed, got {err:?}");
    };
    assert!(msg.contains(&(1u32 << 31).to_string()), "{msg}");
    assert!(msg.contains(&MAX_ALIGNMENT.to_string()), "{msg}");
}

/// Duplicate metadata keys are malformed input (llama.cpp refuses them); `open` must refuse
/// the repeated key instead of silently letting the last entry win.
#[test]
fn a_duplicate_metadata_key_is_refused() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 2); // kv_count
    push_gguf_str(&mut b, "general.architecture");
    push_u32(&mut b, 8); // STRING
    push_gguf_str(&mut b, "llama");
    push_gguf_str(&mut b, "general.architecture");
    push_u32(&mut b, 8); // STRING
    push_gguf_str(&mut b, "qwen2");
    let msg = open_error(&b);
    assert!(
        msg.contains("duplicate")
            && msg.contains("general.architecture")
            && msg.contains("KV pair 1"),
        "{msg}"
    );
}

/// `general.alignment` must have GGUF type `UINT32`: a float previously fell back silently to
/// `DEFAULT_ALIGNMENT`, and a `UINT64` was accepted after integer-width folding.
#[test]
fn a_non_uint32_alignment_is_refused() {
    // FLOAT32 64.0
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0);
    push_u64(&mut b, 1);
    push_gguf_str(&mut b, "general.alignment");
    push_u32(&mut b, 6); // FLOAT32
    b.extend_from_slice(&64.0f32.to_le_bytes());
    let msg = open_error(&b);
    assert!(
        msg.contains("general.alignment") && msg.contains("UINT32") && msg.contains("FLOAT32"),
        "{msg}"
    );

    // UINT64 32
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0);
    push_u64(&mut b, 1);
    push_gguf_str(&mut b, "general.alignment");
    push_u32(&mut b, 10); // UINT64
    push_u64(&mut b, 32);
    let msg = open_error(&b);
    assert!(
        msg.contains("general.alignment") && msg.contains("UINT32") && msg.contains("UINT64"),
        "{msg}"
    );
}

/// A metadata array declaring more elements than `MAX_META_ARRAY_ELEMENTS` is refused on the
/// element budget at the array header rather than reading until EOF.
#[test]
fn an_array_over_the_element_cap_is_refused() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0);
    push_u64(&mut b, 1);
    push_gguf_str(&mut b, "big");
    push_u32(&mut b, 9); // ARRAY
    push_u32(&mut b, 0); // UINT8
    push_u64(&mut b, MAX_META_ARRAY_ELEMENTS + 1);
    let msg = open_error(&b);
    assert!(
        msg.contains("budget")
            && msg.contains(&MAX_META_ARRAY_ELEMENTS.to_string())
            && !msg.contains("EOF"),
        "{msg}"
    );
}

/// A metadata array whose minimum encoded byte length exceeds the bytes left in the file is
/// refused at the array header before reading any elements.
#[test]
fn an_array_longer_than_the_file_is_refused_before_reading() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0);
    push_u64(&mut b, 1);
    push_gguf_str(&mut b, "short");
    push_u32(&mut b, 9); // ARRAY
    push_u32(&mut b, 4); // UINT32 (4 bytes each)
    push_u64(&mut b, 10); // needs >= 40 bytes
    push_u32(&mut b, 1); // only 12 bytes follow
    push_u32(&mut b, 2);
    push_u32(&mut b, 3);
    let msg = open_error(&b);
    assert!(
        msg.contains("requires at least 40 bytes")
            && msg.contains("12 remaining bytes")
            && !msg.contains("EOF"),
        "{msg}"
    );
}

/// The metadata array element budget is shared across every array in the file so splitting
/// elements across multiple arrays cannot bypass the cap.
#[test]
fn the_array_budget_spans_the_whole_file() {
    let mut b: Vec<u8> = Vec::new();
    for _ in 0..2 {
        push_u32(&mut b, 0); // elem_type = UINT8
        push_u64(&mut b, 3); // count = 3
        b.extend_from_slice(&[1, 2, 3]);
    }
    let mut r = Reader::new(&b);
    r.remaining_array_elements = 5;
    let first = r
        .read_meta_value(9)
        .expect("first 3-element array fits in 5");
    assert!(matches!(first, MetaValue::Arr(v) if v.len() == 3));
    assert_eq!(r.remaining_array_elements, 2);
    let err = r.read_meta_value(9);
    let Err(Error::Malformed { what: msg, .. }) = err else {
        panic!("second 3-element array should exceed remaining budget of 2, got {err:?}");
    };
    assert!(msg.contains("budget of 2") && !msg.contains("EOF"), "{msg}");
}

/// A dimension above `i64::MAX` is negative in ggml's signed `int64_t` shape and must be
/// refused even when paired with a zero dimension that zeroes the element product.
#[test]
fn a_dim_above_i64_max_with_zero_dim_is_refused() {
    let bad_dim = (i64::MAX as u64) + 5;
    let b = build_with_tensors(&[("z", &[0, bad_dim], GGML_F32, 0)], 0);
    let msg = open_error(&b);
    assert!(msg.contains("'z'") && msg.contains("i64::MAX"), "{msg}");
}

/// Every ggml type id round-trips through both directions of the loader's table. The pairs are
/// ggml's numbering (and the Prism ML fork's above 100), written out here so that a wrong entry in
/// the table fails rather than agreeing with itself.
#[test]
fn every_ggml_type_id_round_trips_in_both_directions() {
    use DType::*;
    let ids = [
        (0, F32),
        (1, F16),
        (2, Q4_0),
        (3, Q4_1),
        (6, Q5_0),
        (7, Q5_1),
        (8, Q8_0),
        (10, Q2K),
        (11, Q3K),
        (12, Q4K),
        (13, Q5K),
        (14, Q6K),
        (16, Iq2Xxs),
        (17, Iq2Xs),
        (18, Iq3Xxs),
        (19, Iq1S),
        (20, Iq4Nl),
        (21, Iq3S),
        (22, Iq2S),
        (23, Iq4Xs),
        (26, I32),
        (27, I64),
        (29, Iq1M),
        (30, Bf16),
        (34, Tq1_0),
        (35, Tq2_0),
        (36, I2S),
        (39, Mxfp4),
        (40, Nvfp4),
        (41, Q1_0),
        (42, Q2_0),
        (142, Pq2_0),
        (143, Ptq1_0),
        (144, Pq1_0),
    ];
    assert_eq!(ids.len(), GGML_TYPES.len());
    for (id, dtype) in ids {
        assert_eq!(ggml_type_to_dtype("t", id).unwrap(), dtype, "id {id}");
        assert_eq!(ggml_type_of(dtype), Some(id), "{dtype:?}");
    }
    for &dtype in infr_core::decode_spec::WEIGHT_QUANTS {
        assert!(ggml_type_of(dtype).is_some(), "{dtype:?} has no id");
    }
}

/// An unsupported ggml tensor type error names the tensor carrying it alongside the type id.
#[test]
fn an_unsupported_ggml_type_error_names_the_tensor() {
    let b = build_with_tensors(&[("blk.0.mystery.weight", &[4], 43, 0)], 16);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Unsupported { what: msg, .. }) = err else {
        panic!("unsupported ggml type should be Error::Unsupported, got {err:?}");
    };
    assert!(
        msg.contains("blk.0.mystery.weight") && msg.contains("43"),
        "{msg}"
    );
}

/// `n_dims` is an unbounded `u32` on disk but ggml caps a tensor at `GGML_MAX_DIMS` = 4.
/// Without the check the shape loop just runs until EOF, so the reported error is
/// "unexpected end of file" rather than the actual defect.
#[test]
fn oversized_n_dims_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 1); // tensor_count = 1
    push_u64(&mut b, 0); // kv_count = 0
    push_gguf_str(&mut b, "tensor0");
    push_u32(&mut b, 5); // n_dims = 5 > GGML_MAX_DIMS
    for _ in 0..5 {
        push_u64(&mut b, 2);
    }
    push_u32(&mut b, 0); // F32
    push_u64(&mut b, 0); // offset
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Malformed { what: msg, .. }) = err else {
        panic!("n_dims > 4 should be Error::Malformed, got {err:?}");
    };
    assert!(msg.contains("tensor0") && msg.contains('5'), "{msg}");
}

/// The boundary of the rule above: `GGML_MAX_DIMS` = 4 dimensions is LEGAL and must still
/// load. Pins the cap as `> 4`, not `>= 4`.
#[test]
fn four_dims_is_accepted() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 1); // tensor_count
    push_u64(&mut b, 0); // kv_count
    push_gguf_str(&mut b, "tensor0");
    push_u32(&mut b, 4); // n_dims = GGML_MAX_DIMS
    for d in [4u64, 1, 1, 2] {
        push_u64(&mut b, d);
    }
    push_u32(&mut b, 0); // F32
    push_u64(&mut b, 0); // offset
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.extend_from_slice(&[0u8; 32]);
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("4-dim tensor must load");
    assert_eq!(gguf.tensors()[0].shape, vec![4, 1, 1, 2]);
}

/// The shape each of `shapes` loads as, in a file holding one F32 tensor of each.
fn loaded_shapes(shapes: &[&[u64]]) -> Vec<Vec<usize>> {
    let names: Vec<String> = (0..shapes.len()).map(|i| format!("t{i}")).collect();
    let mut offset = 0;
    let tensors: Vec<(&str, &[u64], u32, u64)> = names
        .iter()
        .zip(shapes)
        .map(|(name, &shape)| {
            let at = offset;
            offset += (shape.iter().product::<u64>() * 4).next_multiple_of(32);
            (name.as_str(), shape, GGML_F32, at)
        })
        .collect();
    let tmp = write_temp_gguf(&build_with_tensors(&tensors, offset as usize));
    let gguf = Gguf::open(tmp.path()).expect("open the fixture");
    gguf.tensors().iter().map(|t| t.shape.clone()).collect()
}

#[test]
fn a_shape_padded_to_four_dimensions_loads_without_the_padding() {
    let got = loaded_shapes(&[
        &[8, 16, 1, 1],
        &[8, 1, 1, 1],
        &[4, 3, 2, 1],
        &[1, 1, 1, 1],
        &[2, 1, 1, 2],
    ]);
    let want: [&[usize]; 5] = [&[8, 16], &[8], &[4, 3, 2], &[1], &[2, 1, 1, 2]];
    assert_eq!(got, want);
}

/// A one-row matrix, a one-expert bank and a one-element tensor keep their written rank.
#[test]
fn a_trailing_one_in_a_shorter_shape_is_kept() {
    let got = loaded_shapes(&[&[8, 1], &[8, 4, 1], &[1], &[1, 1, 1]]);
    let want: [&[usize]; 4] = [&[8, 1], &[8, 4, 1], &[1], &[1, 1, 1]];
    assert_eq!(got, want);
}

/// Two tensors sharing a name make `resolve`'s linear `find` silently serve the first and
/// leave the second unreachable. That is malformed input being accepted, so `open` rejects
/// it and names the duplicate.
#[test]
fn duplicate_tensor_name_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 2); // tensor_count = 2
    push_u64(&mut b, 0); // kv_count = 0
    for offset in [0u64, 32] {
        push_gguf_str(&mut b, "tensor0"); // same name twice
        push_u32(&mut b, 1); // n_dims
        push_u64(&mut b, 4); // dim[0]
        push_u32(&mut b, 0); // F32
        push_u64(&mut b, offset);
    }
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.extend_from_slice(&[0u8; 64]);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Malformed { what: msg, .. }) = err else {
        panic!("duplicate tensor name should be Error::Malformed, got {err:?}");
    };
    assert!(msg.contains("tensor0"), "{msg}");
    assert!(msg.contains("duplicate"), "{msg}");
}

/// GGUF file with no metadata, the given `(name, shape, ggml_type, offset)` tensor index, and a
/// zero-filled data region of `data_len` bytes after the 32-byte-aligned header.
fn build_with_tensors(tensors: &[(&str, &[u64], u32, u64)], data_len: usize) -> Vec<u8> {
    build_with_alignment(None, tensors, data_len)
}

/// [`build_with_tensors`], with `general.alignment` set to `alignment` when it is `Some`.
fn build_with_alignment(
    alignment: Option<u32>,
    tensors: &[(&str, &[u64], u32, u64)],
    data_len: usize,
) -> Vec<u8> {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, tensors.len() as u64);
    push_u64(&mut b, u64::from(alignment.is_some())); // kv_count
    if let Some(a) = alignment {
        push_gguf_str(&mut b, "general.alignment");
        push_u32(&mut b, 4); // GGUF_TYPE_UINT32
        push_u32(&mut b, a);
    }
    for &(name, shape, ggml_type, offset) in tensors {
        push_gguf_str(&mut b, name);
        push_u32(&mut b, shape.len() as u32);
        for &d in shape {
            push_u64(&mut b, d);
        }
        push_u32(&mut b, ggml_type);
        push_u64(&mut b, offset);
    }
    let align = alignment.map_or(DEFAULT_ALIGNMENT, |a| a as usize);
    while !b.len().is_multiple_of(align) {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0);
    b
}

/// Open `bytes` as a GGUF and return the `Error::Malformed` message it must fail with.
fn open_error(bytes: &[u8]) -> String {
    let tmp = write_temp_gguf(bytes);
    match Gguf::open(tmp.path()).map(|_| ()) {
        Err(Error::Malformed { what: msg, .. }) => msg,
        other => panic!("expected Error::Malformed, got {other:?}"),
    }
}

const GGML_F32: u32 = 0;
const GGML_I2_S: u32 = 36;
const GGML_Q4_K: u32 = 12;
const GGML_Q2_0: u32 = 42;
const GGML_PQ2_0: u32 = 142;
/// Q2_0 row width used below: 2048 elements is 576 bytes as group-64 Q2_0 but 544 bytes in
/// the legacy group-128 layout, and both are already multiples of the 32-byte alignment, so
/// the two layouts put the next tensor at different offsets.
const Q2_0_ROW: u64 = 2048;

/// A well-formed group-64 Q2_0 file — each tensor at the padded end of the one before — opens.
#[test]
fn a_contiguous_q2_0_file_opens() {
    let b = build_with_tensors(
        &[
            ("w", &[Q2_0_ROW], GGML_Q2_0, 0),
            ("n", &[4], GGML_F32, 576),
            ("m", &[4], GGML_F32, 608),
        ],
        608 + 16,
    );
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("contiguous file opens");
    assert_eq!(gguf.tensor_bytes("w").unwrap().len(), 576);
    assert_eq!(gguf.tensor_bytes("m").unwrap().len(), 16);
}

/// The same 2048-wide row as Prism ML's PQ2_0 (type id 142) is 544 bytes of group-128 blocks,
/// so the next tensor sits there and the file opens as [`DType::Pq2_0`].
#[test]
fn a_pq2_0_file_opens_with_group_128_blocks() {
    let b = build_with_tensors(
        &[
            ("w", &[Q2_0_ROW], GGML_PQ2_0, 0),
            ("n", &[4], GGML_F32, 544),
        ],
        544 + 16,
    );
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("a PQ2_0 file opens");
    assert_eq!(gguf.tensor_bytes("w").unwrap().len(), 544);
    let w = gguf.tensors().iter().find(|t| t.name == "w").unwrap();
    assert_eq!(w.dtype, DType::Pq2_0, "ggml type 142 is Prism ML PQ2_0");
}

/// Prism ML's older `*-Q2_0.gguf` files store group-128 blocks (the PQ2_0 layout) under type
/// id 42, which is group-64 Q2_0. The tensor after the first Q2_0 one sits where the legacy
/// layout ends, so the file is refused with a hint naming the files to use instead.
#[test]
fn a_legacy_group_128_q2_0_file_is_refused_with_a_hint() {
    let b = build_with_tensors(
        &[("w", &[Q2_0_ROW], GGML_Q2_0, 0), ("n", &[4], GGML_F32, 544)],
        544 + 32,
    );
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Unsupported { what: msg, .. }) = err else {
        panic!("legacy group-128 Q2_0 file should be Error::Unsupported, got {err:?}");
    };
    assert!(msg.contains("'n'"), "{msg}");
    assert!(msg.contains("offset 544, expected 576"), "{msg}");
    assert!(msg.contains("group-128"), "{msg}");
    assert!(msg.contains("PQ2_0"), "{msg}");
    assert!(msg.contains("Q2_0_g64"), "{msg}");
    assert!(!msg.contains("not readable"), "{msg}");
}

/// A tensor offset that matches neither layout is refused, without the legacy Q2_0 hint.
#[test]
fn a_tensor_at_the_wrong_offset_is_refused() {
    for (first, first_shape, first_len) in [
        (GGML_F32, &[4u64][..], 32u64),
        (GGML_Q2_0, &[Q2_0_ROW][..], 576),
    ] {
        let b = build_with_tensors(
            &[
                ("a", first_shape, first, 0),
                ("b", &[4], GGML_F32, first_len + 32),
            ],
            first_len as usize + 64,
        );
        let tmp = write_temp_gguf(&b);
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Malformed { what: msg, .. }) = err else {
            panic!("misplaced tensor should be Error::Malformed, got {err:?}");
        };
        let want = format!("offset {}, expected {first_len}", first_len + 32);
        assert!(msg.contains("'b'") && msg.contains(&want), "{msg}");
        assert!(!msg.contains("PQ2_0"), "{msg}");
    }
}

/// Tensors stored out of header order are refused, as gguf.cpp refuses them: each offset must
/// be the padded end of the tensor listed before it.
#[test]
fn tensors_out_of_header_order_are_refused() {
    let b = build_with_tensors(&[("a", &[4], GGML_F32, 32), ("b", &[4], GGML_F32, 0)], 64);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Malformed { what: msg, .. }) = err else {
        panic!("out-of-order tensors should be Error::Malformed, got {err:?}");
    };
    assert!(
        msg.contains("'a'") && msg.contains("offset 32, expected 0"),
        "{msg}"
    );
}

/// Offsets are padded to the file's own `general.alignment`, not the GGUF default.
#[test]
fn tensors_are_padded_to_the_file_s_alignment() {
    let b = build_with_alignment(
        Some(64),
        &[("a", &[4], GGML_F32, 0), ("b", &[4], GGML_F32, 64)],
        64 + 16,
    );
    let tmp = write_temp_gguf(&b);
    Gguf::open(tmp.path()).expect("tensors 64 bytes apart open at 64-byte alignment");

    // 80 bytes pad to 128 at this alignment: 64 is aligned, but inside the padding.
    let b = build_with_alignment(
        Some(64),
        &[("a", &[20], GGML_F32, 0), ("b", &[4], GGML_F32, 64)],
        128 + 16,
    );
    let msg = open_error(&b);
    assert!(
        msg.contains("'b'") && msg.contains("offset 64, expected 128"),
        "{msg}"
    );
}

/// An i2_s tensor occupies `numel/4 + 32` bytes in the file, as BitNet's ggml sizes it, even
/// though its readable bytes end after the 4-byte scale. At an alignment below 32 that is what
/// places the next tensor.
#[test]
fn an_i2_s_tensor_occupies_its_ggml_size() {
    let numel = dequant::I2S_GROUP_ELEMS as u64;
    let stored = numel / 4 + 32;
    let b = build_with_alignment(
        Some(4),
        &[("q", &[numel], GGML_I2_S, 0), ("n", &[4], GGML_F32, stored)],
        stored as usize + 16,
    );
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("i2_s at its ggml size opens");
    assert_eq!(
        gguf.tensor_bytes("q").unwrap().len(),
        numel as usize / 4 + 4
    );
}

/// An empty i2_s tensor occupies no bytes, as in BitNet's ggml, so the next one starts at its
/// offset.
#[test]
fn an_empty_i2_s_tensor_occupies_nothing() {
    let b = build_with_tensors(&[("q", &[0], GGML_I2_S, 0), ("n", &[4], GGML_F32, 0)], 16);
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("an empty i2_s tensor takes no space");
    // Nothing to read either: no codes and no scale, so the next tensor's bytes are not its.
    let bytes = gguf.tensor_bytes("q").unwrap();
    assert_eq!(bytes.len(), 0);
    assert!(
        dequant::dequant_block(DType::I2S, bytes)
            .unwrap()
            .is_empty()
    );
}

/// A Q2_0 row that is not whole group-128 blocks has no legacy size, so a mismatch after it
/// never gets the legacy hint, even at the offset a group-128 sizing of its elements would
/// give.
#[test]
fn a_q2_0_row_off_the_legacy_block_gets_no_hint() {
    // 192 elements a row: 3 group-64 blocks, 1.5 group-128 ones. 32 rows are 1728 bytes as
    // group-64 Q2_0, 1632 as group-128 blocks of the whole tensor.
    let b = build_with_tensors(
        &[("w", &[192, 32], GGML_Q2_0, 0), ("n", &[4], GGML_F32, 1728)],
        1728 + 16,
    );
    let tmp = write_temp_gguf(&b);
    Gguf::open(tmp.path()).expect("a group-64 Q2_0 file with 192-wide rows opens");

    let b = build_with_tensors(
        &[("w", &[192, 32], GGML_Q2_0, 0), ("n", &[4], GGML_F32, 1632)],
        1728 + 16,
    );
    let msg = open_error(&b);
    assert!(msg.contains("offset 1632, expected 1728"), "{msg}");
    assert!(!msg.contains("legacy"), "{msg}");
}

/// A legacy file whose Q2_0 tensors come last has no offset to give it away: its last tensor
/// runs past the end of the file instead, which ends exactly where the legacy layout ends.
#[test]
fn a_legacy_q2_0_file_ending_in_q2_0_gets_the_hint() {
    let b = build_with_tensors(
        &[("n", &[4], GGML_F32, 0), ("w", &[Q2_0_ROW], GGML_Q2_0, 32)],
        32 + 544,
    );
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Unsupported { what: msg, .. }) = err else {
        panic!("legacy group-128 Q2_0 file should be Error::Unsupported, got {err:?}");
    };
    assert!(
        msg.contains("'w'") && msg.contains("end of the file"),
        "{msg}"
    );
    assert!(
        msg.contains("group-128") && msg.contains("Q2_0_g64"),
        "{msg}"
    );

    // Truncated by a different amount: not explained by the legacy layout, so no hint.
    let b = build_with_tensors(
        &[("n", &[4], GGML_F32, 0), ("w", &[Q2_0_ROW], GGML_Q2_0, 32)],
        32 + 512,
    );
    let msg = open_error(&b);
    assert!(
        msg.contains("end of the file") && !msg.contains("legacy"),
        "{msg}"
    );
}

/// A tensor whose bytes run past the end of the file is refused at open, not on first read.
#[test]
fn a_tensor_past_the_end_of_the_file_is_refused() {
    let b = build_with_tensors(&[("a", &[4], GGML_F32, 0), ("b", &[8], GGML_F32, 32)], 48);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Malformed { what: msg, .. }) = err else {
        panic!("truncated file should be Error::Malformed, got {err:?}");
    };
    assert!(
        msg.contains("'b'") && msg.contains("end of the file"),
        "{msg}"
    );
}

/// A huge `tensor_count` on a tiny file must error gracefully — refused up front by the
/// `i64::MAX` signed-count check with no multi-GB `with_capacity` reservation or abort.
#[test]
fn huge_tensor_count_errors_gracefully() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, u64::MAX); // tensor_count = absurd
    push_u64(&mut b, 0); // kv_count
    let msg = open_error(&b);
    assert!(
        msg.contains("tensor_count") && msg.contains("i64::MAX"),
        "huge tensor_count should fail on i64::MAX guard, got: {msg}"
    );
}

/// A huge `kv_count` on a tiny file must error gracefully — refused up front by the
/// `i64::MAX` signed-count check.
#[test]
fn huge_kv_count_errors_gracefully() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, u64::MAX); // kv_count = absurd
    let msg = open_error(&b);
    assert!(
        msg.contains("kv_count") && msg.contains("i64::MAX"),
        "huge kv_count should fail on i64::MAX guard, got: {msg}"
    );
}

/// A metadata ARRAY whose element type is itself ARRAY recurses `read_meta_value`. Each
/// level costs the file only 12 bytes (u32 elem_type + u64 count), so a small crafted
/// file nests tens of thousands deep and overflows the stack — a SIGSEGV/abort the
/// caller cannot catch, and reachable from "open this downloaded model". The depth
/// ceiling must turn that into a plain `Error::Malformed`.
#[test]
fn deeply_nested_metadata_array_errors() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 1); // kv_count
    push_gguf_str(&mut b, "bomb");
    push_u32(&mut b, 9); // value type = ARRAY
    // Each pair opens one more ARRAY level holding exactly one element, which is itself
    // an ARRAY: 8192 levels in ~96 KB of file.
    for _ in 0..8192 {
        push_u32(&mut b, 9); // elem_type = ARRAY
        push_u64(&mut b, 1); // count = 1
    }
    // Innermost terminator (never reached — the guard fires long before).
    push_u32(&mut b, 0); // elem_type = UINT8
    push_u64(&mut b, 0); // count = 0

    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    match err {
        Err(Error::Malformed { what: msg, .. }) => assert!(
            msg.contains("nesting"),
            "should fail on the depth guard, not incidentally on EOF: {msg}"
        ),
        other => panic!("deeply nested array should be Error::Malformed, got {other:?}"),
    }
}

/// The depth guard must not change well-formed files: real GGUF metadata nests arrays
/// (e.g. an array of arrays of ints), so a 2-level value still parses to the same
/// `MetaValue::Arr` tree it did before the ceiling existed.
#[test]
fn shallow_nested_metadata_array_still_parses() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 1); // kv_count
    push_gguf_str(&mut b, "nested");
    push_u32(&mut b, 9); // value type = ARRAY
    push_u32(&mut b, 9); // elem_type = ARRAY
    push_u64(&mut b, 2); // 2 inner arrays
    for _ in 0..2 {
        push_u32(&mut b, 4); // elem_type = UINT32
        push_u64(&mut b, 1); // 1 element
        push_u32(&mut b, 7);
    }
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("2-level nesting must still parse");
    let Some(MetaValue::Arr(outer)) = gguf.metadata().kv.get("nested") else {
        panic!("expected an array value");
    };
    assert_eq!(outer.len(), 2, "outer array should hold 2 inner arrays");
    assert!(
        matches!(&outer[0], MetaValue::Arr(inner) if inner.len() == 1),
        "inner element should be a 1-element array"
    );
}

/// A big-endian GGUF writes its version (2 or 3) in the high bytes (`0x0200_0000` /
/// `0x0300_0000`): `read_header` must name the endianness mismatch rather than reporting an
/// opaque huge version number, while genuine unsupported versions (`0`, `99`) still report the
/// unsupported version.
#[test]
fn big_endian_gguf_header_names_endianness_mismatch() {
    let header = |version: u32| {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, version);
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 0); // kv_count
        b
    };

    for version in [0x0200_0000u32, 0x0300_0000u32] {
        let tmp = write_temp_gguf(&header(version));
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Unsupported { what, .. }) = err else {
            panic!("big-endian version 0x{version:08X} should be Error::Unsupported, got {err:?}");
        };
        assert!(
            what.contains("big-endian"),
            "big-endian version 0x{version:08X} should name endianness mismatch, got: {what}"
        );
    }

    for version in [0u32, 99u32] {
        let tmp = write_temp_gguf(&header(version));
        let err = Gguf::open(tmp.path()).map(|_| ());
        let Err(Error::Unsupported { what, .. }) = err else {
            panic!("unsupported version {version} should be Error::Unsupported, got {err:?}");
        };
        assert!(
            what.contains(&format!("GGUF version {version}")),
            "version {version} should report unsupported version, got: {what}"
        );
        assert!(
            !what.contains("big-endian"),
            "version {version} should not be flagged as big-endian, got: {what}"
        );
    }
}

// ── block-alignment hardening ─────────────────────────────────────────────

#[test]
fn tensor_byte_count_overflow_errors() {
    // 2^(usize::BITS - 2) fits `usize` (and `i64::MAX`) as an element count on both 32- and
    // 64-bit targets, so `dim[0]` and `checked_numel` pass and `checked_tensor_nbytes` (× 4 for
    // F32) is the check that overflows.
    let dim0 = 1u64 << (usize::BITS - 2);
    let b = build_typed_fixture(0, dim0, 0);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    let Err(Error::Malformed { what, .. }) = err else {
        panic!("overflowing F32 byte count should be Error::Malformed, got {err:?}");
    };
    assert!(
        what.contains("byte size overflows usize"),
        "overflowing F32 byte count should fail in checked_tensor_nbytes, got: {what}"
    );
}

/// A GGUF holding exactly one tensor of `ggml_type` with the given 1-D length, and `data_len`
/// bytes of zeros in the data region. The round-trip fixture uses F32 (`block_elems == 1`), so
/// it structurally cannot express a misaligned element count — this builder takes the ggml type
/// so a quantised one can.
fn build_typed_fixture(ggml_type: u32, dim0: u64, data_len: usize) -> Vec<u8> {
    build_typed_fixture_at(ggml_type, dim0, 0, data_len)
}

/// [`build_typed_fixture`] with the tensor at data offset `offset`.
fn build_typed_fixture_at(ggml_type: u32, dim0: u64, offset: u64, data_len: usize) -> Vec<u8> {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 1); // tensor_count
    push_u64(&mut b, 0); // kv_count
    push_gguf_str(&mut b, "tensor0");
    push_u32(&mut b, 1); // n_dims
    push_u64(&mut b, dim0);
    push_u32(&mut b, ggml_type);
    push_u64(&mut b, offset);
    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0);
    b
}

/// A quantised tensor whose element count is not a whole number of blocks must be rejected at
/// LOAD. `(numel / block_elems) * block_bytes` truncates, so Q4_K with numel = 100 sizes to
/// ZERO bytes; `resolve`'s file-size bounds check then passes vacuously and the backend
/// dequants from an empty slice. llama.cpp validates `ne[0] % blck_size == 0` at load for
/// exactly this reason.
#[test]
fn misaligned_quant_numel_errors() {
    // ggml type 12 = Q4_K: 256 elements per 144-byte block. 100 is not a whole block.
    let b = build_typed_fixture(12, 100, 144);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    match err {
        Err(Error::Malformed { what: msg, .. }) => {
            assert!(
                msg.contains("tensor0") && msg.contains("256"),
                "error should name the tensor and its block size: {msg}"
            );
        }
        other => panic!("misaligned quant numel should be Error::Malformed, got {other:?}"),
    }
}

/// llama.cpp checks the ROW width (`ne[0]`), not the element count: 2 rows of 192 PQ2_0
/// elements total 384, three whole 128-element blocks, but each row ends mid-block, so the
/// second row starts inside one and would decode wrong. Whole-block rows still open.
#[test]
fn a_quant_tensor_with_ragged_rows_is_refused() {
    // 384 elements: 3 blocks of 34 bytes.
    let b = build_with_tensors(&[("w", &[192, 2], GGML_PQ2_0, 0)], 102);
    let msg = open_error(&b);
    assert!(
        msg.contains("'w'") && msg.contains("Pq2_0") && msg.contains("[192, 2]"),
        "error should name the tensor, dtype and shape: {msg}"
    );

    let b = build_with_tensors(&[("w", &[256, 2], GGML_PQ2_0, 0)], 136);
    let tmp = write_temp_gguf(&b);
    Gguf::open(tmp.path()).expect("2 rows of whole PQ2_0 blocks open");

    // Q4_K: 2 rows of 128 total one 256-element block, but each row is half one.
    let b = build_with_tensors(&[("q", &[128, 2], GGML_Q4_K, 0)], 144);
    let msg = open_error(&b);
    assert!(
        msg.contains("'q'") && msg.contains("Q4K") && msg.contains("[128, 2]"),
        "error should name the tensor, dtype and shape: {msg}"
    );

    let b = build_with_tensors(&[("q", &[256, 2], GGML_Q4_K, 0)], 288);
    let tmp = write_temp_gguf(&b);
    Gguf::open(tmp.path()).expect("2 rows of whole Q4_K blocks open");
}

/// The alignment guard must not reject legitimate quantised tensors: one whole Q4_K block
/// (256 elements → 144 bytes) still opens and sizes exactly.
#[test]
fn block_aligned_quant_numel_still_opens() {
    let b = build_typed_fixture(12, 256, 144);
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("one whole Q4_K block must open");
    let t = &gguf.tensors()[0];
    assert_eq!(t.dtype, DType::Q4K);
    assert_eq!(t.nbytes, 144, "one Q4_K block is 144 bytes");
    assert_eq!(gguf.tensor_bytes("tensor0").expect("bytes").len(), 144);
}

/// i2_s has no `block_layout` block to divide by — it packs 4 2-bit codes per byte plus ONE
/// trailing per-tensor f32 scale. `numel = 3` would size to 4 bytes: all scale, no codes.
#[test]
fn misaligned_i2s_numel_errors() {
    // ggml type 36 = GGML_TYPE_I2_S.
    let b = build_typed_fixture(36, 3, 64);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    match err {
        Err(Error::Malformed { what: msg, .. }) => assert!(
            msg.contains("tensor0") && msg.contains("i2_s"),
            "error should name the tensor and the i2_s packing: {msg}"
        ),
        other => panic!("misaligned i2_s numel should be Error::Malformed, got {other:?}"),
    }
}

/// The I2S dequant addresses whole interleaved code groups, so `Gguf::open` rejects a numel that
/// packs into whole bytes but leaves a partial group — the decoder would index past the packed
/// codes and panic.
#[test]
fn partial_group_i2s_numel_errors() {
    let numel = dequant::I2S_GROUP_ELEMS / 2;
    let b = build_typed_fixture(36, numel as u64, 64);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    match err {
        Err(Error::Malformed { what: msg, .. }) => assert!(
            msg.contains("tensor0") && msg.contains("i2_s"),
            "error should name the tensor and the i2_s packing: {msg}"
        ),
        other => panic!("partial-group i2_s numel should be Error::Malformed, got {other:?}"),
    }

    // One whole group still opens and dequantises to its full length.
    let numel = dequant::I2S_GROUP_ELEMS;
    let b = build_typed_fixture(36, numel as u64, 64);
    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("one whole i2_s group must open");
    let bytes = gguf.tensor_bytes("tensor0").expect("bytes");
    assert_eq!(
        dequant::dequant_block(DType::I2S, bytes).unwrap().len(),
        numel
    );
}

/// A tensor offset off the file's alignment would hand readers a misaligned slice, and a typed
/// cast of one panics.
#[test]
fn misaligned_tensor_offset_errors() {
    // ggml type 0 = F32; offset 2 is not 4-aligned, let alone 32-aligned.
    let b = build_typed_fixture_at(0, 4, 2, 64);
    let tmp = write_temp_gguf(&b);
    let err = Gguf::open(tmp.path()).map(|_| ());
    match err {
        Err(Error::Malformed { what: msg, .. }) => assert!(
            msg.contains("tensor0") && msg.contains("offset 2"),
            "error should name the tensor and its offset: {msg}"
        ),
        other => panic!("misaligned tensor offset should be Error::Malformed, got {other:?}"),
    }
}

/// `GGML_TYPE_I32` is a real on-disk tensor type, not a weight format: shipped models use it
/// for integer LOOKUP TABLES a kernel indexes with. DeepSeek V4's `blk.N.ffn_gate_tid2eid`
/// hash-routing table is one, so a file carrying it must open and hand its values back as
/// 4-byte little-endian integers rather than being refused as an unsupported ggml type.
#[test]
fn i32_tensor_opens_and_reads_back() {
    // 6 i32s — the real table's row width (`expert_used_count` expert ids per token).
    const IDS: [i32; 6] = [0, 1, -1, 255, i32::MIN, i32::MAX];
    let mut b = build_typed_fixture(26, IDS.len() as u64, size_of_val(&IDS));
    let data = b.len() - size_of_val(&IDS);
    for (i, id) in IDS.iter().enumerate() {
        b[data + i * 4..data + i * 4 + 4].copy_from_slice(&id.to_le_bytes());
    }

    let tmp = write_temp_gguf(&b);
    let gguf = Gguf::open(tmp.path()).expect("an I32 tensor must open");
    let t = &gguf.tensors()[0];
    assert_eq!(t.dtype, DType::I32, "ggml type 26 is GGML_TYPE_I32");
    assert_eq!(t.shape, vec![IDS.len()]);
    assert_eq!(t.nbytes, size_of_val(&IDS), "I32 is 4 bytes per element");

    let bytes = gguf.tensor_bytes("tensor0").expect("bytes");
    let got: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got, IDS, "the sized range must cover the table's own bytes");
}

/// The F32 round-trip fixture (`block_elems == 1`) must be unaffected — every element count is
/// trivially a whole number of blocks for an unquantised dtype.
#[test]
fn unquantised_numel_is_never_rejected() {
    let tmp = write_temp_gguf(&build_fixture());
    Gguf::open(tmp.path()).expect("F32 tensors have no block-alignment constraint");
}

// ── multi-shard (`gguf-split`) fixtures ───────────────────────────────────

/// Build ONE shard of a synthetic `gguf-split` set.
///
/// Mirrors what llama.cpp's `gguf-split` writes: the three `split.*` keys on every shard (with
/// `split.no`/`split.count` as UINT16 and `split.tensors.count` as INT32, the types it uses),
/// the model's own metadata on the first shard only, and a tensor directory whose offsets are
/// relative to THIS shard's data region. Every tensor is 1-D F32 so the fixture can carry
/// distinguishable values; each is padded to the 32-byte alignment the next offset assumes.
///
/// `split_no` and `split_count` are written verbatim rather than derived, because the
/// validation tests exist to make a shard LIE about its own position.
fn build_split_shard(
    split_no: u64,
    split_count: u64,
    tensors_total: u64,
    tensors: &[(&str, &[f32])],
) -> Vec<u8> {
    let first = split_no == 0;
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, tensors.len() as u64);
    push_u64(&mut b, if first { 4 } else { 3 }); // kv_count

    if first {
        // Only shard 1 carries the model's own metadata — the rest hold `split.*` and nothing
        // else, which is why a later shard can never be loaded on its own.
        push_gguf_str(&mut b, "general.architecture");
        push_u32(&mut b, 8); // STRING
        push_gguf_str(&mut b, "shardtest");
    }
    push_gguf_str(&mut b, KEY_SPLIT_NO);
    push_u32(&mut b, 2); // UINT16
    b.extend_from_slice(&(split_no as u16).to_le_bytes());
    push_gguf_str(&mut b, KEY_SPLIT_COUNT);
    push_u32(&mut b, 2); // UINT16
    b.extend_from_slice(&(split_count as u16).to_le_bytes());
    push_gguf_str(&mut b, KEY_SPLIT_TENSORS_COUNT);
    push_u32(&mut b, 5); // INT32
    push_u32(&mut b, tensors_total as u32);

    let mut off = 0u64;
    for (name, vals) in tensors {
        push_gguf_str(&mut b, name);
        push_u32(&mut b, 1); // n_dims
        push_u64(&mut b, vals.len() as u64);
        push_u32(&mut b, 0); // F32
        push_u64(&mut b, off);
        off += (vals.len() * 4).next_multiple_of(32) as u64;
    }

    while !b.len().is_multiple_of(32) {
        b.push(0);
    }
    for (_, vals) in tensors {
        let start = b.len();
        for v in *vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        while !(b.len() - start).is_multiple_of(32) {
            b.push(0);
        }
    }
    b
}

/// Write `shards` into a fresh temp dir under `gguf-split`'s `-NNNNN-of-MMMMM.gguf` naming.
/// Returns the dir (which must outlive the paths) and the shard paths in order.
pub fn write_shard_set(shards: &[Vec<u8>]) -> (tempfile::TempDir, Vec<std::path::PathBuf>) {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let total = shards.len();
    let paths = shards
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let p = dir
                .path()
                .join(format!("m-Q4_K_M-{:05}-of-{total:05}.gguf", i + 1));
            std::fs::write(&p, bytes).expect("write shard");
            p
        })
        .collect();
    (dir, paths)
}

/// The ordinary two-shard set: `a`/`b` in shard 1, `c` in shard 2, all with distinct values.
pub fn two_shard_fixture() -> (tempfile::TempDir, Vec<std::path::PathBuf>) {
    write_shard_set(&[
        build_split_shard(0, 2, 3, &[("a", &[1.0, 2.0, 3.0, 4.0]), ("b", &[5.0, 6.0])]),
        build_split_shard(1, 2, 3, &[("c", &[7.0, 8.0, 9.0])]),
    ])
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Each shard's path and the length its offsets were computed against, in shard order.
fn shard_list(g: &Gguf) -> Vec<(&Path, u64)> {
    g.shard_handles()
        .into_iter()
        .map(|h| (h.path, h.stamp.len))
        .collect()
}

/// Open `path` and return the whole message of the `Error::Malformed` it must fail with.
fn open_err(path: &Path) -> String {
    match Gguf::open(path).map(|_| ()) {
        Err(e @ Error::Malformed { .. }) => e.to_string(),
        other => panic!("expected an Error::Malformed, got {other:?}"),
    }
}

/// Opening shard 1 of a split model yields the WHOLE model: shard 1's metadata, every shard's
/// tensors, and — the part a presence-only check would miss — a shard-2 tensor reading back its
/// OWN bytes rather than whatever sits at that offset in shard 1.
#[test]
fn a_shard_set_reads_each_tensor_from_its_own_file() {
    let (_dir, paths) = two_shard_fixture();
    let gguf = Gguf::open(&paths[0]).expect("open shard 1");

    assert_eq!(
        gguf.metadata().str("general.architecture"),
        Some("shardtest")
    );
    let names: Vec<&str> = gguf.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, vec!["a", "b", "c"]);

    assert_eq!(
        f32s(gguf.tensor_bytes("a").expect("a")),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(f32s(gguf.tensor_bytes("b").expect("b")), vec![5.0, 6.0]);
    // `c` lives in shard 2, and shard 1 is long enough that `c`'s offset is inside it too — so
    // a `c` resolved against the wrong mapping comes back readable and the length check passes.
    // Asserting the VALUES is what tells the two files apart.
    assert_eq!(
        f32s(gguf.tensor_bytes("c").expect("c")),
        vec![7.0, 8.0, 9.0]
    );

    // Both shards are mapped, laid end to end at their own file lengths.
    let shard1_len = std::fs::metadata(&paths[0]).unwrap().len();
    assert_eq!(
        shard_list(&gguf),
        vec![
            (paths[0].as_path(), shard1_len),
            (
                paths[1].as_path(),
                std::fs::metadata(&paths[1]).unwrap().len()
            ),
        ]
    );
    // `c`'s reported file range is in the CONCATENATED space, i.e. past all of shard 1.
    let (off, len) = gguf.tensor_file_range("c").expect("range");
    assert_eq!(len, 12);
    assert!(
        off >= shard1_len,
        "a shard-2 tensor must be addressed past shard 1 ({off} < {shard1_len})"
    );
}

/// The pager's disk tier reads those same concatenated offsets through
/// `FileBlockIo::from_handles`. This is the seam where a disagreement about the address space
/// would surface as silently wrong weights, so it is checked end to end: the bytes the block
/// reader returns for a shard-2 tensor must be the bytes the mapping serves.
#[test]
fn the_block_reader_and_the_mapping_agree_across_shards() {
    use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo, FileBlockIo};
    let (_dir, paths) = two_shard_fixture();
    let gguf = Gguf::open(&paths[0]).expect("open shard 1");
    let io = FileBlockIo::from_handles(&gguf.shard_handles()).expect("open shard set");

    for name in ["a", "b", "c"] {
        let mapped = gguf.tensor_bytes(name).expect("mapped").to_vec();
        let (offset, len) = gguf.tensor_file_range(name).expect("range");
        let mut got = vec![0u8; len];
        io.read_block(
            &BlockDesc {
                id: 0,
                extents: vec![BlockExtent { offset, len }],
            },
            &mut got,
        )
        .expect("read block");
        assert_eq!(
            got, mapped,
            "block read for '{name}' must match the mapping"
        );
    }
}

/// The block reader and the watch are built from the descriptors the model was MAPPED from,
/// not from its paths. A same-size shard renamed into place after the load leaves the path
/// naming other bytes — at the offsets the model was loaded against — so a reader that
/// re-opened it would serve them as weights, and a watch that re-opened it would vouch for
/// them. Both must keep to the mapped file, which still holds exactly what the mapping serves.
#[test]
fn the_reader_and_the_watch_follow_the_mapping_through_a_rename() {
    use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo, FileBlockIo, HANDLES_PER_FILE};
    let (dir, paths) = two_shard_fixture();
    let gguf = Gguf::open(&paths[0]).expect("open shard 1");
    let original = std::fs::read(&paths[1]).expect("read shard 2");

    // Same tensor name, shape and dtype, so the replacement is the same length; other values.
    let other = build_split_shard(1, 2, 3, &[("c", &[70.0, 80.0, 90.0])]);
    assert_eq!(other.len() as u64, shard_list(&gguf)[1].1);
    let next = dir.path().join("next.gguf");
    std::fs::write(&next, &other).expect("write");
    // Windows may refuse to replace a mapped file. That refusal is the property in its own
    // right (the OS protecting what the model reads), so it is asserted rather than failed on,
    // and the reads below must return the loaded bytes either way.
    match std::fs::rename(&next, &paths[1]) {
        Ok(()) => assert_eq!(
            std::fs::read(&paths[1]).expect("read the path"),
            other,
            "the path must name the replacement, or this test proves nothing"
        ),
        Err(e) if cfg!(windows) && is_windows_refusal(&e) => assert_eq!(
            std::fs::read(&paths[1]).expect("read the path"),
            original,
            "a refused rename must leave the original in place"
        ),
        Err(e) => panic!("rename into place: {e}"),
    }

    let io = FileBlockIo::from_handles(&gguf.shard_handles()).expect("the mapped set is intact");
    let watch = crate::watch::WeightWatch::for_model(&gguf).expect("watch the mapped set");
    let (offset, len) = gguf.tensor_file_range("c").expect("range");
    let desc = BlockDesc {
        id: 0,
        extents: vec![BlockExtent { offset, len }],
    };
    // Once per handle: the reader hands its handles out in turn, so a wrong one past the
    // first would otherwise never be read.
    for i in 0..HANDLES_PER_FILE {
        let mut got = vec![0u8; len];
        io.read_block(&desc, &mut got)
            .unwrap_or_else(|e| panic!("read {i}: {e}"));
        assert_eq!(
            f32s(&got),
            vec![7.0, 8.0, 9.0],
            "read {i} came from the path, not the mapping"
        );
    }
    watch
        .check()
        .expect("the mapped file is untouched, so the watch must stay clean");
}

/// The errors Windows answers a rename over an open or mapped file with: access denied (which
/// std reports as `PermissionDenied`), a sharing violation, or a user-mapped section.
fn is_windows_refusal(e: &std::io::Error) -> bool {
    use crate::mapping::ERROR_SHARING_VIOLATION;
    const ERROR_USER_MAPPED_FILE: i32 = 1224;
    e.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(
            e.raw_os_error(),
            Some(ERROR_SHARING_VIOLATION | ERROR_USER_MAPPED_FILE)
        )
}

/// A later shard carries no model metadata at all, so opening one alone could only ever fail.
/// Its filename names the whole set, so the loader re-roots at shard 1 and yields the same
/// model — `infr run <any shard>` works.
#[test]
fn opening_a_later_shard_loads_the_whole_model() {
    let (_dir, paths) = two_shard_fixture();
    let from_first = Gguf::open(&paths[0]).expect("open shard 1");
    let from_second = Gguf::open(&paths[1]).expect("open shard 2");

    assert_eq!(
        from_second.metadata().str("general.architecture"),
        Some("shardtest"),
        "the metadata must come from shard 1 even when shard 2 was named"
    );
    assert_eq!(from_second.tensors().len(), 3);
    for name in ["a", "b", "c"] {
        assert_eq!(
            from_second.tensor_bytes(name).expect("bytes"),
            from_first.tensor_bytes(name).expect("bytes"),
            "'{name}' must read identically whichever shard was opened"
        );
    }
    assert_eq!(shard_list(&from_second), shard_list(&from_first));
}

/// A watch built from the model compares against the stamp the MAPPING took, so a shard
/// changed between the load and the watch is reported on the first check. A watch that stamped
/// the file afresh would record the changed file as the baseline and vouch for a mapping that
/// may already be serving other bytes. Windows refuses to rewrite an open model, so there the
/// change is the modification time alone.
#[test]
fn the_watch_compares_against_the_mapping_s_stamp() {
    let (_dir, paths) = two_shard_fixture();
    let gguf = Gguf::open(&paths[0]).expect("open shard 1");

    #[cfg(windows)]
    assert_writer_refused(&paths[1]);
    #[cfg(not(windows))]
    {
        let other = build_split_shard(1, 2, 3, &[("c", &[70.0, 80.0, 90.0])]);
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&paths[1])
            .unwrap();
        (&f).write_all(&other).unwrap();
    }
    bump_mtime(&paths[1]);

    let watch = crate::watch::WeightWatch::for_model(&gguf).expect("watch the set");
    let err = watch
        .check()
        .expect_err("a shard rewritten since the load must be reported");
    assert!(
        err.to_string()
            .contains("modification time moved, size unchanged"),
        "{err}"
    );
}

/// The weight watch covers every shard of a split model, not only the one the user named: a
/// changed shard 2 is reported even when the watch was opened by shard 1's path. The change is a
/// truncation, which Windows refuses while the watch holds the file; there it is the modification
/// time.
#[test]
fn the_weight_watch_covers_every_shard() {
    let (_dir, paths) = two_shard_fixture();
    let watch = crate::watch::WeightWatch::open_model(&paths[0]).expect("watch the set");
    watch.check().expect("an untouched set is clean");

    #[cfg(windows)]
    {
        // The model `open_model` mapped is gone: the watch alone refuses the writer.
        assert_writer_refused(&paths[1]);
        bump_mtime(&paths[1]);
    }
    #[cfg(not(windows))]
    let len = std::fs::metadata(&paths[1]).unwrap().len();
    #[cfg(not(windows))]
    std::fs::OpenOptions::new()
        .write(true)
        .open(&paths[1])
        .unwrap()
        .set_len(len / 2)
        .unwrap();

    let err = watch
        .check()
        .expect_err("a changed shard 2 must be reported");
    let msg = err.to_string();
    assert!(
        msg.contains("00002-of-00002"),
        "the error must name shard 2: {msg}"
    );
    #[cfg(windows)]
    assert!(
        msg.contains("modification time moved, size unchanged"),
        "{msg}"
    );
    #[cfg(not(windows))]
    assert!(msg.contains(&format!("{len} -> {}", len / 2)), "{msg}");
}

/// A shard named by `split.count` that is not on disk must fail naming the file, not silently
/// load a model missing a third of its weights.
#[test]
fn a_missing_shard_errors_by_name() {
    let (_dir, paths) = two_shard_fixture();
    std::fs::remove_file(&paths[1]).expect("remove shard 2");
    let err = Gguf::open(&paths[0]).map(drop).expect_err("no shard 2");
    assert!(matches!(err, Error::Io { .. }), "{err:?}");
    let msg = err.to_string();
    assert!(msg.contains("m-Q4_K_M-00002-of-00002.gguf"), "{msg}");
}

/// A shard whose `split.no` disagrees with the position its filename claims means the files
/// are not the set they say they are — every tensor in it would be read from the wrong file.
#[test]
fn a_shard_no_disagreeing_with_its_filename_errors() {
    // Shard 2's file says `split.no = 2` (i.e. the third shard) while being named `-00002-`.
    let (_dir, paths) = write_shard_set(&[
        build_split_shard(0, 2, 3, &[("a", &[1.0]), ("b", &[2.0])]),
        build_split_shard(2, 2, 3, &[("c", &[3.0])]),
    ]);
    let msg = open_err(&paths[0]);
    assert!(
        msg.contains("m-Q4_K_M-00002-of-00002.gguf")
            && msg.contains(KEY_SPLIT_NO)
            && msg.contains(&format!("declares {KEY_SPLIT_NO} = 2 (shard 3)")),
        "{msg}"
    );
}

/// A `split.no` of `u64::MAX` is refused like any other wrong position: the message names the
/// shard it claims to be, one past the number the file holds.
#[test]
fn a_shard_no_of_u64_max_is_refused_rather_than_overflowing() {
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3); // version
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 2); // kv_count
    push_gguf_str(&mut b, KEY_SPLIT_NO);
    push_u32(&mut b, 10); // UINT64
    push_u64(&mut b, u64::MAX);
    push_gguf_str(&mut b, KEY_SPLIT_COUNT);
    push_u32(&mut b, 2); // UINT16
    b.extend_from_slice(&2u16.to_le_bytes());
    let (_dir, paths) = write_shard_set(&[b, build_split_shard(1, 2, 3, &[("c", &[3.0])])]);
    let msg = open_err(&paths[0]);
    assert!(msg.contains("(shard 18446744073709551616)"), "{msg}");
}

/// A later shard's metadata is read for its position and then dropped, whatever a key is named or
/// however large it is, so what is held while the rest are parsed does not grow with it. The set
/// is opened by its second shard here: the opened file is placed like the others.
#[test]
fn a_later_shard_holds_no_metadata_once_placed() {
    // One more KV pair, padded to a multiple of the alignment so the tensor data stays aligned.
    let with_extra_key = |mut shard: Vec<u8>, key: &str| {
        let mut extra = Vec::new();
        push_gguf_str(&mut extra, key);
        push_u32(&mut extra, 8); // STRING
        let fixed = extra.len() + 8;
        let value = "n".repeat((fixed + 4096).next_multiple_of(32) - fixed);
        push_gguf_str(&mut extra, &value);
        shard.splice(24..24, extra);
        let kv_count = u64::from_le_bytes(shard[16..24].try_into().unwrap()) + 1;
        shard[16..24].copy_from_slice(&kv_count.to_le_bytes());
        shard
    };
    let (_dir, paths) = write_shard_set(&[
        build_split_shard(0, 3, 3, &[("a", &[1.0])]),
        with_extra_key(build_split_shard(1, 3, 3, &[("b", &[2.0])]), "general.name"),
        with_extra_key(build_split_shard(2, 3, 3, &[("c", &[3.0])]), "split.note"),
    ]);

    let opened = Gguf::map_and_parse(&paths[1]).expect("parse shard 2");
    assert!(opened.metadata.str("general.name").is_some());
    let parts = Gguf::shard_parts(opened, 3).expect("the set");
    assert_eq!(parts.len(), 3);
    // The first shard's metadata is the model's and stays whole.
    assert!(parts[0].metadata.str("general.architecture").is_some());
    for later in &parts[1..] {
        let keys: Vec<&String> = later.metadata.kv.keys().collect();
        assert!(keys.is_empty(), "{}: {keys:?}", later.path.display());
    }
}

/// Two shards disagreeing about how many shards the model has are not one model.
#[test]
fn a_split_count_mismatch_between_shards_errors() {
    let (_dir, paths) = write_shard_set(&[
        build_split_shard(0, 2, 3, &[("a", &[1.0]), ("b", &[2.0])]),
        build_split_shard(1, 5, 3, &[("c", &[3.0])]),
    ]);
    let msg = open_err(&paths[0]);
    assert!(
        msg.contains("m-Q4_K_M-00002-of-00002.gguf")
            && msg.contains(&format!("declares {KEY_SPLIT_COUNT} = 5 but")),
        "{msg}"
    );
}

/// The filename's `-of-MMMMM` is what BOUNDS the set — it is the reason a hostile
/// `split.count` cannot make the loader enumerate millions of files — so it must agree with
/// the metadata rather than be quietly overridden by it.
#[test]
fn a_filename_total_disagreeing_with_split_count_errors() {
    let (_dir, paths) = write_shard_set(&[
        build_split_shard(0, 7, 3, &[("a", &[1.0]), ("b", &[2.0])]),
        build_split_shard(1, 7, 3, &[("c", &[3.0])]),
    ]);
    let msg = open_err(&paths[0]);
    assert!(
        msg.contains("m-Q4_K_M-00001-of-00002.gguf")
            && msg.contains(&format!("declares {KEY_SPLIT_COUNT} = 7")),
        "{msg}"
    );
}

/// `split.count` on a file that is not named as a shard leaves the rest of the set unnameable.
#[test]
fn a_split_file_without_a_shard_name_errors() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let p = dir.path().join("renamed.gguf");
    std::fs::write(&p, build_split_shard(0, 2, 3, &[("a", &[1.0])])).expect("write");
    let msg = open_err(&p);
    assert!(
        msg.contains("renamed.gguf") && msg.contains("gguf-split"),
        "{msg}"
    );
}

/// The assembled index must be exactly as long as the model says it is: a shard set that
/// parses cleanly but is short a tensor is the failure this whole path exists to prevent.
#[test]
fn a_tensor_total_disagreeing_with_split_tensors_count_errors() {
    let (_dir, paths) = write_shard_set(&[
        build_split_shard(0, 2, 4, &[("a", &[1.0]), ("b", &[2.0])]),
        build_split_shard(1, 2, 4, &[("c", &[3.0])]),
    ]);
    let msg = open_err(&paths[0]);
    assert!(
        msg.contains("hold 3 tensors") && msg.contains(&format!("{KEY_SPLIT_TENSORS_COUNT} = 4")),
        "{msg}"
    );
}

/// Without `split.tensors.count` there is nothing to check the assembled index against, and
/// `gguf-split` always writes it — so its absence is the file not being what it claims.
#[test]
fn a_split_model_without_a_tensor_total_errors() {
    // Hand-built: the first shard's KV block minus `split.tensors.count`.
    let mut b: Vec<u8> = Vec::new();
    push_u32(&mut b, GGUF_MAGIC);
    push_u32(&mut b, 3);
    push_u64(&mut b, 0); // tensor_count
    push_u64(&mut b, 2); // kv_count
    push_gguf_str(&mut b, KEY_SPLIT_NO);
    push_u32(&mut b, 2);
    b.extend_from_slice(&0u16.to_le_bytes());
    push_gguf_str(&mut b, KEY_SPLIT_COUNT);
    push_u32(&mut b, 2);
    b.extend_from_slice(&2u16.to_le_bytes());
    let (_dir, paths) = write_shard_set(&[b, build_split_shard(1, 2, 0, &[])]);
    let msg = open_err(&paths[0]);
    assert!(msg.contains(KEY_SPLIT_TENSORS_COUNT), "{msg}");
}

/// The duplicate-name check must span the SET, not each shard: one name arriving from two
/// shards is the same ambiguity, and `resolve`'s linear `find` would silently serve the first.
#[test]
fn a_tensor_name_repeated_across_shards_errors() {
    let (_dir, paths) = write_shard_set(&[
        build_split_shard(0, 2, 3, &[("a", &[1.0]), ("b", &[2.0])]),
        build_split_shard(1, 2, 3, &[("a", &[3.0])]),
    ]);
    let msg = open_err(&paths[0]);
    assert!(msg.contains("duplicate tensor name 'a'"), "{msg}");
}

/// A shard numbered outside the set its own name describes — `-00000-` (there is no shard
/// zero; the index is 1-based) or one past the total — is not a member of it.
#[test]
fn a_shard_index_outside_its_own_set_errors() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    for (name, shown) in [
        ("m-00000-of-00002.gguf", "numbered 0 of 2"),
        ("m-00003-of-00002.gguf", "numbered 3 of 2"),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, build_split_shard(0, 2, 1, &[("a", &[1.0])])).expect("write");
        let msg = open_err(&p);
        assert!(msg.contains(name) && msg.contains(shown), "{name}: {msg}");
    }
}

/// A file with a shard-shaped NAME but no `split.*` metadata is an ordinary single-file model
/// — the loader follows metadata, never the filename, so nothing goes looking for siblings.
#[test]
fn a_shard_shaped_name_without_split_metadata_is_one_file() {
    let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
    let p = dir.path().join("m-00001-of-00003.gguf");
    std::fs::write(&p, build_fixture()).expect("write");
    let gguf = Gguf::open(&p).expect("a plain GGUF must load whatever it is named");
    assert_eq!(gguf.tensors().len(), 1);
    assert_eq!(gguf.shard_handles().len(), 1);
}

/// A crafted GGUF string whose u64 length prefix exceeds `usize` or the buffer size must
/// return a clean loader error rather than truncating via `as usize` or panicking.
#[test]
fn a_gguf_string_with_oversized_length_errors_cleanly() {
    for raw_len in [u64::MAX, (1u64 << 32) + 4] {
        let mut b: Vec<u8> = Vec::new();
        push_u32(&mut b, GGUF_MAGIC);
        push_u32(&mut b, 3);
        push_u64(&mut b, 0); // tensor_count
        push_u64(&mut b, 1); // kv_count
        push_u64(&mut b, raw_len);
        b.extend_from_slice(b"abcd");

        let dir = infr_plat::test_support::retry_denied(tempfile::tempdir).expect("tempdir");
        let path = dir.path().join("bad_str_len.gguf");
        std::fs::write(&path, &b).expect("write");
        let msg = open_err(&path);
        assert!(
            msg.contains("overflows usize") || msg.contains("unexpected EOF"),
            "raw_len={raw_len:#x}: {msg}"
        );
    }
}

// ── gated real-model test (skipped offline) ───────────────────────────────

#[test]
fn real_model_if_path_set() {
    let required = infr_testkit::RequireModels::from_env().fails_missing_required();
    let Some(path) = std::env::var_os("INFR_TEST_GGUF").map(std::path::PathBuf::from) else {
        assert!(
            !required,
            "INFR_TEST_GGUF is unset, and INFR_TEST_REQUIRE_MODELS requires it"
        );
        infr_testkit::note_skip(&"INFR_TEST_GGUF is unset, so no real GGUF was opened");
        return;
    };
    let gguf = Gguf::open(&path).expect("open real GGUF");
    assert!(
        !gguf.tensors().is_empty(),
        "real model should have at least one tensor"
    );
    assert!(
        !gguf.metadata().kv.is_empty(),
        "real model should have non-empty metadata"
    );
}

/// Shapes whose nonzero dimensions multiply past `usize`, with a zero dimension before, between
/// and after them: the tensor holds no bytes, and a consumer's product over a part of the shape
/// would still overflow.
#[cfg(target_pointer_width = "64")]
const OVERFLOWING_BESIDE_ZERO: [[u64; 3]; 3] = [
    [0, 1 << 40, 1 << 40],
    [1 << 40, 0, 1 << 40],
    [1 << 40, 1 << 40, 0],
];

#[cfg(target_pointer_width = "64")]
#[test]
fn a_gguf_shape_that_overflows_beside_a_zero_dimension_is_refused() {
    for dims in OVERFLOWING_BESIDE_ZERO {
        let msg = open_error(&build_with_tensors(&[("w", &dims, GGML_F32, 0)], 0));
        assert!(msg.contains("overflows usize"), "{dims:?}: {msg}");
    }
}

/// A nonzero part that fits as a count of elements and not as f32 bytes is refused too: a row of
/// it could not be widened.
#[cfg(target_pointer_width = "64")]
#[test]
fn a_gguf_shape_too_large_in_f32_beside_a_zero_dimension_is_refused() {
    for dims in [[1u64 << 62, 0], [0, 1 << 62]] {
        let msg = open_error(&build_with_tensors(&[("w", &dims, GGML_F32, 0)], 0));
        assert!(msg.contains("overflows usize"), "{dims:?}: {msg}");
    }
}

/// A zero dimension beside sizes that do fit is an empty tensor, as before.
#[test]
fn a_gguf_tensor_with_a_zero_dimension_opens_empty() {
    let tmp = write_temp_gguf(&build_with_tensors(&[("w", &[8, 0, 4], GGML_F32, 0)], 0));
    let gguf = Gguf::open(tmp.path()).expect("an empty tensor opens");
    assert_eq!(gguf.tensors()[0].shape, [8, 0, 4]);
    assert_eq!(gguf.tensor_bytes("w").expect("bytes"), &[] as &[u8]);
}

/// The error `with_built` gives for one tensor of `dtype` and `shape` with no bytes.
fn built_error(dtype: DType, shape: Vec<usize>) -> String {
    let tmp = write_temp_gguf(&build_fixture());
    let gguf = Gguf::open(tmp.path()).expect("open fixture");
    let info = infr_core::loader::TensorInfo {
        name: "built".to_string(),
        shape,
        dtype,
        offset: 0,
        nbytes: 0,
    };
    gguf.with_built(vec![(info, std::sync::Arc::from(Vec::new()))])
        .err()
        .expect("must be refused")
        .to_string()
}

#[test]
fn a_built_tensor_whose_byte_count_overflows_is_refused() {
    let msg = built_error(DType::F32, vec![usize::MAX / 2]);
    assert!(msg.contains("no byte count"), "{msg}");
}

#[test]
fn a_built_exl3_tensor_is_refused() {
    let msg = built_error(DType::Exl3, vec![16, 16]);
    assert!(msg.contains("no byte count"), "{msg}");
}

#[cfg(target_pointer_width = "64")]
#[test]
fn a_built_shape_that_overflows_beside_a_zero_dimension_is_refused() {
    for dims in OVERFLOWING_BESIDE_ZERO {
        let msg = built_error(DType::F32, dims.map(|d| d as usize).to_vec());
        assert!(msg.contains("shape overflows"), "{dims:?}: {msg}");
    }
}
