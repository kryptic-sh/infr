//! The safetensors container: an 8-byte little-endian header length, a JSON header naming each
//! tensor's dtype, shape and byte range, then the raw tensor bytes.
//!
//! Format: <https://github.com/huggingface/safetensors> (README, "Format"). Every field comes
//! from a downloaded file, so each is checked before it is used: the header length against the
//! file, every byte range against the data region and against its neighbours, every size against
//! its shape and dtype. The parse only reads the header; tensor bytes stay in the caller's mapping.

mod header;

use crate::{Error, Result, layout::checked_numel};
use header::{Fields, Shallow};
use infr_core::tensor::DType;

/// Upper bound on the JSON header's length, as the reference implementation has one (the
/// `safetensors` crate's `MAX_HEADER_SIZE`, 100 MB). A real header is a few hundred bytes per
/// tensor, so this admits several hundred thousand tensors. It bounds the text read; what is held
/// while reading it grows with the number of tensors ([`header`]).
pub const MAX_HEADER_LEN: u64 = 100_000_000;

/// Upper bound on a tensor's number of dimensions. The format sets none; this leaves headroom over
/// the convolution weights of vision towers, which have the highest rank among the models infr
/// loads.
const MAX_TENSOR_DIMS: usize = 8;

/// The key holding the file's free-form string metadata rather than a tensor.
const METADATA_KEY: &str = "__metadata__";

/// One tensor as its header entry describes it. `begin`/`end` are offsets into the data region
/// (the bytes after the header), as the format defines them.
#[derive(Clone, Debug, PartialEq)]
pub struct StTensor {
    pub name: String,
    pub dtype: DType,
    /// In the file's own order: outermost dimension first (PyTorch order, the reverse of GGUF's).
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

/// A parsed header: the tensors in data-region order and where the data region starts in the
/// file. The `__metadata__` strings are checked for shape and not kept: nothing infr loads reads
/// them.
#[derive(Debug)]
pub struct StHeader {
    pub tensors: Vec<StTensor>,
    pub data_start: usize,
}

/// The dtype and element size (bytes) of a safetensors dtype infr loads, or the reason it is
/// refused.
///
/// The unquantised float formats a GGUF can also hold map onto the seam as themselves. Three
/// integer cases exist only for EXL3 and are taken by tensor name, never by dtype alone: an `I16`
/// named `*.trellis` is [`DType::Exl3`], an `I32` named `*.mcg` or `*.mul1` is a codebook marker,
/// and an `I16` named `*.su` / `*.sv` is the legacy packed sign vector, refused with its reason.
/// The other names the format defines are refused by name, so a file in one of them says what it
/// is rather than "unknown dtype"; a name the format does not define at all is refused as unknown.
fn dtype_of(name: &str, tensor: &str) -> Result<(DType, usize)> {
    let is = |suffixes: &[&str]| suffixes.iter().any(|s| tensor.ends_with(s));
    match name {
        "F32" => Ok((DType::F32, 4)),
        "F16" => Ok((DType::F16, 2)),
        "BF16" => Ok((DType::Bf16, 2)),
        "I16" if is(&[".trellis"]) => Ok((DType::Exl3, 2)),
        "I16" if is(&[".su", ".sv"]) => Err(Error::unsupported(format!(
            "safetensors: tensor '{tensor}' is an EXL3 legacy packed sign vector (su / sv), which \
             infr does not read (only the unpacked suh / svh scale vectors)"
        ))),
        "I32" if is(&[".mcg", ".mul1"]) => Ok((DType::I32, 4)),
        "F64" | "I64" | "U64" | "I32" | "U32" | "I16" | "U16" | "I8" | "U8" | "BOOL"
        | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "F6_E2M3" | "F6_E3M2" | "F4" | "C64" => {
            Err(Error::unsupported(format!(
                "safetensors: tensor '{tensor}' has dtype {name}, which infr does not load \
                 (supported: F32, F16, BF16)"
            )))
        }
        other => Err(Error::malformed(format!(
            "safetensors: tensor '{tensor}' has unknown dtype {other:?}"
        ))),
    }
}

/// Parse and check the header of the safetensors file whose whole contents are `buf`.
pub fn parse_header(buf: &[u8]) -> Result<StHeader> {
    let len_bytes: [u8; 8] = buf
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| {
            Error::malformed(format!(
                "safetensors: file is {} bytes, too short for the 8-byte header length",
                buf.len()
            ))
        })?;
    let n = u64::from_le_bytes(len_bytes);
    if n > MAX_HEADER_LEN {
        return Err(Error::malformed(format!(
            "safetensors: header length {n} exceeds the {MAX_HEADER_LEN}-byte cap"
        )));
    }
    // `n <= MAX_HEADER_LEN`, so neither the conversion nor the add can overflow.
    let data_start = 8 + n as usize;
    if data_start > buf.len() {
        return Err(Error::malformed(format!(
            "safetensors: header length {n} runs past the end of the {}-byte file",
            buf.len()
        )));
    }
    let text = &buf[8..data_start];
    // The format requires the header to open with `{`; it may be padded with trailing spaces,
    // which the JSON parser accepts as whitespace.
    if text.first() != Some(&b'{') {
        return Err(Error::malformed(
            "safetensors: header does not start with '{'".into(),
        ));
    }
    let text = std::str::from_utf8(text).map_err(|e| invalid_json(&e))?;
    let mut tensors = header::tensors(text)?;

    let data_len = buf.len() - data_start;
    // The format requires the tensors to cover the data region exactly: sorted by offset, each
    // starting where the one before it ends, the last ending at the end of the file. That one rule
    // rules out overlapping tensors, holes and trailing bytes.
    tensors.sort_by_key(|t| (t.begin, t.end));
    let mut expected = 0usize;
    for t in &tensors {
        if t.begin != expected {
            return Err(Error::malformed(format!(
                "safetensors: tensor '{}' starts at data offset {}, expected {expected} (tensors \
                 must cover the data region without gaps or overlaps)",
                t.name, t.begin
            )));
        }
        expected = t.end;
    }
    if expected != data_len {
        return Err(Error::malformed(format!(
            "safetensors: tensors cover {expected} bytes but the data region is {data_len} bytes"
        )));
    }
    Ok(StHeader {
        tensors,
        data_start,
    })
}

/// The refusal of a header that does not read as JSON.
fn invalid_json(e: &dyn std::fmt::Display) -> Error {
    Error::malformed(format!("safetensors: header is not valid JSON: {e}"))
}

/// One tensor entry: `{"dtype": .., "shape": [..], "data_offsets": [begin, end]}`, nothing else.
fn parse_entry(name: String, fields: Option<Fields>) -> Result<StTensor> {
    let bad = |what: &str| Error::malformed(format!("safetensors: tensor '{name}': {what}"));
    let Some(fields) = fields else {
        return Err(bad("entry is not an object"));
    };
    let Some(Shallow::Text(dtype_name)) = &fields.dtype else {
        return Err(bad("missing or non-string dtype"));
    };
    let (dtype, elem) = dtype_of(dtype_name, &name)?;
    let Some(Shallow::Array(dims, rank)) = &fields.shape else {
        return Err(bad("missing or non-array shape"));
    };
    if *rank > MAX_TENSOR_DIMS {
        return Err(bad(&format!(
            "shape has {rank} dimensions (max {MAX_TENSOR_DIMS})"
        )));
    }
    // Sized at once: a header holds many tensors, and `collect` would leave spare capacity.
    let mut shape = Vec::with_capacity(dims.len());
    for d in dims {
        let dim = match d {
            Shallow::Uint(n) => usize::try_from(*n).ok(),
            _ => None,
        };
        shape.push(dim.ok_or_else(|| bad(&format!("shape entry {d} is not a dimension")))?);
    }
    let pair = match &fields.data_offsets {
        Some(Shallow::Array(items, 2)) => <&[Shallow; 2]>::try_from(items.as_slice()).ok(),
        _ => None,
    };
    let [begin, end] = pair.ok_or_else(|| bad("data_offsets is not a [begin, end] pair"))?;
    let offset = |v: &Shallow| {
        match v {
            Shallow::Uint(n) => usize::try_from(*n).ok(),
            _ => None,
        }
        .ok_or_else(|| bad(&format!("data offset {v} is not a byte offset")))
    };
    let (begin, end) = (offset(begin)?, offset(end)?);
    if end < begin {
        return Err(bad(&format!("data_offsets [{begin}, {end}] run backwards")));
    }
    let nbytes = checked_numel(&shape)
        .and_then(|numel| numel.checked_mul(elem))
        .ok_or_else(|| bad(&format!("shape {shape:?} overflows usize bytes")))?;
    if end - begin != nbytes {
        return Err(bad(&format!(
            "data_offsets [{begin}, {end}] hold {} bytes, but shape {shape:?} of {dtype_name} \
             needs {nbytes}",
            end - begin
        )));
    }
    Ok(StTensor {
        name,
        dtype,
        shape,
        begin,
        end,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A safetensors file: `header` as the JSON header, `data` as the data region.
    pub fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn err(buf: &[u8]) -> String {
        parse_header(buf).expect_err("must be refused").to_string()
    }

    #[test]
    fn a_well_formed_file_parses_in_data_order() {
        let buf = file(
            r#"{"__metadata__":{"format":"pt"},
                "b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]},
                "a":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}  "#,
            &[0; 12],
        );
        let h = parse_header(&buf).unwrap();
        assert_eq!(h.data_start, buf.len() - 12);
        let names: Vec<_> = h.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(h.tensors[0].shape, [1, 2]);
        assert_eq!(h.tensors[0].dtype, DType::Bf16);
        assert_eq!((h.tensors[1].begin, h.tensors[1].end), (4, 12));
    }

    #[test]
    fn a_file_shorter_than_the_length_field_is_refused() {
        assert!(err(&[1, 2, 3]).contains("too short"));
    }

    #[test]
    fn a_header_length_over_the_cap_is_refused() {
        let mut buf = (MAX_HEADER_LEN + 1).to_le_bytes().to_vec();
        buf.extend_from_slice(b"{}");
        assert!(err(&buf).contains("cap"));
    }

    #[test]
    fn a_header_length_past_the_end_of_the_file_is_refused() {
        let mut buf = 100u64.to_le_bytes().to_vec();
        buf.extend_from_slice(b"{}");
        assert!(err(&buf).contains("past the end"));
    }

    #[test]
    fn a_header_that_is_not_a_json_object_is_refused() {
        assert!(err(&file("{not json", &[])).contains("not valid JSON"));
        assert!(err(&file("[1]", &[])).contains("start with"));
    }

    #[test]
    fn an_unknown_dtype_is_refused_by_name() {
        let e = err(&file(
            r#"{"t":{"dtype":"Q9","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
        ));
        assert!(e.contains("unknown dtype \"Q9\""), "{e}");
    }

    #[test]
    fn a_known_but_unsupported_dtype_is_refused_by_name() {
        let e = err(&file(
            r#"{"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#,
            &[0],
        ));
        assert!(e.contains("dtype I8"), "{e}");
    }

    #[test]
    fn a_size_that_disagrees_with_the_shape_is_refused() {
        let e = err(&file(
            r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            &[0; 4],
        ));
        assert!(e.contains("needs 8"), "{e}");
    }

    #[test]
    fn a_shape_whose_size_overflows_is_refused() {
        let e = err(&file(
            r#"{"t":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,4]}}"#,
            &[0; 4],
        ));
        assert!(e.contains("overflows"), "{e}");
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_shape_that_overflows_beside_a_zero_dimension_is_refused() {
        for shape in [
            "0,1099511627776,1099511627776",
            "1099511627776,0,1099511627776",
            "1099511627776,1099511627776,0",
        ] {
            let e = err(&file(
                &format!(r#"{{"t":{{"dtype":"F32","shape":[{shape}],"data_offsets":[0,0]}}}}"#),
                &[],
            ));
            assert!(e.contains("overflows"), "{shape}: {e}");
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_shape_too_large_in_f32_beside_a_zero_dimension_is_refused() {
        for shape in ["4611686018427387904,0", "0,4611686018427387904"] {
            let e = err(&file(
                &format!(r#"{{"t":{{"dtype":"F32","shape":[{shape}],"data_offsets":[0,0]}}}}"#),
                &[],
            ));
            assert!(e.contains("overflows"), "{shape}: {e}");
        }
    }

    #[test]
    fn a_shape_with_more_dimensions_than_the_limit_is_refused() {
        let entry = |n: usize| {
            let shape = vec!["1"; n].join(",");
            file(
                &format!(r#"{{"t":{{"dtype":"F32","shape":[{shape}],"data_offsets":[0,4]}}}}"#),
                &[0; 4],
            )
        };
        let h = parse_header(&entry(MAX_TENSOR_DIMS)).unwrap();
        assert_eq!(h.tensors[0].shape.len(), MAX_TENSOR_DIMS);
        let e = err(&entry(MAX_TENSOR_DIMS + 1));
        let want = format!("{} dimensions (max {MAX_TENSOR_DIMS})", MAX_TENSOR_DIMS + 1);
        assert!(e.contains(&want), "{e}");
    }

    #[test]
    fn a_name_written_twice_is_refused() {
        let entry = r#"{"dtype":"F32","shape":[0],"data_offsets":[0,0]}"#;
        for (header, refusal) in [
            (
                format!(r#"{{"a":{entry},"b":{entry},"a":{entry}}}"#),
                "'a' is written twice",
            ),
            (
                format!(r#"{{"__metadata__":{{}},"a":{entry},"__metadata__":{{}}}}"#),
                "'__metadata__' is written twice",
            ),
            (
                r#"{"a":{"dtype":"F32","dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#
                    .to_string(),
                "tensor 'a': field \"dtype\" is written twice",
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[0],"shape":[0],"data_offsets":[0,0]}}"#.to_string(),
                "tensor 'a': field \"shape\" is written twice",
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0],"data_offsets":[0,0]}}"#
                    .to_string(),
                "tensor 'a': field \"data_offsets\" is written twice",
            ),
        ] {
            let e = err(&file(&header, &[]));
            assert!(e.contains(refusal), "{header}: {e}");
        }
    }

    #[test]
    fn overlapping_tensors_are_refused() {
        let e = err(&file(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
                "b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            &[0; 12],
        ));
        assert!(e.contains("'b' starts at data offset 4, expected 8"), "{e}");
    }

    #[test]
    fn a_hole_in_the_data_region_is_refused() {
        let e = err(&file(
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
            &[0; 8],
        ));
        assert!(e.contains("expected 0"), "{e}");
    }

    #[test]
    fn a_range_past_the_data_region_is_refused() {
        let e = err(&file(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
            &[0; 4],
        ));
        assert!(e.contains("cover 8 bytes but the data region is 4"), "{e}");
    }

    #[test]
    fn backwards_offsets_and_unknown_fields_are_refused() {
        let e = err(&file(
            r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[4,0]}}"#,
            &[0; 4],
        ));
        assert!(e.contains("backwards"), "{e}");
        let e = err(&file(
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":1}}"#,
            &[0; 4],
        ));
        assert!(e.contains("unknown field"), "{e}");
    }

    #[test]
    fn a_repeated_metadata_key_is_accepted() {
        let h = parse_header(&file(r#"{"__metadata__":{"k":"v","k":"w"}}"#, &[])).unwrap();
        assert!(h.tensors.is_empty());
    }

    #[test]
    fn non_string_metadata_is_refused() {
        let e = err(&file(r#"{"__metadata__":{"format":1}}"#, &[]));
        assert!(e.contains("not a string"), "{e}");
    }
}
