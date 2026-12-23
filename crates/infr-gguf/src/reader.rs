//! The byte cursor over a GGUF header: its primitive reads, the metadata values and the limits
//! that bound what a crafted file can make them allocate.

use infr_core::{
    error::{Error, Result},
    loader::MetaValue,
};

/// Cap on up-front `with_capacity` reservations driven by header counts (KV pairs, tensor info
/// entries, metadata arrays).
///
/// Decoded Rust entries (`MetaValue`, map buckets, `RawTensor`s) are tens of bytes each,
/// whereas an encoded entry can be as small as one byte, so clamping a reservation only by the
/// file's remaining byte length still lets a crafted count on a real-sized file request tens of
/// GiB before parsing anything and abort on OOM. Real headers hold at most a few thousand entries
/// and grow via `push`/`insert` past this cap.
pub const RESERVE_MAX_ENTRIES: usize = 1024;

/// Per-file element budget across all metadata arrays in one GGUF shard (16 Mi elements).
///
/// Each metadata array element is stored as a [`MetaValue`], so an array of 1-byte `UINT8`
/// entries expands many times on the heap. Decremented at every array header on [`Reader`] so a
/// file cannot bypass the cap by splitting elements across many arrays, while leaving wide
/// headroom over real vocabularies and sign tables (typically under 1 Mi elements total).
pub const MAX_META_ARRAY_ELEMENTS: u64 = 16 << 20;

/// Hard ceiling on how deeply metadata ARRAY values (GGUF type 9) may nest.
///
/// `read_meta_value` is recursive: an ARRAY reads an `elem_type` and then parses `count`
/// values of that type, and `elem_type` may itself be ARRAY. Each nesting level costs the
/// attacker only 12 bytes of file (u32 elem_type + u64 count) but one full stack frame of
/// ours, so a ~1 MB crafted GGUF nests ~85 000 deep and blows the stack — a SIGSEGV/abort
/// the caller cannot catch, not a `Result` it can report. Since `Gguf::open` is reachable
/// from "open this model I downloaded", that is a remote DoS on the whole process.
///
/// 64 is far above anything real: GGUF metadata in the wild is at most 2 levels deep
/// (arrays of strings, arrays of arrays for token-type tables), and llama.cpp's own reader
/// uses a comparable bound. Well-formed files never see this guard.
const MAX_META_DEPTH: usize = 64;

/// Human-readable GGUF metadata value type name for diagnostics.
pub fn gguf_type_name(vtype: u32) -> &'static str {
    match vtype {
        0 => "UINT8",
        1 => "INT8",
        2 => "UINT16",
        3 => "INT16",
        4 => "UINT32",
        5 => "INT32",
        6 => "FLOAT32",
        7 => "BOOL",
        8 => "STRING",
        9 => "ARRAY",
        10 => "UINT64",
        11 => "INT64",
        12 => "FLOAT64",
        _ => "UNKNOWN",
    }
}

/// Minimum encoded byte size of one GGUF metadata value of type `vtype`, refusing unknown tags.
fn min_encoded_size(vtype: u32) -> Result<u64> {
    match vtype {
        0 | 1 | 7 => Ok(1),   // UINT8, INT8, BOOL
        2 | 3 => Ok(2),       // UINT16, INT16
        4..=6 => Ok(4),       // UINT32, INT32, FLOAT32
        8 | 10..=12 => Ok(8), // STRING (u64 len), UINT64, INT64, FLOAT64
        9 => Ok(12),          // ARRAY (u32 elem_type + u64 count)
        _ => Err(Error::Loader(format!("GGUF: unknown value type {vtype}"))),
    }
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pub(super) pos: usize,
    pub(super) remaining_array_elements: u64,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Reader<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            remaining_array_elements: MAX_META_ARRAY_ELEMENTS,
        }
    }

    /// Bytes left to read from the current cursor. Bounds how many encoded elements can still fit
    /// in the file (not a safe `with_capacity` size on its own, since decoded entries are much
    /// larger than their encoded bytes; see [`RESERVE_MAX_ENTRIES`]).
    pub(super) fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn ensure(&self, n: usize) -> Result<()> {
        // `checked_add`: a bogus near-`usize::MAX` length prefix must error, never
        // overflow `pos + n` (debug panic / release wrap → out-of-bounds slice panic).
        let end = self.pos.checked_add(n).ok_or_else(|| {
            Error::Loader(format!(
                "GGUF: length {n} at offset {} overflows usize",
                self.pos
            ))
        })?;
        if end > self.buf.len() {
            Err(Error::Loader(format!(
                "GGUF: unexpected EOF at offset {} (need {n} more bytes, file is {} bytes)",
                self.pos,
                self.buf.len()
            )))
        } else {
            Ok(())
        }
    }

    fn read_u8(&mut self) -> Result<u8> {
        self.ensure(1)?;
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        self.ensure(2)?;
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    pub(super) fn read_u32(&mut self) -> Result<u32> {
        self.ensure(4)?;
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    pub(super) fn read_u64(&mut self) -> Result<u64> {
        self.ensure(8)?;
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_f32(&mut self) -> Result<f32> {
        self.ensure(4)?;
        let v = f32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }

    fn read_f64(&mut self) -> Result<f64> {
        self.ensure(8)?;
        let v = f64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }

    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    /// Read a GGUF string: u64 length prefix then UTF-8 bytes (no NUL).
    pub(super) fn read_gguf_str(&mut self) -> Result<String> {
        let raw_len = self.read_u64()?;
        let len = usize::try_from(raw_len).map_err(|_| {
            Error::Loader(format!(
                "GGUF: string length {raw_len} overflows usize at offset {}",
                self.pos
            ))
        })?;
        self.ensure(len)?;
        let s = std::str::from_utf8(&self.buf[self.pos..self.pos + len])
            .map_err(|e| {
                Error::Loader(format!(
                    "GGUF: invalid UTF-8 string at offset {}: {e}",
                    self.pos
                ))
            })?
            .to_owned();
        self.pos += len;
        Ok(s)
    }

    /// Parse a metadata value given its GGUF type tag.
    ///
    /// Entry point for a top-level KV value; the recursion (nested ARRAYs) runs through
    /// [`Self::read_meta_value_at_depth`], which refuses to nest past [`MAX_META_DEPTH`].
    pub(super) fn read_meta_value(&mut self, vtype: u32) -> Result<MetaValue> {
        self.read_meta_value_at_depth(vtype, 0)
    }

    /// Recursively parse a metadata value given its GGUF type tag, tracking how many ARRAY
    /// levels deep we already are so a crafted file cannot recurse us off the stack. See
    /// [`MAX_META_DEPTH`] for why the ceiling exists and why 64 is safe for real files.
    fn read_meta_value_at_depth(&mut self, vtype: u32, depth: usize) -> Result<MetaValue> {
        match vtype {
            0 => Ok(MetaValue::U64(self.read_u8()? as u64)), // UINT8
            1 => Ok(MetaValue::I64(self.read_i8()? as i64)), // INT8
            2 => Ok(MetaValue::U64(self.read_u16()? as u64)), // UINT16
            3 => Ok(MetaValue::I64(self.read_i16()? as i64)), // INT16
            4 => Ok(MetaValue::U64(self.read_u32()? as u64)), // UINT32
            5 => Ok(MetaValue::I64(self.read_i32()? as i64)), // INT32
            6 => Ok(MetaValue::F64(self.read_f32()? as f64)), // FLOAT32
            7 => Ok(MetaValue::Bool(self.read_bool()?)),     // BOOL
            8 => Ok(MetaValue::Str(self.read_gguf_str()?)),  // STRING
            9 => {
                // ARRAY: u32 elem_type, u64 count, then count × elem
                // Refuse before descending: an ARRAY-of-ARRAY chain costs 12 bytes per level
                // on disk and one stack frame here, so without this the parse dies by
                // stack overflow (uncatchable) instead of returning an error.
                if depth >= MAX_META_DEPTH {
                    return Err(Error::Loader(format!(
                        "GGUF: metadata array nesting exceeds the maximum depth of {MAX_META_DEPTH} at offset {}",
                        self.pos
                    )));
                }
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                let min_size = min_encoded_size(elem_type)?;
                if count > self.remaining_array_elements {
                    return Err(Error::Loader(format!(
                        "GGUF: metadata array of {count} elements exceeds remaining per-file \
                         element budget of {} (cap {MAX_META_ARRAY_ELEMENTS}) at offset {}",
                        self.remaining_array_elements, self.pos
                    )));
                }
                let remaining = self.remaining() as u64;
                let min_bytes = count.checked_mul(min_size).ok_or_else(|| {
                    Error::Loader(format!(
                        "GGUF: metadata array of {count} {} elements overflows byte size at \
                         offset {}",
                        gguf_type_name(elem_type),
                        self.pos
                    ))
                })?;
                if min_bytes > remaining {
                    return Err(Error::Loader(format!(
                        "GGUF: metadata array of {count} {} elements requires at least \
                         {min_bytes} bytes, exceeding {remaining} remaining bytes at offset {}",
                        gguf_type_name(elem_type),
                        self.pos
                    )));
                }
                self.remaining_array_elements -= count;
                // Fixed reservation cap: decoded `MetaValue` slots are far larger than encoded
                // bytes, so `Vec::push` grows past `RESERVE_MAX_ENTRIES` as elements are actually
                // read.
                let mut arr = Vec::with_capacity(count.min(RESERVE_MAX_ENTRIES as u64) as usize);
                for _ in 0..count {
                    arr.push(self.read_meta_value_at_depth(elem_type, depth + 1)?);
                }
                Ok(MetaValue::Arr(arr))
            }
            10 => Ok(MetaValue::U64(self.read_u64()?)), // UINT64
            11 => Ok(MetaValue::I64(self.read_i64()?)), // INT64
            12 => Ok(MetaValue::F64(self.read_f64()?)), // FLOAT64
            _ => Err(Error::Loader(format!("GGUF: unknown value type {vtype}"))),
        }
    }
}
