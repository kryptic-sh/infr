//! The flash-prefill capture diagnosis's shared half: where its files live, their format, and how
//! its knobs parse. The capture (`infr-llama/tests/facap_capture.rs`) writes a file and the GPU
//! test (`infr-vulkan/src/attn_flash_capture_tests.rs`) reads it; neither crate depends on the
//! other, so the format is defined once here.
//!
//! The knobs are read at the call sites, each with a literal `std::env::var` of its own name, as
//! the repository's env-read guard requires, and handed to [`Knobs::parse`] and [`parse_rows`],
//! which only parse.

use std::io::Write;
use std::path::PathBuf;

/// The file's magic: also its version.
const MAGIC: &[u8; 8] = b"FACAP001";
/// Bytes of the header: the magic, seven `u32`s and the scale.
const HEADER_LEN: usize = 8 + 7 * 4 + 4;

/// The model [`Knobs`] name when `INFR_FACAP_MODEL` is unset.
pub const DEFAULT_MODEL: &str = "qwen3-0.6b";
/// The depth [`Knobs`] name when `INFR_FACAP_DEPTH` is unset.
pub const DEFAULT_DEPTH: usize = 16384;
/// The layer [`Knobs`] name when `INFR_FACAP_LAYER` is unset.
pub const DEFAULT_LAYER: usize = 14;

/// `INFR_FACAP_MODEL`, `INFR_FACAP_DEPTH` and `INFR_FACAP_LAYER`, parsed, with the defaults filled
/// in and a record of whether any was set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Knobs {
    pub model: String,
    pub depth: usize,
    pub layer: usize,
    /// Whether the user named any of the three: a run that then cannot compare anything is a
    /// failure, not a skip.
    pub explicit: bool,
}

impl Knobs {
    /// Parse the three variables' values (`None`: unset). Panics on a value that is not a count.
    pub fn parse(model: Option<String>, depth: Option<String>, layer: Option<String>) -> Knobs {
        let explicit = model.is_some() || depth.is_some() || layer.is_some();
        Knobs {
            model: model.unwrap_or_else(|| DEFAULT_MODEL.to_string()),
            depth: count("INFR_FACAP_DEPTH", depth, DEFAULT_DEPTH),
            layer: count("INFR_FACAP_LAYER", layer, DEFAULT_LAYER),
            explicit,
        }
    }

    /// The capture file of these knobs, in the cache directory; `None` when the home directory is
    /// unknown.
    pub fn file(&self) -> Option<PathBuf> {
        let name = format!("{}-d{}-l{}.facap", self.model, self.depth, self.layer);
        cache_dir().map(|d| d.join(name))
    }
}

fn count(name: &str, value: Option<String>, default: usize) -> usize {
    value.map_or(default, |v| {
        v.trim()
            .parse()
            .unwrap_or_else(|e| panic!("{name}={v:?}: {e}"))
    })
}

/// `INFR_FACAP_ROWS`'s value, a comma separated list of row counts, each at least 2 (the standard
/// error of a case divides by its rows less one); `None` when unset.
pub fn parse_rows(value: Option<String>) -> Option<Vec<usize>> {
    value.map(|v| {
        v.split(',')
            .map(|r| {
                let n = count("INFR_FACAP_ROWS", Some(r.to_string()), 0);
                assert!(
                    n >= 2,
                    "INFR_FACAP_ROWS: {n} rows: a case needs at least two"
                );
                n
            })
            .collect()
    })
}

/// `infr-facap` under the cache base the rest of the repository resolves
/// (`infr_plat::paths::cache_home`: `$XDG_CACHE_HOME`, else `~/.cache`); `None` when the home
/// directory is unknown.
pub fn cache_dir() -> Option<PathBuf> {
    infr_plat::paths::cache_home().map(|b| b.join("infr-facap"))
}

/// One captured layer: Q `[rows, n_head, head_dim]`, K and V `[kv_len, n_kv, head_dim]`, each value
/// exactly an f16 (as f32).
#[derive(Clone, Debug, PartialEq)]
pub struct Capture {
    pub rows: usize,
    pub kv_len: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_layer: usize,
    pub layer: usize,
    pub scale: f32,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl Capture {
    /// Check the shapes the vectors must have.
    fn check(&self) {
        assert_eq!(self.q.len(), self.rows * self.n_head * self.head_dim);
        assert_eq!(self.k.len(), self.kv_len * self.n_kv * self.head_dim);
        assert_eq!(self.v.len(), self.k.len());
    }

    /// Write the file: the magic, little-endian `u32` rows, kv_len, n_head, n_kv, head_dim,
    /// n_layer and layer, the `f32` scale, then Q, K and V rounded to f16 bits.
    pub fn write(&self, out: &mut impl Write) -> std::io::Result<()> {
        self.check();
        out.write_all(MAGIC)?;
        for v in [
            self.rows,
            self.kv_len,
            self.n_head,
            self.n_kv,
            self.head_dim,
            self.n_layer,
            self.layer,
        ] {
            out.write_all(&u32::try_from(v).expect("fits u32").to_le_bytes())?;
        }
        out.write_all(&self.scale.to_le_bytes())?;
        for part in [&self.q, &self.k, &self.v] {
            let bits: Vec<u16> = part
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits().to_le())
                .collect();
            out.write_all(bytemuck::cast_slice(&bits))?;
        }
        Ok(())
    }

    /// Parse [`write`](Self::write)'s file. Panics on a file that is not one, or is cut short.
    pub fn read(bytes: &[u8]) -> Capture {
        assert!(bytes.len() >= HEADER_LEN, "a capture file cut short");
        assert_eq!(&bytes[..8], MAGIC, "not a capture file, or another version");
        let u32_at = |i: usize| {
            u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize
        };
        let (rows, kv_len, n_head, n_kv, head_dim, n_layer, layer) = (
            u32_at(0),
            u32_at(1),
            u32_at(2),
            u32_at(3),
            u32_at(4),
            u32_at(5),
            u32_at(6),
        );
        let scale = f32::from_le_bytes(bytes[8 + 28..8 + 32].try_into().unwrap());
        let mut at = HEADER_LEN;
        let mut take = |n: usize| -> Vec<f32> {
            let end = at + 2 * n;
            assert!(end <= bytes.len(), "a capture file cut short");
            let part = &bytes[at..end];
            at = end;
            part.as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect()
        };
        let q = take(rows * n_head * head_dim);
        let k = take(kv_len * n_kv * head_dim);
        let v = take(kv_len * n_kv * head_dim);
        assert_eq!(at, bytes.len(), "trailing bytes in the capture file");
        Capture {
            rows,
            kv_len,
            n_head,
            n_kv,
            head_dim,
            n_layer,
            layer,
            scale,
            q,
            k,
            v,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Capture {
        let f16s = |n: usize, salt: f32| -> Vec<f32> {
            (0..n)
                .map(|i| half::f16::from_f32(salt + i as f32 * 0.37).to_f32())
                .collect()
        };
        Capture {
            rows: 2,
            kv_len: 5,
            n_head: 4,
            n_kv: 2,
            head_dim: 8,
            n_layer: 28,
            layer: 14,
            scale: 0.125,
            q: f16s(2 * 4 * 8, 1.0),
            k: f16s(5 * 2 * 8, -3.0),
            v: f16s(5 * 2 * 8, 0.5),
        }
    }

    /// What `write` puts out, `read` gives back, value for value.
    #[test]
    fn a_capture_reads_back_as_written() {
        let c = sample();
        let mut bytes = Vec::new();
        c.write(&mut bytes).unwrap();
        assert_eq!(Capture::read(&bytes), c);
    }

    /// A file cut short, or with another magic, is refused, not read as a smaller capture.
    #[test]
    #[should_panic(expected = "cut short")]
    fn a_truncated_capture_is_refused() {
        let mut bytes = Vec::new();
        sample().write(&mut bytes).unwrap();
        bytes.pop();
        bytes.pop();
        Capture::read(&bytes);
    }

    /// Unset knobs take the defaults and are not explicit; any set one is.
    #[test]
    fn knobs_default_and_remember_whether_they_were_named() {
        let d = Knobs::parse(None, None, None);
        assert_eq!(
            (d.model.as_str(), d.depth, d.layer, d.explicit),
            (DEFAULT_MODEL, DEFAULT_DEPTH, DEFAULT_LAYER, false)
        );
        let k = Knobs::parse(None, Some("32768".into()), None);
        assert_eq!((k.depth, k.explicit), (32768, true));
        assert_eq!(parse_rows(Some("5, 16".into())), Some(vec![5, 16]));
        assert_eq!(parse_rows(None), None);
    }

    /// A one-row case has no standard error, so it is refused when the knob is parsed.
    #[test]
    #[should_panic(expected = "at least two")]
    fn a_one_row_case_is_refused() {
        parse_rows(Some("5,1".into()));
    }
}
