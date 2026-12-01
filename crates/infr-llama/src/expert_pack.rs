//! The expert pack: a MoE model's routed experts rewritten so that ONE expert of one layer — its
//! slice of the fused `ffn_gate_up_exps` bank and its slice of `ffn_down_exps` — is ONE contiguous,
//! page-aligned read, the way TurboFieldfare's per-expert blobs are laid out.
//!
//! On disk, beside the model: `<model>.gguf.experts/` holding `experts.bin` and `layout.json`.
//! `experts.bin` is, for every MoE layer in increasing layer order (`li` = its position among the
//! MoE layers), `n_expert` blobs; blob `(li, e)` starts at `(li * n_expert + e) * stride`. Inside a
//! blob: the expert's gate_up slice at 0, zeros up to `D = round_up(G, 4096)`, the down slice at
//! `D`, zeros up to `stride = round_up(D + Dn, 4096)`. Bytes are the GGUF's, verbatim — or, in a
//! split pack (`"split": true` in `layout.json`, Q4_0 banks only), each slice rewritten as its
//! blocks' 16-byte quants back to back followed by their f16 scales: the same bytes and length,
//! with every quant run 16-byte aligned for the GPU (`mrow_gemv_soa.comp -DPAGED`).
//!
//! [`open`] checks `layout.json` against the GGUF it is opened with and refuses on any mismatch,
//! so a stale or foreign pack is never read as this model's experts.

use anyhow::{bail, ensure, Context, Result};
use infr_core::WeightSource;
use infr_gguf::Gguf;
use serde_json::{json, Value};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const LAYOUT_VERSION: u64 = 1;
/// Every blob section starts on this boundary, so a section read can be page-aligned.
const PAGE: usize = 4096;
/// The most bytes [`pack_experts`] holds in memory at once while copying a slice.
const COPY_CHUNK: usize = 8 << 20;
const EXPERTS_FILE: &str = "experts.bin";
const LAYOUT_FILE: &str = "layout.json";

/// A validated pack: where each section of an expert's blob is, and where each MoE layer starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPack {
    /// `experts.bin`.
    pub path: PathBuf,
    pub n_expert: usize,
    /// Bytes per expert blob.
    pub stride: usize,
    pub gate_up_off: usize,
    pub gate_up_len: usize,
    pub down_off: usize,
    pub down_len: usize,
    /// Per MoE layer, in increasing layer order: `(layer, offset of its expert 0 in experts.bin)`.
    pub layer_offsets: Vec<(usize, u64)>,
    /// Whether each slice is split: quants first, then scales (see the module doc).
    pub split: bool,
}

/// Bytes of one Q4_0 block: an f16 scale, then 16 bytes of quants.
const Q4_0_BLOCK: usize = 18;

/// Rewrite the Q4_0 blocks `src` as their quants back to back, then their scales, into `dst`
/// (same length).
fn split_q4_0(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / Q4_0_BLOCK;
    let (quants, scales) = dst.split_at_mut(n * 16);
    for (i, block) in src.chunks_exact(Q4_0_BLOCK).enumerate() {
        scales[i * 2..i * 2 + 2].copy_from_slice(&block[..2]);
        quants[i * 16..i * 16 + 16].copy_from_slice(&block[2..]);
    }
}

/// `<gguf>.experts`, the pack directory [`pack_experts`] writes by default.
pub fn default_dir(gguf: &Path) -> PathBuf {
    let mut name = OsString::from(gguf.as_os_str());
    name.push(".experts");
    PathBuf::from(name)
}

/// One MoE layer's two banks in the GGUF.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LayerBanks {
    layer: usize,
    gate_up_offset: u64,
    down_offset: u64,
}

/// The layout the GGUF implies — what `layout.json` must say about it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Layout {
    gguf_bytes: u64,
    n_expert: usize,
    gate_up_len: usize,
    gate_up_dtype: String,
    down_len: usize,
    down_dtype: String,
    layers: Vec<LayerBanks>,
    split: bool,
}

impl Layout {
    fn down_off(&self) -> usize {
        self.gate_up_len.next_multiple_of(PAGE)
    }

    fn stride(&self) -> usize {
        (self.down_off() + self.down_len).next_multiple_of(PAGE)
    }

    fn pack_offset(&self, li: usize) -> u64 {
        (li * self.n_expert * self.stride()) as u64
    }

    fn pack_bytes(&self) -> u64 {
        self.pack_offset(self.layers.len())
    }

    /// Read off the GGUF's tensor index. Refuses a shard set (the pack records ONE file's size and
    /// offsets), split `ffn_gate_exps`/`ffn_up_exps` banks, and layers whose banks differ in size or
    /// type (one stride serves every layer).
    fn of(gguf: &Gguf) -> Result<Self> {
        let shards = gguf.shard_handles();
        ensure!(
            shards.len() == 1,
            "the expert pack supports single-file GGUFs; this model is a set of {} shards",
            shards.len()
        );
        let gguf_bytes = shards[0].stamp.len;

        let tensors = gguf.tensors();
        if let Some(t) = tensors.iter().find(|t| {
            t.name.ends_with(".ffn_gate_exps.weight") || t.name.ends_with(".ffn_up_exps.weight")
        }) {
            bail!(
                "this model stores its experts as separate gate and up banks ('{}'); the expert \
                 pack supports only the fused ffn_gate_up_exps bank",
                t.name
            );
        }
        let mut layers: Vec<usize> = tensors
            .iter()
            .filter_map(|t| {
                t.name
                    .strip_prefix("blk.")?
                    .strip_suffix(".ffn_gate_up_exps.weight")?
                    .parse()
                    .ok()
            })
            .collect();
        layers.sort_unstable();
        ensure!(
            !layers.is_empty(),
            "no blk.N.ffn_gate_up_exps.weight tensor: not a MoE model with fused expert banks"
        );

        let info = |name: &str| {
            tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("tensor not found: '{name}'"))
        };
        let mut layout: Option<Layout> = None;
        let mut banks = Vec::with_capacity(layers.len());
        for &l in &layers {
            let gu = info(&format!("blk.{l}.ffn_gate_up_exps.weight"))?;
            let dn = info(&format!("blk.{l}.ffn_down_exps.weight"))?;
            let n_expert = *gu.shape.last().context("gate_up bank has no dimensions")?;
            ensure!(
                dn.shape.last() == Some(&n_expert),
                "layer {l}: ffn_down_exps has shape {:?} but ffn_gate_up_exps has {n_expert} experts",
                dn.shape
            );
            for t in [gu, dn] {
                ensure!(
                    n_expert > 0 && t.nbytes % n_expert == 0,
                    "'{}': {} bytes do not split into {n_expert} equal expert slices",
                    t.name,
                    t.nbytes
                );
            }
            let this = Layout {
                gguf_bytes,
                n_expert,
                gate_up_len: gu.nbytes / n_expert,
                gate_up_dtype: format!("{:?}", gu.dtype),
                down_len: dn.nbytes / n_expert,
                down_dtype: format!("{:?}", dn.dtype),
                layers: Vec::new(),
                split: false,
            };
            match &layout {
                None => layout = Some(this),
                Some(first) => ensure!(
                    *first == this,
                    "layer {l}: expert banks {this:?} differ from the first MoE layer's {first:?}; \
                     the expert pack needs every layer alike"
                ),
            }
            banks.push(LayerBanks {
                layer: l,
                gate_up_offset: gguf.tensor_file_range(&gu.name)?.0,
                down_offset: gguf.tensor_file_range(&dn.name)?.0,
            });
        }
        let mut layout = layout.expect("at least one MoE layer");
        if let Some(arch) = gguf.metadata().str("general.architecture") {
            if let Some(n) = gguf.metadata().u64(&format!("{arch}.expert_count")) {
                ensure!(
                    n as usize == layout.n_expert,
                    "{arch}.expert_count is {n} but the expert banks hold {}",
                    layout.n_expert
                );
            }
        }
        layout.layers = banks;
        Ok(layout)
    }

    /// [`Self::of`], written split when `split` — refused unless both banks are Q4_0.
    fn of_split(gguf: &Gguf, split: bool) -> Result<Self> {
        let mut layout = Self::of(gguf)?;
        if split {
            ensure!(
                layout.gate_up_dtype == "Q4_0" && layout.down_dtype == "Q4_0",
                "a split expert pack needs Q4_0 expert banks; this model's are {} and {}",
                layout.gate_up_dtype,
                layout.down_dtype
            );
            layout.split = true;
        }
        Ok(layout)
    }

    fn to_json(&self) -> Value {
        let mut v = self.to_json_verbatim();
        // Only a split pack names the field, so a pack written before it existed still matches.
        if self.split {
            v["split"] = json!(true);
        }
        v
    }

    fn to_json_verbatim(&self) -> Value {
        json!({
            "version": LAYOUT_VERSION,
            "gguf_bytes": self.gguf_bytes,
            "n_expert": self.n_expert,
            "stride": self.stride(),
            "gate_up": {"offset": 0, "len": self.gate_up_len, "dtype": self.gate_up_dtype},
            "down": {"offset": self.down_off(), "len": self.down_len, "dtype": self.down_dtype},
            "layers": self.layers.iter().enumerate().map(|(li, b)| json!({
                "layer": b.layer,
                "gate_up_gguf_offset": b.gate_up_offset,
                "down_gguf_offset": b.down_offset,
                "pack_offset": self.pack_offset(li),
            })).collect::<Vec<_>>(),
            "complete": true,
        })
    }
}

/// Every place `found` differs from `expected`, as `path: found X, expected Y`.
fn json_diffs(path: &str, found: &Value, expected: &Value, out: &mut Vec<String>) {
    match (found, expected) {
        (Value::Object(f), Value::Object(e)) => {
            for (k, ev) in e {
                let p = format!("{path}.{k}");
                match f.get(k) {
                    Some(fv) => json_diffs(&p, fv, ev, out),
                    None => out.push(format!("{p}: missing, expected {ev}")),
                }
            }
        }
        (Value::Array(f), Value::Array(e)) if f.len() == e.len() => {
            for (i, (fv, ev)) in f.iter().zip(e).enumerate() {
                json_diffs(&format!("{path}[{i}]"), fv, ev, out);
            }
        }
        (Value::Array(f), Value::Array(e)) => {
            out.push(format!("{path}: {} entries, expected {}", f.len(), e.len()))
        }
        _ if found != expected => out.push(format!("{path}: found {found}, expected {expected}")),
        _ => {}
    }
}

/// Open the pack in `dir` for `gguf`, checking `layout.json` against the GGUF field by field
/// (file size, expert count, per-expert lengths and types, every layer's bank offsets and pack
/// offset, `complete`) and `experts.bin`'s size. Any difference is an error naming it.
pub fn open(dir: &Path, gguf: &Gguf) -> Result<ExpertPack> {
    let layout_path = dir.join(LAYOUT_FILE);
    let text = fs::read_to_string(&layout_path)
        .with_context(|| format!("reading {}", layout_path.display()))?;
    let found: Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing {}", layout_path.display()))?;
    let split = found.get("split").and_then(Value::as_bool).unwrap_or(false);
    let expected = Layout::of_split(gguf, split)?;
    let mut diffs = Vec::new();
    json_diffs("layout", &found, &expected.to_json(), &mut diffs);
    ensure!(
        diffs.is_empty(),
        "expert pack {} does not match this GGUF: {}",
        dir.display(),
        diffs.join("; ")
    );

    let path = dir.join(EXPERTS_FILE);
    let size = fs::metadata(&path)
        .with_context(|| format!("reading {}", path.display()))?
        .len();
    ensure!(
        size == expected.pack_bytes(),
        "{} is {size} bytes, expected {} ({} layers x {} experts x {} bytes)",
        path.display(),
        expected.pack_bytes(),
        expected.layers.len(),
        expected.n_expert,
        expected.stride()
    );
    Ok(ExpertPack {
        path,
        n_expert: expected.n_expert,
        stride: expected.stride(),
        gate_up_off: 0,
        gate_up_len: expected.gate_up_len,
        down_off: expected.down_off(),
        down_len: expected.down_len,
        layer_offsets: expected
            .layers
            .iter()
            .enumerate()
            .map(|(li, b)| (b.layer, expected.pack_offset(li)))
            .collect(),
        split,
    })
}

/// Copy `len` bytes at `offset` of `src` to `dst`, at most [`COPY_CHUNK`] at a time.
fn copy_range(
    src: &mut File,
    offset: u64,
    len: usize,
    dst: &mut impl Write,
    buf: &mut [u8],
) -> Result<()> {
    src.seek(SeekFrom::Start(offset))?;
    let mut left = len;
    while left > 0 {
        let n = left.min(buf.len());
        src.read_exact(&mut buf[..n])?;
        dst.write_all(&buf[..n])?;
        left -= n;
    }
    Ok(())
}

/// [`copy_range`], or with `split` the slice read whole and written split ([`split_q4_0`]);
/// `scratch` holds the split copy.
fn write_slice(
    src: &mut File,
    offset: u64,
    len: usize,
    dst: &mut impl Write,
    buf: &mut [u8],
    split: Option<&mut Vec<u8>>,
) -> Result<()> {
    let Some(scratch) = split else {
        return copy_range(src, offset, len, dst, buf);
    };
    ensure!(
        len % Q4_0_BLOCK == 0 && len <= buf.len(),
        "a split slice must be whole Q4_0 blocks of at most {} bytes, got {len}",
        buf.len()
    );
    src.seek(SeekFrom::Start(offset))?;
    src.read_exact(&mut buf[..len])?;
    scratch.resize(len, 0);
    split_q4_0(&buf[..len], scratch);
    dst.write_all(scratch)?;
    Ok(())
}

/// Write every MoE layer's expert blobs (see the module doc) from the GGUF `src` to `out`, in
/// pack order. `progress(done, total)` is called after each MoE layer.
fn write_blobs(
    src: &mut File,
    layout: &Layout,
    out: &mut impl Write,
    progress: &mut impl FnMut(usize, usize),
) -> Result<()> {
    let mut buf = vec![0u8; COPY_CHUNK];
    let zeros = [0u8; PAGE];
    let (g, dn, d, stride) = (
        layout.gate_up_len,
        layout.down_len,
        layout.down_off(),
        layout.stride(),
    );
    let total = layout.layers.len();
    let mut scratch = Vec::new();
    for (li, banks) in layout.layers.iter().enumerate() {
        for e in 0..layout.n_expert {
            write_slice(
                src,
                banks.gate_up_offset + (e * g) as u64,
                g,
                out,
                &mut buf,
                layout.split.then_some(&mut scratch),
            )
            .with_context(|| format!("layer {} expert {e}: copying gate_up", banks.layer))?;
            out.write_all(&zeros[..d - g])?;
            write_slice(
                src,
                banks.down_offset + (e * dn) as u64,
                dn,
                out,
                &mut buf,
                layout.split.then_some(&mut scratch),
            )
            .with_context(|| format!("layer {} expert {e}: copying down", banks.layer))?;
            out.write_all(&zeros[..stride - d - dn])?;
        }
        progress(li + 1, total);
    }
    Ok(())
}

/// Write the expert pack of the GGUF at `gguf_path` into `out_dir`. The pack is built in
/// `<out_dir>.partial/` (a leftover one from an interrupted run is replaced) and renamed to
/// `out_dir` only once `experts.bin` is written and synced and `layout.json`, written last, is
/// synced too. Refuses an existing `out_dir` unless `force`. `split` writes a split pack (Q4_0
/// banks only; see the module doc). `progress(done, total)` is called after each MoE layer.
pub fn pack_experts(
    gguf_path: &Path,
    out_dir: &Path,
    force: bool,
    split: bool,
    mut progress: impl FnMut(usize, usize),
) -> Result<()> {
    ensure!(
        force || !out_dir.exists(),
        "{} already exists (pass force to replace it)",
        out_dir.display()
    );
    let gguf = Gguf::open(gguf_path).with_context(|| format!("opening {}", gguf_path.display()))?;
    let layout = Layout::of_split(&gguf, split)?;
    let mut src = gguf.shard_handles()[0]
        .file
        .try_clone()
        .context("duplicating the GGUF's descriptor")?;

    let mut partial = OsString::from(out_dir.as_os_str());
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    if partial.exists() {
        fs::remove_dir_all(&partial)
            .with_context(|| format!("removing the leftover {}", partial.display()))?;
    }
    fs::create_dir_all(&partial).with_context(|| format!("creating {}", partial.display()))?;

    let bin_path = partial.join(EXPERTS_FILE);
    let bin =
        File::create(&bin_path).with_context(|| format!("creating {}", bin_path.display()))?;
    let mut out = BufWriter::new(bin);
    write_blobs(&mut src, &layout, &mut out, &mut progress)?;
    let bin = out.into_inner().map_err(|e| e.into_error())?;
    bin.sync_all()?;
    let written = bin.metadata()?.len();
    ensure!(
        written == layout.pack_bytes(),
        "wrote {written} bytes to {}, expected {}",
        bin_path.display(),
        layout.pack_bytes()
    );
    drop(bin);

    let layout_path = partial.join(LAYOUT_FILE);
    let mut lf = File::create(&layout_path)?;
    lf.write_all(serde_json::to_string_pretty(&layout.to_json())?.as_bytes())?;
    lf.sync_all()?;
    drop(lf);

    if force && out_dir.exists() {
        fs::remove_dir_all(out_dir).with_context(|| format!("removing {}", out_dir.display()))?;
    }
    fs::rename(&partial, out_dir)
        .with_context(|| format!("renaming {} to {}", partial.display(), out_dir.display()))?;
    Ok(())
}

// ─── single-file model ──────────────────────────────────────────────────────────────────────────
//
// A single-file model is one GGUF holding the model's own tensors and, after them, its expert pack:
// the routed experts are stored ONCE, in pack order, instead of in the GGUF's banks AND in a pack
// beside it. Its header is the source's, with two keys added (the pack's `layout.json` and the
// file offset where the blobs start), and every MoE layer's `ffn_gate_up_exps` / `ffn_down_exps`
// entry pointing into that layer's run of blobs: the gate_up entry at the run's start, the down
// entry at the first blob's down slice. Those entries keep their names, shapes and types — the
// loader still sizes the model from them — but their bytes are the pack's, not the bank's, so only
// the MoE pager reading the embedded pack may use them; every other reader refuses the file.

/// GGUF key of a single-file model ([`pack_single`]): its pack's `layout.json`, as text.
pub const EMBEDDED_LAYOUT_KEY: &str = "infr.expert_pack.layout";
/// GGUF key of a single-file model ([`pack_single`]): the file offset of its first expert blob.
pub const EMBEDDED_OFFSET_KEY: &str = "infr.expert_pack.offset";
const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// How deep [`HeaderScan::skip_value`] follows nested metadata arrays.
const MAX_ARRAY_DEPTH: usize = 8;

/// Whether `gguf` is a single-file model ([`pack_single`]), whose routed experts exist only in its
/// embedded pack.
pub fn has_embedded_pack(gguf: &Gguf) -> bool {
    gguf.metadata().u64(EMBEDDED_OFFSET_KEY).is_some()
}

/// The error every reader other than the MoE pager gives for a single-file model.
pub fn embedded_pack_refusal(gguf: &Gguf) -> Result<()> {
    ensure!(
        !has_embedded_pack(gguf),
        "this is a single-file model (`infr pack-experts --single`): its routed experts exist \
         only in its embedded expert pack, which only the Vulkan MoE pager reads — run it on the \
         GPU with the experts paged (`--set paging.cache=<size>`)"
    );
    Ok(())
}

/// One tensor entry of a GGUF header, as written.
struct RawTensor {
    name: String,
    /// `n_dims`, the dims and the type tag, verbatim.
    shape_and_type: Vec<u8>,
}

/// The parts of a GGUF header [`pack_single`] copies: the version, the metadata pairs as bytes and
/// the tensor entries.
struct RawHeader {
    version: u32,
    kv_count: u64,
    kv_bytes: Vec<u8>,
    tensors: Vec<RawTensor>,
}

/// A cursor over a GGUF header's bytes.
struct HeaderScan<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> HeaderScan<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .context("GGUF header ends early")?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn string(&mut self) -> Result<&'a [u8]> {
        let n = usize::try_from(self.u64()?)?;
        self.take(n)
    }

    /// Bytes of one value of fixed-size type `t`, or `None` for a string or an array.
    fn fixed_size(t: u32) -> Result<Option<usize>> {
        Ok(match t {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            GGUF_TYPE_STRING | GGUF_TYPE_ARRAY => None,
            _ => bail!("GGUF header: unknown metadata type {t}"),
        })
    }

    fn skip_value(&mut self, t: u32, depth: usize) -> Result<()> {
        if let Some(n) = Self::fixed_size(t)? {
            self.take(n)?;
        } else if t == GGUF_TYPE_STRING {
            self.string()?;
        } else {
            ensure!(depth < MAX_ARRAY_DEPTH, "GGUF header: metadata arrays nest too deep");
            let elem = self.u32()?;
            let count = usize::try_from(self.u64()?)?;
            match Self::fixed_size(elem)? {
                Some(n) => {
                    self.take(n.checked_mul(count).context("GGUF header: array too large")?)?;
                }
                None => {
                    for _ in 0..count {
                        self.skip_value(elem, depth + 1)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn header(buf: &'a [u8]) -> Result<RawHeader> {
        let mut r = HeaderScan { buf, pos: 0 };
        ensure!(r.u32()? == GGUF_MAGIC, "not a GGUF file");
        let version = r.u32()?;
        ensure!(
            version == 2 || version == 3,
            "unsupported GGUF version {version}"
        );
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        let kv_start = r.pos;
        for _ in 0..kv_count {
            r.string()?;
            let t = r.u32()?;
            r.skip_value(t, 0)?;
        }
        let kv_bytes = buf[kv_start..r.pos].to_vec();
        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = String::from_utf8(r.string()?.to_vec())?;
            let start = r.pos;
            let n_dims = r.u32()? as usize;
            r.take(n_dims.checked_mul(8).context("GGUF header: too many dims")?)?;
            r.u32()?;
            let shape_and_type = buf[start..r.pos].to_vec();
            r.u64()?; // the source offset; the single file sets its own
            tensors.push(RawTensor {
                name,
                shape_and_type,
            });
        }
        Ok(RawHeader {
            version,
            kv_count,
            kv_bytes,
            tensors,
        })
    }
}

fn push_gguf_string(h: &mut Vec<u8>, s: &[u8]) {
    h.extend_from_slice(&(s.len() as u64).to_le_bytes());
    h.extend_from_slice(s);
}

/// The single-file header: `raw`'s metadata plus the two embedded-pack keys, and its tensor entries
/// at `offsets` (data-region offsets, in `raw.tensors` order).
fn single_header(raw: &RawHeader, layout_json: &str, pack_start: u64, offsets: &[u64]) -> Vec<u8> {
    let mut h = Vec::with_capacity(raw.kv_bytes.len() + layout_json.len() + 64 * offsets.len());
    h.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    h.extend_from_slice(&raw.version.to_le_bytes());
    h.extend_from_slice(&(raw.tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&(raw.kv_count + 2).to_le_bytes());
    h.extend_from_slice(&raw.kv_bytes);
    push_gguf_string(&mut h, EMBEDDED_LAYOUT_KEY.as_bytes());
    h.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
    push_gguf_string(&mut h, layout_json.as_bytes());
    push_gguf_string(&mut h, EMBEDDED_OFFSET_KEY.as_bytes());
    h.extend_from_slice(&GGUF_TYPE_UINT64.to_le_bytes());
    h.extend_from_slice(&pack_start.to_le_bytes());
    for (t, off) in raw.tensors.iter().zip(offsets) {
        push_gguf_string(&mut h, t.name.as_bytes());
        h.extend_from_slice(&t.shape_and_type);
        h.extend_from_slice(&off.to_le_bytes());
    }
    h
}

fn write_zeros(out: &mut impl Write, mut n: u64) -> Result<()> {
    let zeros = [0u8; PAGE];
    while n > 0 {
        let k = n.min(PAGE as u64) as usize;
        out.write_all(&zeros[..k])?;
        n -= k as u64;
    }
    Ok(())
}

/// Write the single-file model of the GGUF at `gguf_path` to `out` (see the section doc above):
/// the model's tensors other than the routed expert banks, then its expert pack, each expert
/// stored once. Built in `<out>.partial` and renamed once written and synced. Refuses an existing
/// `out` unless `force`. `split` and `progress` as in [`pack_experts`].
pub fn pack_single(
    gguf_path: &Path,
    out: &Path,
    force: bool,
    split: bool,
    mut progress: impl FnMut(usize, usize),
) -> Result<()> {
    ensure!(
        force || !out.exists(),
        "{} already exists (pass force to replace it)",
        out.display()
    );
    let gguf = Gguf::open(gguf_path).with_context(|| format!("opening {}", gguf_path.display()))?;
    ensure!(
        !has_embedded_pack(&gguf),
        "{} is already a single-file model",
        gguf_path.display()
    );
    let layout = Layout::of_split(&gguf, split)?;
    let alignment = gguf
        .metadata()
        .u64("general.alignment")
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
    ensure!(
        alignment <= PAGE as u64,
        "general.alignment {alignment} is above the {PAGE}-byte page the pack is aligned to"
    );
    let mut src = gguf.shard_handles()[0]
        .file
        .try_clone()
        .context("duplicating the GGUF's descriptor")?;

    // Every tensor's file range, and where the header ends (the first tensor's bytes).
    let ranges: Vec<(u64, usize)> = gguf
        .tensors()
        .iter()
        .map(|t| gguf.tensor_file_range(&t.name))
        .collect::<std::result::Result<_, _>>()?;
    let header_end = ranges.iter().map(|r| r.0).min().context("the model has no tensors")?;
    let mut header_bytes = vec![0u8; usize::try_from(header_end)?];
    src.seek(SeekFrom::Start(0))?;
    src.read_exact(&mut header_bytes)?;
    let raw = HeaderScan::header(&header_bytes)?;
    ensure!(
        raw.tensors.len() == ranges.len(),
        "the header lists {} tensors, the model {}",
        raw.tensors.len(),
        ranges.len()
    );
    let range_of = |name: &str| -> Result<(u64, usize)> {
        let i = gguf
            .tensors()
            .iter()
            .position(|t| t.name == name)
            .with_context(|| format!("tensor not found: '{name}'"))?;
        Ok(ranges[i])
    };
    // Which pack run (MoE layer index) and slice an expert bank entry points at.
    let bank_of = |name: &str| -> Option<(usize, bool)> {
        layout.layers.iter().enumerate().find_map(|(li, b)| {
            if name == format!("blk.{}.ffn_gate_up_exps.weight", b.layer) {
                Some((li, false))
            } else if name == format!("blk.{}.ffn_down_exps.weight", b.layer) {
                Some((li, true))
            } else {
                None
            }
        })
    };

    // Data-region offsets of the copied tensors, back to back on the alignment.
    let mut offsets = vec![0u64; raw.tensors.len()];
    let mut copied: Vec<(usize, u64, usize)> = Vec::new(); // (entry, source offset, bytes)
    let mut end = 0u64;
    for (i, t) in raw.tensors.iter().enumerate() {
        if bank_of(&t.name).is_some() {
            continue;
        }
        let (src_off, len) = range_of(&t.name)?;
        end = end.next_multiple_of(alignment);
        offsets[i] = end;
        copied.push((i, src_off, len));
        end += len as u64;
    }
    let layout_json = serde_json::to_string(&layout.to_json())?;
    // The header's length does not depend on the offsets it carries, so size it once.
    let header_len = single_header(&raw, &layout_json, 0, &offsets).len() as u64;
    let data_start = header_len.next_multiple_of(alignment);
    let pack_start = (data_start + end).next_multiple_of(PAGE as u64);
    for (i, t) in raw.tensors.iter().enumerate() {
        if let Some((li, down)) = bank_of(&t.name) {
            let slice = if down { layout.down_off() as u64 } else { 0 };
            offsets[i] = pack_start - data_start + layout.pack_offset(li) + slice;
        }
    }
    let header = single_header(&raw, &layout_json, pack_start, &offsets);
    ensure!(header.len() as u64 == header_len, "the header changed size");

    let mut partial = OsString::from(out.as_os_str());
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let file =
        File::create(&partial).with_context(|| format!("creating {}", partial.display()))?;
    let mut w = BufWriter::new(file);
    w.write_all(&header)?;
    let mut pos = header_len;
    let mut buf = vec![0u8; COPY_CHUNK];
    for &(i, src_off, len) in &copied {
        let at = data_start + offsets[i];
        write_zeros(&mut w, at - pos)?;
        copy_range(&mut src, src_off, len, &mut w, &mut buf)
            .with_context(|| format!("copying '{}'", raw.tensors[i].name))?;
        pos = at + len as u64;
    }
    write_zeros(&mut w, pack_start - pos)?;
    write_blobs(&mut src, &layout, &mut w, &mut progress)?;
    let file = w.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;
    let written = file.metadata()?.len();
    ensure!(
        written == pack_start + layout.pack_bytes(),
        "wrote {written} bytes to {}, expected {}",
        partial.display(),
        pack_start + layout.pack_bytes()
    );
    drop(file);
    fs::rename(&partial, out)
        .with_context(|| format!("renaming {} to {}", partial.display(), out.display()))?;
    Ok(())
}

/// Open the expert pack a single-file model ([`pack_single`]) carries, checking its recorded
/// layout against the model's expert banks (counts, per-expert lengths and types, the layers and
/// their runs) and that every bank entry points where [`pack_single`] puts it, inside a pack that
/// ends the file.
pub fn open_embedded(gguf: &Gguf) -> Result<ExpertPack> {
    let md = gguf.metadata();
    let base = md
        .u64(EMBEDDED_OFFSET_KEY)
        .context("not a single-file model")?;
    let text = md
        .str(EMBEDDED_LAYOUT_KEY)
        .with_context(|| format!("single-file model without {EMBEDDED_LAYOUT_KEY}"))?;
    let found: Value = serde_json::from_str(text).context("parsing the embedded layout")?;
    let split = found.get("split").and_then(Value::as_bool).unwrap_or(false);
    let expected = Layout::of_split(gguf, split)?;
    let want = expected.to_json();
    let mut diffs = Vec::new();
    for key in ["version", "n_expert", "stride", "gate_up", "down", "complete", "split"] {
        json_diffs(&format!("layout.{key}"), &found[key], &want[key], &mut diffs);
    }
    let layers = |v: &Value| -> Vec<(Value, Value)> {
        v["layers"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|l| (l["layer"].clone(), l["pack_offset"].clone()))
                    .collect()
            })
            .unwrap_or_default()
    };
    if layers(&found) != layers(&want) {
        diffs.push("layout.layers: the MoE layers or their pack offsets differ".into());
    }
    ensure!(
        diffs.is_empty(),
        "the embedded expert pack does not match this model: {}",
        diffs.join("; ")
    );
    let shards = gguf.shard_handles();
    let file_len = shards[0].stamp.len;
    ensure!(
        base.is_multiple_of(PAGE as u64) && base + expected.pack_bytes() == file_len,
        "the embedded expert pack at {base} ({} bytes) does not end this {file_len}-byte file on \
         a page boundary",
        expected.pack_bytes()
    );
    for (li, b) in expected.layers.iter().enumerate() {
        let run = base + expected.pack_offset(li);
        ensure!(
            b.gate_up_offset == run && b.down_offset == run + expected.down_off() as u64,
            "layer {}: the expert bank entries do not point at the embedded pack",
            b.layer
        );
    }
    Ok(ExpertPack {
        path: shards[0].path.to_path_buf(),
        n_expert: expected.n_expert,
        stride: expected.stride(),
        gate_up_off: 0,
        gate_up_len: expected.gate_up_len,
        down_off: expected.down_off(),
        down_len: expected.down_len,
        layer_offsets: expected
            .layers
            .iter()
            .enumerate()
            .map(|(li, b)| (b.layer, base + expected.pack_offset(li)))
            .collect(),
        split,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::DType;
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

    const N_EXPERT: usize = 4;

    /// MoE layers 0 and 2 (layer 1 has no experts): a Q8_0 gate_up bank of 544 bytes per expert
    /// and an F32 down bank of 512, so both sections need padding.
    fn moe_model() -> SyntheticModel {
        let mut tensors = vec![TensorSpec::new(
            "blk.1.ffn_up.weight",
            vec![8, 8],
            Fill::Rand(1.0),
        )];
        for l in [0, 2] {
            tensors.push(TensorSpec::new(
                format!("blk.{l}.ffn_gate_up_exps.weight"),
                vec![64, 8, N_EXPERT],
                Fill::Quant(DType::Q8_0),
            ));
            tensors.push(TensorSpec::new(
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![8, 16, N_EXPERT],
                Fill::Rand(1.0),
            ));
        }
        SyntheticModel {
            meta: vec![
                ("general.architecture".into(), Meta::Str("testmoe".into())),
                ("testmoe.expert_count".into(), Meta::U32(N_EXPERT as u32)),
            ],
            tensors,
        }
    }

    /// A fresh directory path under the temp dir, not yet created.
    fn scratch(tag: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("infr-expert-pack-{tag}-{}-{n}", std::process::id()))
    }

    #[test]
    fn expert_pack_blobs_match_gguf_slices() {
        let model = TempGguf::write("expert-pack", &moe_model());
        let out = scratch("roundtrip");
        let mut seen = Vec::new();
        pack_experts(model.path(), &out, false, false, |d, t| seen.push((d, t))).unwrap();
        assert_eq!(seen, vec![(1, 2), (2, 2)]);
        assert!(!PathBuf::from(format!("{}.partial", out.display())).exists());

        let gguf = Gguf::open(model.path()).unwrap();
        let pack = open(&out, &gguf).unwrap();
        assert_eq!(pack.n_expert, N_EXPERT);
        assert_eq!((pack.gate_up_off, pack.gate_up_len), (0, 544));
        assert_eq!((pack.down_off, pack.down_len), (4096, 512));
        assert_eq!(pack.stride, 8192);
        assert_eq!(
            pack.layer_offsets,
            vec![(0, 0), (2, (N_EXPERT * 8192) as u64)]
        );

        let bin = fs::read(&pack.path).unwrap();
        for &(l, base) in &pack.layer_offsets {
            let gu = gguf
                .tensor_bytes(&format!("blk.{l}.ffn_gate_up_exps.weight"))
                .unwrap();
            let dn = gguf
                .tensor_bytes(&format!("blk.{l}.ffn_down_exps.weight"))
                .unwrap();
            for e in 0..N_EXPERT {
                let blob = &bin[base as usize + e * pack.stride..][..pack.stride];
                let (g, d) = (pack.gate_up_len, pack.down_len);
                assert_eq!(
                    &blob[..g],
                    &gu[e * g..][..g],
                    "layer {l} expert {e} gate_up"
                );
                assert_eq!(
                    &blob[pack.down_off..][..d],
                    &dn[e * d..][..d],
                    "layer {l} expert {e} down"
                );
                assert!(blob[g..pack.down_off].iter().all(|&b| b == 0));
                assert!(blob[pack.down_off + d..].iter().all(|&b| b == 0));
            }
        }

        // An existing pack is refused without force and replaced with it.
        assert!(pack_experts(model.path(), &out, false, false, |_, _| {}).is_err());
        pack_experts(model.path(), &out, true, false, |_, _| {}).unwrap();
        assert_eq!(open(&out, &gguf).unwrap(), pack);
        fs::remove_dir_all(&out).unwrap();
    }

    /// The single-file model holds the source's other tensors and metadata unchanged and, at the
    /// offset it records, exactly the blobs a pack directory holds.
    #[test]
    fn single_file_holds_the_model_and_its_pack_once() {
        let model = TempGguf::write("expert-pack-single", &moe_model());
        let dir = scratch("single-dir");
        pack_experts(model.path(), &dir, false, false, |_, _| {}).unwrap();
        let single = scratch("single.gguf");
        pack_single(model.path(), &single, false, false, |_, _| {}).unwrap();

        let src = Gguf::open(model.path()).unwrap();
        let one = Gguf::open(&single).unwrap();
        let pack = open_embedded(&one).unwrap();
        let beside = open(&dir, &src).unwrap();
        let base = one.metadata().u64(EMBEDDED_OFFSET_KEY).unwrap();
        assert_eq!(pack.layer_offsets[0].1, base);
        assert_eq!(
            ExpertPack {
                path: beside.path.clone(),
                layer_offsets: beside.layer_offsets.clone(),
                ..pack.clone()
            },
            beside
        );
        let file = fs::read(&single).unwrap();
        assert_eq!(&file[base as usize..], fs::read(&beside.path).unwrap());

        for t in src.tensors() {
            if t.name.contains("_exps.weight") {
                continue;
            }
            assert_eq!(
                &one.tensor_bytes(&t.name).unwrap()[..],
                &src.tensor_bytes(&t.name).unwrap()[..],
                "{}",
                t.name
            );
        }
        assert_eq!(
            one.metadata().str("general.architecture"),
            src.metadata().str("general.architecture")
        );
        // Only the MoE pager may read it, and it is not packed twice.
        assert!(embedded_pack_refusal(&one).is_err());
        assert!(pack_single(&single, &scratch("again.gguf"), false, false, |_, _| {}).is_err());
        fs::remove_dir_all(&dir).unwrap();
        fs::remove_file(&single).unwrap();
    }

    /// A Q4_0 model (gate_up [64 in, 8 rows], down [16 in, 64 rows]) for the split pack.
    fn q4_0_moe_model() -> SyntheticModel {
        let mut tensors = Vec::new();
        for l in [0, 1] {
            tensors.push(TensorSpec::new(
                format!("blk.{l}.ffn_gate_up_exps.weight"),
                vec![64, 8, N_EXPERT],
                Fill::Quant(DType::Q4_0),
            ));
            tensors.push(TensorSpec::new(
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![32, 64, N_EXPERT],
                Fill::Quant(DType::Q4_0),
            ));
        }
        SyntheticModel {
            meta: vec![
                ("general.architecture".into(), Meta::Str("testmoe".into())),
                ("testmoe.expert_count".into(), Meta::U32(N_EXPERT as u32)),
            ],
            tensors,
        }
    }

    #[test]
    fn split_expert_pack_holds_quants_then_scales() {
        let model = TempGguf::write("expert-pack-q4", &q4_0_moe_model());
        let out = scratch("split-q4");
        pack_experts(model.path(), &out, false, true, |_, _| {}).unwrap();
        let gguf = Gguf::open(model.path()).unwrap();
        let pack = open(&out, &gguf).unwrap();
        assert!(pack.split);
        let bin = fs::read(&pack.path).unwrap();
        for &(l, base) in &pack.layer_offsets {
            for (name, off, len) in [
                ("ffn_gate_up_exps", pack.gate_up_off, pack.gate_up_len),
                ("ffn_down_exps", pack.down_off, pack.down_len),
            ] {
                let bank = gguf.tensor_bytes(&format!("blk.{l}.{name}.weight")).unwrap();
                for e in 0..N_EXPERT {
                    let src = &bank[e * len..][..len];
                    let got = &bin[base as usize + e * pack.stride + off..][..len];
                    let n = len / Q4_0_BLOCK;
                    for i in 0..n {
                        let block = &src[i * Q4_0_BLOCK..][..Q4_0_BLOCK];
                        assert_eq!(&got[i * 16..][..16], &block[2..], "{name} l{l} e{e} quants {i}");
                        assert_eq!(&got[n * 16 + i * 2..][..2], &block[..2], "{name} l{l} e{e} scale {i}");
                    }
                }
            }
        }
        fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn split_expert_pack_refuses_non_q4_0_banks() {
        let model = TempGguf::write("expert-pack-q8", &moe_model());
        let out = scratch("split-q8");
        let err = format!(
            "{:#}",
            pack_experts(model.path(), &out, false, true, |_, _| {}).unwrap_err()
        );
        assert!(err.contains("Q4_0"), "{err}");
        assert!(!out.exists());
    }

    /// Rewrite one top-level number of `layout.json` and expect `open` to name it.
    fn rejects_edited(key: &str, edit: impl Fn(u64) -> u64) {
        let model = TempGguf::write("expert-pack-bad", &moe_model());
        let out = scratch(key);
        pack_experts(model.path(), &out, false, false, |_, _| {}).unwrap();
        let lp = out.join(LAYOUT_FILE);
        let mut v: Value = serde_json::from_str(&fs::read_to_string(&lp).unwrap()).unwrap();
        let old = v[key].as_u64().unwrap();
        v[key] = json!(edit(old));
        fs::write(&lp, v.to_string()).unwrap();
        let gguf = Gguf::open(model.path()).unwrap();
        let err = format!("{:#}", open(&out, &gguf).unwrap_err());
        assert!(err.contains(&format!("layout.{key}")), "{err}");
        fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn expert_pack_open_rejects_wrong_gguf_bytes() {
        rejects_edited("gguf_bytes", |n| n + 1);
    }

    #[test]
    fn expert_pack_open_rejects_wrong_stride() {
        rejects_edited("stride", |n| n + 4096);
    }

    #[test]
    fn expert_pack_open_rejects_truncated_experts_bin() {
        let model = TempGguf::write("expert-pack-trunc", &moe_model());
        let out = scratch("trunc");
        pack_experts(model.path(), &out, false, false, |_, _| {}).unwrap();
        let bin = out.join(EXPERTS_FILE);
        let f = fs::OpenOptions::new().write(true).open(&bin).unwrap();
        f.set_len(f.metadata().unwrap().len() - 1).unwrap();
        let gguf = Gguf::open(model.path()).unwrap();
        let err = format!("{:#}", open(&out, &gguf).unwrap_err());
        assert!(err.contains("experts.bin"), "{err}");
        fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn expert_pack_refuses_split_gate_and_up_banks() {
        let mut m = moe_model();
        m.tensors.push(TensorSpec::new(
            "blk.3.ffn_gate_exps.weight",
            vec![8, 8, N_EXPERT],
            Fill::Rand(1.0),
        ));
        let model = TempGguf::write("expert-pack-split", &m);
        let out = scratch("split");
        let err = format!(
            "{:#}",
            pack_experts(model.path(), &out, false, false, |_, _| {}).unwrap_err()
        );
        assert!(err.contains("ffn_gate_exps"), "{err}");
        assert!(!out.exists());
    }
}
