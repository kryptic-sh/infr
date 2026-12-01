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
                &mut src,
                banks.gate_up_offset + (e * g) as u64,
                g,
                &mut out,
                &mut buf,
                layout.split.then_some(&mut scratch),
            )
            .with_context(|| format!("layer {} expert {e}: copying gate_up", banks.layer))?;
            out.write_all(&zeros[..d - g])?;
            write_slice(
                &mut src,
                banks.down_offset + (e * dn) as u64,
                dn,
                &mut out,
                &mut buf,
                layout.split.then_some(&mut scratch),
            )
            .with_context(|| format!("layer {} expert {e}: copying down", banks.layer))?;
            out.write_all(&zeros[..stride - d - dn])?;
        }
        progress(li + 1, total);
    }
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
