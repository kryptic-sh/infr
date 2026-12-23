//! Prism ML's `prism.hadamard` weight contract, which Bonsai 2 files depend on.
//!
//! A folded weight is stored as `W_f = W·D·H`: the original weight `W` with a ±1 sign diagonal `D`
//! and a block-diagonal normalized Sylvester-Walsh-Hadamard matrix `H` folded into its input
//! side. `H·H = I` and `D·D = I`, so `W·x = W_f·(H·(D·x))`: the graph applies the signs, then the
//! transform, to the input of every folded weight. A version-2 file also stores `token_embd` in
//! that latent basis (`z = H·D·e`), restores each looked-up row with the inverse `e = D·(H·z)`,
//! and ties the output head to the latent table, whose input is then transformed like any other
//! folded weight's.
//!
//! The reference is the Prism fork of llama.cpp: `llama_model_base::load_hparams_hadamard` and
//! `load_tensors_hadamard` (`src/llama-model.cpp`) parse and check the metadata and build the
//! matrices, and `llm_graph_context::build_hadamard_input` / `build_embd_rows`
//! (`src/llama-graph.cpp`) apply them. Every refusal there is a refusal here, plus the ones infr
//! adds for what its graph does not wire.
//!
//! The graph applies the signs and `H` in one [`Op::Hadamard`], the unnormalized ±1 transform's
//! butterfly, with the `1/√block` scale folded into the sign vector:
//! `H·(D·x) = H±·((D/√block)·x)`. The reference multiplies by the dense `block × block` matrix
//! instead (`llama_mul_mat_hadamard`); the two differ in rounding only, and the op's tests hold
//! it to that dense product.

use anyhow::{anyhow, bail, ensure, Result};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::TensorId;
use infr_core::{MetaValue, Metadata, WeightSource};
use infr_gguf::Gguf;
use std::collections::{BTreeMap, BTreeSet};

/// `prism.hadamard.transform`'s one supported value.
const TRANSFORM: &str = "normalized-sylvester-walsh-hadamard";
/// `prism.hadamard.axis`'s one supported value.
const AXIS: &str = "input-last-dimension";

/// Where in a layer a folded weight reads its input. Weights that read the same activation are
/// one site: the graph transforms that activation once, so their folding must agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// The mixer's input projections: `attn_q`, `attn_k`, `attn_v`, `attn_qkv`, `attn_gate`.
    MixerIn = 0,
    /// The mixer's output projection: `attn_output`, or a DeltaNet layer's `ssm_out`.
    MixerOut = 1,
    /// The FFN's input projections: `ffn_gate`, `ffn_up`.
    FfnIn = 2,
    /// The FFN's output projection: `ffn_down`.
    FfnDown = 3,
}

/// The site of a per-layer weight kind infr's `qwen35` graph transforms the input of, or `None`
/// for one it does not (the reference folds more kinds: routed and shared experts, the MTP draft
/// head; infr refuses those).
fn site_of(kind: &str) -> Option<Site> {
    Some(match kind {
        "attn_q" | "attn_k" | "attn_v" | "attn_qkv" | "attn_gate" => Site::MixerIn,
        "attn_output" | "ssm_out" => Site::MixerOut,
        "ffn_gate" | "ffn_up" => Site::FfnIn,
        "ffn_down" => Site::FfnDown,
        _ => return None,
    })
}

/// `blk.<layer>.<kind>.weight` split into its layer and kind.
fn layer_weight(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, rest) = rest.split_once('.')?;
    Some((layer.parse().ok()?, rest.strip_suffix(".weight")?))
}

/// The value-head permutation `prism.hadamard.gdn_v_grouped` asks for on `ssm_out`'s input: the
/// gated delta net produces its value heads tiled (`[hd, nk, rep]`, `rep` the value heads per key
/// head, the head dimension innermost), the fold used them grouped (`[hd, rep, nk]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GdnPerm {
    pub hd: usize,
    pub nk: usize,
    pub rep: usize,
}

/// The metadata key `prism.hadamard.{k}`.
fn key(k: &str) -> String {
    format!("prism.hadamard.{k}")
}

/// `prism.hadamard.{k}` as a string the file must carry.
fn req_str<'a>(md: &'a Metadata, k: &str) -> Result<&'a str> {
    md.str(&key(k))
        .ok_or_else(|| anyhow!("prism.hadamard.{k} is missing or not a string"))
}

/// The contract's `tied_output`, checked against its version and the output head, or `None` when
/// the file has no `prism.hadamard.version`.
fn tied_output_of(g: &Gguf) -> Result<Option<bool>> {
    let md = g.metadata();
    let tied_output = match md.get(&key("tied_output")) {
        None => false,
        Some(MetaValue::Bool(b)) => *b,
        Some(v) => bail!("prism.hadamard.tied_output is not a bool: {v:?}"),
    };
    let Some(version) = md.get(&key("version")) else {
        // The reference reads `tied_output` alone too, and then requires version 2.
        ensure!(
            !tied_output,
            "prism.hadamard.tied_output requires version 2"
        );
        return Ok(None);
    };
    let version = version
        .as_u64()
        .ok_or_else(|| anyhow!("prism.hadamard.version is not an integer: {version:?}"))?;
    ensure!(
        version == 1 || version == 2,
        "unsupported prism.hadamard.version: {version}"
    );
    ensure!(
        (version == 2) == tied_output,
        "prism.hadamard version 2 requires tied_output=true; version 1 forbids it"
    );
    let has_output = g.tensors().iter().any(|t| t.name == "output.weight");
    ensure!(
        !(tied_output && has_output),
        "prism.hadamard.tied_output requires output.weight to be absent"
    );
    Ok(Some(tied_output))
}

/// The block size, with the transform and axis the file names checked to be the supported ones.
fn transform_block(md: &Metadata) -> Result<usize> {
    let block = md
        .u64(&key("block_size"))
        .ok_or_else(|| anyhow!("prism.hadamard.block_size is missing or not an integer"))?;
    ensure!(
        block != 0 && block.is_power_of_two() && block <= u64::from(u32::MAX),
        "invalid prism.hadamard.block_size: {block}"
    );
    // infr-only: the transform op holds a whole block in a workgroup's shared memory.
    let max = infr_core::graph::HADAMARD_MAX_BLOCK;
    ensure!(
        block <= u64::from(max),
        "unsupported prism.hadamard.block_size {block}: infr's transform takes blocks of at \
         most {max}"
    );
    let block = block as usize;
    let transform = req_str(md, "transform")?;
    ensure!(
        transform == TRANSFORM,
        "unsupported prism.hadamard.transform: {transform}"
    );
    let axis = req_str(md, "axis")?;
    ensure!(axis == AXIS, "unsupported prism.hadamard.axis: {axis}");
    Ok(block)
}

/// The sign vector per input width that `sign_mode` asks for, already scaled by `1/√block`;
/// `None` for `identity`.
fn sign_vectors(
    md: &Metadata,
    sign_mode: &str,
    block: usize,
) -> Result<Option<BTreeMap<usize, Vec<f32>>>> {
    let ints = |k: &str| -> Result<Vec<i64>> {
        md.get(&key(k))
            .and_then(MetaValue::as_arr)
            .ok_or_else(|| anyhow!("prism.hadamard.{k} is missing or not an array"))?
            .iter()
            .map(|v| match v {
                MetaValue::I64(x) => Ok(*x),
                MetaValue::U64(x) => i64::try_from(*x)
                    .map_err(|_| anyhow!("prism.hadamard.{k} holds {x}, out of range")),
                _ => bail!("prism.hadamard.{k} holds a non-integer: {v:?}"),
            })
            .collect()
    };
    let scale = 1.0 / (block as f32).sqrt();
    Ok(match sign_mode {
        "identity" => None,
        "explicit" => {
            let widths = ints("sign_widths")?;
            let values = ints("sign_values")?;
            // Explicit mode with no widths would act as identity and change the model.
            ensure!(
                !widths.is_empty(),
                "prism.hadamard.sign_mode is explicit but sign_widths is empty"
            );
            let mut table = BTreeMap::new();
            let mut off = 0usize;
            for &w in &widths {
                let ok = w > 0
                    && (w as u64).is_multiple_of(block as u64)
                    && off + w as usize <= values.len();
                ensure!(ok, "invalid prism.hadamard sign width: {w}");
                let w = w as usize;
                let vec = values[off..off + w]
                    .iter()
                    .map(|&v| match v {
                        1 => Ok(scale),
                        -1 => Ok(-scale),
                        _ => bail!("prism.hadamard sign values must be +/-1"),
                    })
                    .collect::<Result<Vec<f32>>>()?;
                ensure!(
                    table.insert(w, vec).is_none(),
                    "duplicate prism.hadamard sign width: {w}"
                );
                off += w;
            }
            ensure!(
                off == values.len(),
                "prism.hadamard.sign_values length mismatch"
            );
            Some(table)
        }
        other => bail!("unsupported prism.hadamard.sign_mode: {other}"),
    })
}

/// The input width of the tensor `name`, checked against the block and the sign table.
fn input_width(
    g: &Gguf,
    name: &str,
    block: usize,
    signs: Option<&BTreeMap<usize, Vec<f32>>>,
) -> Result<usize> {
    let t = g
        .tensors()
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| anyhow!("prism.hadamard weight not found: {name}"))?;
    let Some(&width) = t.shape.first() else {
        bail!("prism.hadamard weight {name} has no dimensions");
    };
    ensure!(
        width.is_multiple_of(block),
        "prism.hadamard block size {block} does not divide input dimension {width} for \
         {name}"
    );
    if let Some(signs) = signs {
        ensure!(
            signs.contains_key(&width),
            "prism.hadamard has no sign vector for width {width} ({name})"
        );
    }
    Ok(width)
}

/// Which [`Site`]s of each layer are folded, whether the output head is, and the input widths
/// of the folded weights.
type FoldedWeights = (Vec<[bool; 4]>, bool, BTreeSet<usize>);

/// Read `weight_names` into [`FoldedWeights`], refusing a name infr's graph does not transform
/// the input of, and a site that lists only some of the weights reading its activation.
fn folded_weights(
    g: &Gguf,
    weight_names: &[String],
    n_layer: usize,
    block: usize,
    signs: Option<&BTreeMap<usize, Vec<f32>>>,
) -> Result<FoldedWeights> {
    let mut sites = vec![[false; 4]; n_layer];
    let mut site_names: Vec<[Vec<&str>; 4]> = vec![Default::default(); n_layer];
    let mut head = false;
    let mut widths = BTreeSet::new();
    let mut seen = BTreeSet::new();
    for name in weight_names {
        ensure!(
            seen.insert(name.as_str()),
            "duplicate prism.hadamard weight: {name}"
        );
        if name == "output.weight" {
            head = true;
        } else {
            let site = layer_weight(name).and_then(|(l, kind)| Some((l, site_of(kind)?)));
            let Some((layer, site)) = site.filter(|&(l, _)| l < n_layer) else {
                bail!(
                    "prism.hadamard: weight '{name}' is not on a matmul path infr transforms \
                     the input of"
                );
            };
            sites[layer][site as usize] = true;
            site_names[layer][site as usize].push(name);
        }
        widths.insert(input_width(g, name, block, signs)?);
    }
    // One transformed activation feeds every weight at a site, so a weight there that is not
    // folded would read the wrong basis.
    for (layer, names) in site_names.iter().enumerate() {
        for site in [Site::MixerIn, Site::MixerOut, Site::FfnIn, Site::FfnDown] {
            if !sites[layer][site as usize] {
                continue;
            }
            for t in g.tensors() {
                let same_site = layer_weight(&t.name)
                    .is_some_and(|(l, kind)| l == layer && site_of(kind) == Some(site));
                ensure!(
                    !same_site || names[site as usize].contains(&t.name.as_str()),
                    "prism.hadamard folds some but not all of the weights that read one \
                     activation: {} is not listed",
                    t.name
                );
            }
        }
    }
    Ok((sites, head, widths))
}

/// The permutation `gdn_v_grouped` asks for, `None` when no `ssm_out` is folded or the value
/// heads are already in grouped order. The tuple is the DeltaNet value width and value and key
/// head counts, as [`PrismHadamard::from_gguf`] takes them.
fn gdn_v_perm(
    sites: &[[bool; 4]],
    (d_inner, n_v, n_k): (usize, usize, usize),
) -> Result<Option<GdnPerm>> {
    if !sites.iter().any(|s| s[Site::MixerOut as usize]) {
        return Ok(None);
    }
    ensure!(
        n_k > 0 && n_v > 0 && n_v.is_multiple_of(n_k) && d_inner.is_multiple_of(n_v),
        "prism.hadamard: bad GDN head geometry for ssm_out ({n_v} value heads, {n_k} key \
         heads, {d_inner} wide)"
    );
    let perm = GdnPerm {
        hd: d_inner / n_v,
        nk: n_k,
        rep: n_v / n_k,
    };
    Ok((perm.rep > 1).then_some(perm))
}

/// A parsed and checked `prism.hadamard` contract (see the module doc).
#[derive(Clone, Debug)]
pub struct PrismHadamard {
    /// `prism.hadamard.block_size`: the transform's block, a power of two.
    pub(crate) block: usize,
    /// Per layer, which [`Site`]s read a transformed input.
    sites: Vec<[bool; 4]>,
    /// The output head reads a transformed input (a folded `output.weight`, or a tied latent one).
    pub(crate) head: bool,
    /// `token_embd` stores latent rows: each looked-up row takes the inverse transform.
    pub(crate) latent_embd: bool,
    /// The sign vector per input width; `None` for `sign_mode = identity`.
    signs: Option<BTreeMap<usize, Vec<f32>>>,
    /// Every input width the graph transforms, ascending: the scaled sign vectors are uploaded,
    /// and declared, in this order.
    widths: Vec<usize>,
    /// `Some` when `gdn_v_grouped` is set and the permutation is not the identity.
    pub(crate) gdn_perm: Option<GdnPerm>,
}

impl PrismHadamard {
    /// Parse and check `g`'s `prism.hadamard.*` metadata, or `None` when the file has no
    /// `prism.hadamard.version`. `arch` is the file's architecture; `d_inner`, `n_v` and `n_k` its
    /// DeltaNet value width and value and key head counts (zero for an arch without one).
    pub(crate) fn from_gguf(
        g: &Gguf,
        arch: &str,
        n_layer: usize,
        n_embd: usize,
        delta: (usize, usize, usize),
    ) -> Result<Option<Self>> {
        let md = g.metadata();
        let Some(tied_output) = tied_output_of(g)? else {
            return Ok(None);
        };
        let block = transform_block(md)?;
        let sign_mode = req_str(md, "sign_mode")?;
        let strs = |k: &str, required: bool| -> Result<Vec<String>> {
            match md.get(&key(k)) {
                None if !required => Ok(Vec::new()),
                None => bail!("prism.hadamard.{k} is missing"),
                Some(v) => v
                    .as_arr()
                    .ok_or_else(|| anyhow!("prism.hadamard.{k} is not an array"))?
                    .iter()
                    .map(|s| {
                        s.as_str()
                            .map(str::to_string)
                            .ok_or_else(|| anyhow!("prism.hadamard.{k} holds a non-string"))
                    })
                    .collect(),
            }
        };
        let weight_names = strs("weight_names", true)?;
        ensure!(
            !weight_names.is_empty(),
            "prism.hadamard.weight_names is empty"
        );
        let signs = sign_vectors(md, sign_mode, block)?;
        let gdn_v_grouped = match md.get(&key("gdn_v_grouped")) {
            None => false,
            Some(MetaValue::Bool(b)) => *b,
            Some(v) => bail!("prism.hadamard.gdn_v_grouped is not a bool: {v:?}"),
        };
        // The reference allows more archs; infr has wired and verified the transform on `qwen35`'s
        // graph alone, so any other is refused rather than run with weights it does not unfold.
        ensure!(
            arch == crate::arch::QWEN35,
            "prism.hadamard: arch '{arch}' is not wired for the activation transform in infr \
             (only {} is)",
            crate::arch::QWEN35
        );

        let (sites, mut head, mut widths) =
            folded_weights(g, &weight_names, n_layer, block, signs.as_ref())?;

        let inverse = strs("inverse_weight_names", false)?;
        let mut latent_embd = false;
        for name in &inverse {
            // The graph applies the inverse only after the token-embedding lookup.
            ensure!(
                name == "token_embd.weight",
                "prism.hadamard: weight '{name}' is not a verified inverse-after-lookup table"
            );
            ensure!(
                !weight_names.contains(name) && !latent_embd,
                "duplicate prism.hadamard inverse weight: {name}"
            );
            latent_embd = true;
            widths.insert(input_width(g, name, block, signs.as_ref())?);
        }
        let tensor = |name: &str| g.tensors().iter().find(|t| t.name == name);
        if tied_output {
            ensure!(
                latent_embd,
                "prism.hadamard.tied_output requires a latent token embedding"
            );
            head = true;
        } else {
            ensure!(
                !(latent_embd && tensor("output.weight").is_none()),
                "a tied Hadamard output requires version 2 and tied_output=true"
            );
        }
        if latent_embd {
            ensure!(
                tensor("token_embd.weight").is_some_and(|t| t.shape.first() == Some(&n_embd)),
                "prism.hadamard: token_embd.weight is not {n_embd} wide"
            );
        }

        let gdn_perm = if gdn_v_grouped {
            gdn_v_perm(&sites, delta)?
        } else {
            None
        };

        Ok(Some(Self {
            block,
            sites,
            head,
            latent_embd,
            signs,
            widths: widths.into_iter().collect(),
            gdn_perm,
        }))
    }

    /// Whether `layer`'s `site` reads a transformed input.
    pub(crate) fn folded(&self, layer: usize, site: Site) -> bool {
        self.sites.get(layer).is_some_and(|s| s[site as usize])
    }

    /// Every input width the graph transforms, ascending: the upload and declaration order of the
    /// sign vectors.
    pub(crate) fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// The vector the graph multiplies a `width`-wide input by before the ±1 transform: the signs
    /// times `1/√block` (all `1/√block` in identity sign mode).
    pub(crate) fn scaled_signs(&self, width: usize) -> Vec<f32> {
        let scale = 1.0 / (self.block as f32).sqrt();
        match &self.signs {
            Some(table) => table[&width].clone(),
            None => vec![scale; width],
        }
    }
}

/// One graph's handles for the transform: the scaled sign vectors (weights), and the scratch
/// activation a forward transform writes.
#[derive(Clone, Debug)]
pub(crate) struct HadamardOps {
    pub block: usize,
    /// The scaled sign vector per input width, in [`PrismHadamard::widths`] order.
    pub signs: Vec<(usize, TensorId)>,
    /// [`PrismHadamard::latent_embd`]: the prologue inverts the looked-up rows.
    pub latent_embd: bool,
    /// [`PrismHadamard::head`]: the output head reads a transformed input.
    pub head: bool,
    /// Holds a forward transform's result.
    pub out: TensorId,
}

impl HadamardOps {
    fn signs(&self, width: usize) -> TensorId {
        self.signs
            .iter()
            .find(|&&(w, _)| w == width)
            .unwrap_or_else(|| panic!("prism.hadamard declared no sign vector for width {width}"))
            .1
    }

    /// The one op of a transform of `rows` rows of `width` from `x` into `dst`.
    fn push(
        &self,
        g: &mut Graph,
        x: TensorId,
        dst: TensorId,
        rows: usize,
        width: usize,
        inverse: bool,
    ) {
        g.push(Op::Hadamard {
            x,
            signs: self.signs(width),
            dst,
            rows: rows as u32,
            n: width as u32,
            block: self.block as u32,
            inverse,
        });
    }

    /// The transformed input `H·(D·x)` of a folded weight reading `rows` rows of `width`, in
    /// [`Self::out`], which it returns.
    pub(crate) fn forward(
        &self,
        g: &mut Graph,
        x: TensorId,
        rows: usize,
        width: usize,
    ) -> TensorId {
        self.push(g, x, self.out, rows, width, false);
        self.out
    }

    /// [`Self::forward`] of `x` with its value heads first moved from tiled to grouped order
    /// (`prism.hadamard.gdn_v_grouped`, see [`GdnPerm`]).
    pub(crate) fn forward_grouped(
        &self,
        g: &mut Graph,
        x: TensorId,
        rows: usize,
        width: usize,
        perm: GdnPerm,
    ) -> TensorId {
        let GdnPerm { hd, nk, rep } = perm;
        for k in 0..nk {
            for r in 0..rep {
                g.push(Op::CopyStrided {
                    src: x,
                    src_off: ((r * nk + k) * hd) as u32,
                    src_stride: width as u32,
                    dst: self.out,
                    dst_off: ((k * rep + r) * hd) as u32,
                    dst_stride: width as u32,
                    rows: rows as u32,
                    n: hd as u32,
                });
            }
        }
        self.forward(g, self.out, rows, width)
    }

    /// The inverse `D·(H·x)` of `rows` latent rows of `width`, into `dst` (which may be `x`).
    pub(crate) fn inverse(
        &self,
        g: &mut Graph,
        x: TensorId,
        dst: TensorId,
        rows: usize,
        width: usize,
    ) {
        self.push(g, x, dst, rows, width, true);
    }
}

/// The unnormalized Sylvester-Walsh-Hadamard matrix of order `n`, row-major: entry `(r, c)` is
/// `-1` when `r & c` has odd parity, else `1` (symmetric). The dense matrix the reference
/// multiplies by, which the tests hold the butterfly to.
#[cfg(test)]
pub(crate) fn sylvester_pm1(n: usize) -> Vec<f32> {
    (0..n * n)
        .map(|i| {
            if ((i / n) & (i % n)).count_ones() % 2 == 1 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

/// The normalized fast Walsh-Hadamard transform of every `block`-wide block of `x`, in place: the
/// butterfly form of multiplying each block by [`sylvester_pm1`]`(block) / √block`. What the tests
/// fold weights with, written apart from the backends' `Op::Hadamard` kernels.
#[cfg(test)]
pub(crate) fn fwht_blocks(x: &mut [f32], block: usize) {
    assert!(block.is_power_of_two() && x.len().is_multiple_of(block));
    let scale = 1.0 / (block as f32).sqrt();
    for b in x.chunks_exact_mut(block) {
        let mut len = 1;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let (a, c) = (b[j], b[j + len]);
                    b[j] = a + c;
                    b[j + len] = a - c;
                }
            }
            len *= 2;
        }
        for v in b {
            *v *= scale;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The dense product of each `block`-wide block of `x` with `H± / √block`.
    fn dense(x: &[f32], block: usize) -> Vec<f32> {
        let h = sylvester_pm1(block);
        let s = 1.0 / (block as f32).sqrt();
        x.chunks_exact(block)
            .flat_map(|b| {
                (0..block)
                    .map(|r| (0..block).map(|c| h[r * block + c] * b[c]).sum::<f32>() * s)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0)
            .collect()
    }

    /// The butterfly equals the dense block product, block by block, on every small order.
    #[test]
    fn the_fast_transform_matches_the_dense_matrix() {
        for block in [1, 2, 4, 8, 16, 64] {
            let x = values(3 * block);
            let mut fast = x.clone();
            fwht_blocks(&mut fast, block);
            for (a, b) in fast.iter().zip(dense(&x, block)) {
                assert!((a - b).abs() < 1e-5, "block {block}: {a} vs {b}");
            }
        }
    }

    /// The order-4 matrix is the textbook Sylvester one, so the parity rule is not merely
    /// self-consistent with the butterfly.
    #[test]
    fn the_order_4_matrix_is_sylvester_s() {
        #[rustfmt::skip]
        let want = [
            1.0,  1.0,  1.0,  1.0,
            1.0, -1.0,  1.0, -1.0,
            1.0,  1.0, -1.0, -1.0,
            1.0, -1.0, -1.0,  1.0,
        ];
        assert_eq!(sylvester_pm1(4), want);
    }

    /// The normalized transform is its own inverse, and with signs `e = D·H·(H·D·e)`.
    #[test]
    fn the_transform_with_signs_inverts() {
        let block = 16;
        let e = values(2 * block);
        let d: Vec<f32> = (0..e.len())
            .map(|i| if i * 7 % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let mut z: Vec<f32> = e.iter().zip(&d).map(|(a, s)| a * s).collect();
        fwht_blocks(&mut z, block);
        let mut back = z.clone();
        fwht_blocks(&mut back, block);
        for ((b, s), want) in back.iter().zip(&d).zip(&e) {
            assert!((b * s - want).abs() < 1e-5);
        }
    }

    /// A tensor may declare no dimension at all, which is no input width to fold.
    #[test]
    fn a_folded_weight_with_no_dimensions_is_refused() {
        use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};
        let meta = [
            ("version", Meta::U32(1)),
            ("block_size", Meta::U32(2)),
            ("transform", Meta::Str(TRANSFORM.into())),
            ("axis", Meta::Str(AXIS.into())),
            ("sign_mode", Meta::Str("identity".into())),
            (
                "weight_names",
                Meta::StrArr(vec!["blk.0.attn_q.weight".into()]),
            ),
        ];
        let model = SyntheticModel {
            meta: meta.map(|(k, v)| (key(k), v)).into(),
            tensors: vec![TensorSpec::new(
                "blk.0.attn_q.weight",
                Vec::new(),
                Fill::Exact(vec![1.0]),
            )],
        };
        let tmp = TempGguf::write("hadamard-no-dims", &model);
        let g = Gguf::open(tmp.path()).expect("open GGUF fixture");
        let why = PrismHadamard::from_gguf(&g, crate::arch::QWEN35, 1, 2, (0, 0, 0))
            .expect_err("no dimensions")
            .to_string();
        assert!(why.contains("has no dimensions"), "{why}");
    }
}
