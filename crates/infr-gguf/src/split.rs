//! A `gguf-split` shard set: find its shards, check each one's place and assemble the model.

use crate::{Error, Gguf, Result, ShardFile, ShardParts};
use infr_core::{
    gguf_split::{parse_shard, shard_set},
    loader::{Metadata, TensorInfo},
};
use std::{collections::BTreeMap, path::Path, sync::Arc};

/// The `gguf-split` metadata keys (llama.cpp `LLM_KV_SPLIT_*`), written on EVERY shard of a split
/// model. `split.no` is ZERO-based while the filename's `-NNNNN-` field is one-based; the two must
/// agree, which is one of the checks [`Gguf::open`] makes.
pub const KEY_SPLIT_NO: &str = "split.no";
pub const KEY_SPLIT_COUNT: &str = "split.count";
pub const KEY_SPLIT_TENSORS_COUNT: &str = "split.tensors.count";

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Gguf {
    /// Follow the opened shard's `split.count` to the rest of the set, then assemble the model.
    pub(super) fn open_split(opened: ShardParts, count: u64) -> Result<Self> {
        let parts = Self::shard_parts(opened, count)?;
        // Written by `gguf-split` on every shard; read from the FIRST, which is the shard whose
        // metadata this model is loaded with. Its absence leaves nothing to check the assembled
        // index against, which for a format that always carries it means the file is not what it
        // says it is.
        let first = parts.first().expect("`shard_set` names at least one shard");
        let expect = first.metadata.u64(KEY_SPLIT_TENSORS_COUNT).ok_or_else(|| {
            Error::malformed(format!(
                "GGUF: the file declares {KEY_SPLIT_COUNT} = {count} but carries no \
                     {KEY_SPLIT_TENSORS_COUNT}, so the assembled tensor index cannot be checked \
                     for completeness"
            ))
            .at(&first.path)
        })?;
        Self::assemble(parts, Some(expect))
    }

    /// Every shard of the set `opened` belongs to, parsed and placed, in shard order.
    ///
    /// `opened` is the shard the CALLER named, which need not be the first: a later shard carries
    /// no model metadata at all (no architecture, no hyperparameters — `gguf-split` copies the KV
    /// store into shard 1 and writes only the `split.*` keys into the rest), so loading one
    /// on its own could never produce a runnable model. The set is therefore re-rooted at shard 1,
    /// which the filename convention names without needing anything else from the user, and
    /// `infr run <any shard>` loads the whole model. The shard already mapped is placed at its own
    /// index rather than mapped a second time.
    pub(super) fn shard_parts(opened: ShardParts, count: u64) -> Result<Vec<ShardParts>> {
        let (names, dir, opened_idx) = {
            let bad = |what: String| Error::malformed(what).at(&opened.path);
            let fname = opened
                .path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    bad(format!(
                        "GGUF: the file declares {KEY_SPLIT_COUNT} = {count}, but its filename \
                         is not usable text, so the other shards cannot be named"
                    ))
                })?;
            // The filename is what BOUNDS the set: `parse_shard` refuses a field wider than
            // `gguf-split` writes, so a hostile `split.count` cannot make us enumerate (or open)
            // more files than a five-digit total allows.
            let Some(shard) = parse_shard(fname) else {
                return Err(bad(format!(
                    "GGUF: the file declares {KEY_SPLIT_COUNT} = {count}, but its name is not a \
                     `<base>-NNNNN-of-MMMMM.gguf` shard name, so the rest of the set cannot be \
                     found — rename the shards to the `gguf-split` convention"
                )));
            };
            if u64::from(shard.total) != count {
                return Err(bad(format!(
                    "GGUF: the file is named as one of {} shards but declares \
                     {KEY_SPLIT_COUNT} = {count} — the file's name and its metadata disagree \
                     about how many shards this model has",
                    shard.total
                )));
            }
            // The index is 1-based, so `0` is not a position at all (and would underflow the
            // conversion below), and a shard numbered past the total is not in the set it names.
            if shard.index < 1 || u64::from(shard.index) > count {
                return Err(bad(format!(
                    "GGUF: the file is numbered {} of {count} — a shard's index runs from 1 to the \
                     total, so this file is not a member of the set its own name describes",
                    shard.index
                )));
            }
            (
                shard_set(fname),
                opened
                    .path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf(),
                shard.index as usize - 1,
            )
        };
        // `shard.index` is 1-based and `split.no` is 0-based; this is the check that they agree for
        // the shard we were handed, and it is what makes `opened_idx` trustworthy as a position.
        let opened = Self::place_shard(opened, opened_idx, count)?;

        let mut opened = Some(opened);
        let mut parts = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let part = match opened.take_if(|_| i == opened_idx) {
                Some(p) => p,
                None => {
                    let path = dir.join(name);
                    let p =
                        Self::map_and_parse(&path).map_err(|e| e.in_shard(i + 1, count, &path))?;
                    Self::place_shard(p, i, count)?
                }
            };
            parts.push(part);
        }
        Ok(parts)
    }

    /// Check a parsed shard's position, then drop the metadata of a later one.
    ///
    /// The model is loaded with shard 1's metadata, and a later shard's is read for its position
    /// alone. Dropping it here, before the next shard is parsed, keeps the metadata held at once
    /// from growing with the number of shards.
    fn place_shard(mut parts: ShardParts, index0: usize, count: u64) -> Result<ShardParts> {
        Self::check_shard_position(&parts, index0, count)?;
        if index0 > 0 {
            parts.metadata = Metadata::default();
        }
        Ok(parts)
    }

    /// Check one shard's `split.no` / `split.count` against the position its FILENAME claims.
    ///
    /// Both numbers are how the set is stitched together, so a disagreement means these files are
    /// not the set they say they are — a renamed file, a mixed-up download, one shard from a
    /// different quantisation — and every tensor in the offending shard would be read from the
    /// wrong file. `index0` is the ZERO-based position, matching `split.no`.
    fn check_shard_position(parts: &ShardParts, index0: usize, count: u64) -> Result<()> {
        let bad = |what: String| Error::malformed(what).at(&parts.path);
        let Some(no) = parts.metadata.u64(KEY_SPLIT_NO) else {
            return Err(bad(format!(
                "GGUF: the file is named as shard {} of {count} but carries no {KEY_SPLIT_NO} — it \
                 is not part of a `gguf-split` set",
                index0 + 1
            )));
        };
        if no != index0 as u64 {
            return Err(bad(format!(
                "GGUF: the file is named as shard {} of {count} but declares {KEY_SPLIT_NO} = {no} \
                 (shard {}) — its name and its metadata disagree about which shard it is",
                index0 + 1,
                u128::from(no) + 1
            )));
        }
        let Some(declared) = parts.metadata.u64(KEY_SPLIT_COUNT) else {
            return Err(bad(format!(
                "GGUF: the file is named as shard {} of {count} but carries no {KEY_SPLIT_COUNT}",
                index0 + 1
            )));
        };
        if declared != count {
            return Err(bad(format!(
                "GGUF: the file declares {KEY_SPLIT_COUNT} = {declared} but the rest of the set \
                 declares {count} — these files are not one model"
            )));
        }
        Ok(())
    }

    /// Place mapped shards end to end into one model: shard 1's metadata, every shard's tensors in
    /// order, and each tensor's offset rewritten into the set's concatenated address space.
    ///
    /// `expect_tensors` is `split.tensors.count` for a shard set, `None` for a single file (which
    /// has nothing to compare against — its header's own `tensor_count` already drove the parse).
    pub(super) fn assemble(parts: Vec<ShardParts>, expect_tensors: Option<u64>) -> Result<Self> {
        let mut shards: Vec<ShardFile> = Vec::with_capacity(parts.len());
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut metadata: Option<Metadata> = None;
        let mut file_base: u64 = 0;

        for part in parts {
            let ShardParts {
                mmap,
                file,
                stamp,
                metadata: md,
                tensors: mut ts,
                data_region_start,
                path,
            } = part;
            // Rewrite each tensor's shard-local data-region offset into the SET's concatenated
            // address space ONCE, here. That single number then locates the tensor completely —
            // `resolve` finds the owning shard from it — so there is no second per-tensor table
            // that could drift out of step with the tensor list it describes.
            let this_base = file_base;
            let data_base = this_base
                .checked_add(data_region_start as u64)
                .ok_or_else(|| {
                    Error::malformed("GGUF: shard set is larger than u64 bytes".into())
                })?;
            for t in ts.iter_mut() {
                t.offset = data_base.checked_add(t.offset).ok_or_else(|| {
                    Error::malformed(format!("tensor '{}' offset overflows u64", t.name))
                })?;
            }
            file_base = this_base.checked_add(mmap.len() as u64).ok_or_else(|| {
                Error::malformed("GGUF: shard set is larger than u64 bytes".into())
            })?;
            tensors.append(&mut ts);
            // The model's metadata is the first shard's.
            metadata.get_or_insert(md);
            shards.push(ShardFile {
                mmap: Arc::new(mmap),
                file,
                stamp,
                path,
                file_base: this_base,
            });
        }

        // Duplicate tensor names are malformed input and must not be silently accepted.
        // `resolve` looks a tensor up with a linear `find`, so with two entries sharing a
        // name the FIRST always wins and the second is unreachable — different offsets,
        // different shapes, possibly a different dtype, and nothing anywhere reports that
        // half the file was ignored. Rejecting at load is the only place the ambiguity is
        // visible; afterwards every consumer just gets a plausible-looking answer. One
        // `HashSet` pass over the (few thousand, at most) names costs nothing measurable.
        // Across a shard set it also catches the same tensor arriving from two shards.
        {
            let mut seen: std::collections::HashSet<&str> =
                std::collections::HashSet::with_capacity(tensors.len());
            for t in &tensors {
                if !seen.insert(t.name.as_str()) {
                    return Err(Error::malformed(format!(
                        "GGUF: duplicate tensor name '{}' — the file declares it more than \
                         once, so which entry a lookup resolves to is ambiguous",
                        t.name
                    )));
                }
            }
        }

        if let Some(expect) = expect_tensors {
            if tensors.len() as u64 != expect {
                return Err(Error::malformed(format!(
                    "GGUF: the {} shards hold {} tensors between them but the model declares \
                     {KEY_SPLIT_TENSORS_COUNT} = {expect} — the set is incomplete or mismatched",
                    shards.len(),
                    tensors.len()
                )));
            }
        }

        Ok(Self {
            shards,
            metadata: metadata.expect("a model is assembled from at least one shard"),
            tensors,
            built: Vec::new(),
            exl3: BTreeMap::new(),
            hf_dir: None,
        })
    }
}
