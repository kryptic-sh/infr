//! The key lines that name a model's weights: a hash of its shards and side files.
use super::hex;
use anyhow::{Context, Result};
use infr_gguf::Gguf;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::File;
use std::path::Path;

/// The key lines of `g`'s weights: one per shard of its file (its index, length and a SHA-256
/// over its bytes), and for a Hugging Face directory the lines of the side files beside the
/// shards ([`side_file_lines`]). A GGUF's key is its shards' lines alone.
pub(super) fn weights_lines(g: &Gguf) -> Result<String> {
    let mut out = String::new();
    for (i, shard) in g.shard_handles().iter().enumerate() {
        let len = shard.stamp.len;
        let digest =
            hash_file(shard.file, len).with_context(|| format!("read {}", shard.path.display()))?;
        let _ = writeln!(out, "shard {i} {len} {}", hex(&digest));
    }
    if let Some(dir) = g.hf_dir() {
        out.push_str(&side_file_lines(dir)?);
    }
    Ok(out)
}

/// One key line per file of the model directory `dir` that decides what the model computes or how
/// its text becomes tokens ([`infr_gguf::hf_layout::IDENTITY_FILES`], and the named chat
/// templates beside the template file): its name, length and SHA-256, or `absent`. The weights
/// alone do not name a model: the same shards under another `config.json` (a rope or norm
/// setting, the head count) or another tokenizer compute other logits from the same bytes.
pub(super) fn side_file_lines(dir: &Path) -> Result<String> {
    use infr_gguf::hf_layout::{IDENTITY_FILES, NAMED_TEMPLATES_DIR};
    let mut names: Vec<String> = IDENTITY_FILES.iter().map(|n| n.to_string()).collect();
    if let Ok(entries) = std::fs::read_dir(dir.join(NAMED_TEMPLATES_DIR)) {
        let mut named: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_file())
            .map(|e| format!("{NAMED_TEMPLATES_DIR}/{}", e.file_name().to_string_lossy()))
            .collect();
        named.sort();
        names.extend(named);
    }
    let mut out = String::new();
    for name in names {
        let path = dir.join(&name);
        match std::fs::read(&path) {
            Ok(bytes) => {
                let digest = hex(&Sha256::digest(&bytes));
                let _ = writeln!(out, "side {name} {} {digest}", bytes.len());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let _ = writeln!(out, "side {name} absent");
            }
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        }
    }
    Ok(out)
}

/// The bytes a chunk of [`hash_file`] covers.
const HASH_CHUNK: u64 = 16 << 20;

/// SHA-256 over the length and the SHA-256 of each [`HASH_CHUNK`] of `file`'s first `len`
/// bytes, the chunks hashed in parallel.
pub(super) fn hash_file(file: &File, len: u64) -> std::io::Result<[u8; 32]> {
    use rayon::prelude::*;
    let chunks = len.div_ceil(HASH_CHUNK);
    let digests: Vec<[u8; 32]> = (0..chunks)
        .into_par_iter()
        .map_init(Vec::new, |buf, i| {
            let off = i * HASH_CHUNK;
            buf.resize((len - off).min(HASH_CHUNK) as usize, 0);
            infr_plat::fileio::read_exact_at(file, buf, off)?;
            Ok(Sha256::digest(&buf[..]).into())
        })
        .collect::<std::io::Result<_>>()?;
    let mut h = Sha256::new();
    h.update(len.to_le_bytes());
    for d in digests {
        h.update(d);
    }
    Ok(h.finalize().into())
}
