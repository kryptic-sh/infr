//! The sealed file a cached artifact is stored in: its header, key and checksum, and the durable
//! write.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic per-process sequence for save temp files (`<path>.tmp.<pid>.<seq>`). Two threads
/// saving concurrently (a `serve` compiling different kernels) must never write+rename the SAME
/// temp path, or one's write/fsync races the other's rename → a torn write or a failed rename.
static SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Envelope layout version, INSIDE the producer's `magic`. A producer that changes its payload
/// meaning bumps its own magic (`INFRVPC2` → `INFRVPC3`); this bumps only if the header itself
/// changes shape, which would invalidate every producer at once. Public for a cleaner telling a
/// file of an older envelope from one of the current ([`sealed_header`]).
pub const FORMAT_VERSION: u16 = 1;

/// `magic(8) ++ format_version(2) ++ key_len(2) ++ payload_len(8) ++ payload_hash(8)`, followed by
/// the key bytes and then the payload. Public for a reader that proves a file its own by its
/// header alone ([`sealed_header`]).
pub const HEADER_LEN: usize = 28;

/// FNV-1a-style 64-bit checksum over the blob. Uses the multiplier `0x1000_0000_01b3` rather than
/// the published 64-bit FNV-1a prime `0x100_0000_01b3` (used by `infr-vulkan/build/codegen.rs` for
/// `SHADER_SET_FINGERPRINT`); kept as-is for envelope compatibility until [`FORMAT_VERSION`] bumps.
/// Not a cryptographic checksum and not meant to be one: it guards against truncation/bit-rot on a
/// file only this process family writes, not against an adversary who can already write to `$HOME`.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// Why [`unseal`] refused a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejected {
    /// Not this producer's file, not this envelope version, or not the length its header says
    /// (truncated, or a header damaged in its length fields).
    Malformed,
    /// A well-formed file whose key is not the one asked for: stale, never damaged.
    Key,
    /// The payload fails its checksum: the file is damaged, and the caller deletes it.
    Checksum,
}

/// The envelope around `payload`: `magic ++ format_version ++ key_len ++ payload_len ++
/// payload_hash ++ key ++ payload` (see [`kernel_cache`](super)'s module doc). An error when the
/// key is longer than the envelope's key length field can say.
pub fn seal(magic: [u8; 8], key: &[u8], payload: &[u8]) -> std::io::Result<Vec<u8>> {
    let key_len: u16 = key.len().try_into().map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "kernel-cache key exceeds 65535 bytes",
        )
    })?;
    let mut out = Vec::with_capacity(HEADER_LEN + key.len() + payload.len());
    out.extend_from_slice(&magic);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&key_len.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&fnv1a(payload).to_le_bytes());
    out.extend_from_slice(key);
    out.extend_from_slice(payload);
    Ok(out)
}

/// The `N` bytes of a header field at `at`. The caller has checked that `data` holds a whole
/// header.
fn header_field<const N: usize>(data: &[u8], at: usize) -> [u8; N] {
    data[at..at + N]
        .try_into()
        .expect("a range of N bytes is an array of N")
}

/// The payload of a file [`seal`]ed with `magic` and `key`, or why it is not one. Nothing is
/// deleted here: on [`Rejected::Checksum`] the caller removes the damaged file.
pub fn unseal<'a>(data: &'a [u8], magic: [u8; 8], key: &[u8]) -> Result<&'a [u8], Rejected> {
    if data.len() < HEADER_LEN || data[..8] != magic {
        return Err(Rejected::Malformed);
    }
    let ver = u16::from_le_bytes(header_field(data, 8));
    let key_len = u16::from_le_bytes(header_field(data, 10)) as usize;
    let payload_len = u64::from_le_bytes(header_field(data, 12));
    let sum = u64::from_le_bytes(header_field(data, 20));
    // `payload_len` is attacker-free but not trust-free (bit-rot in the HEADER lands here):
    // compute the expected size with checked arithmetic so a garbage length is a clean miss
    // rather than a wrapped index.
    let want = usize::try_from(payload_len)
        .ok()
        .and_then(|p| HEADER_LEN.checked_add(key_len)?.checked_add(p))
        .ok_or(Rejected::Malformed)?;
    if ver != FORMAT_VERSION || data.len() != want {
        return Err(Rejected::Malformed);
    }
    if data[HEADER_LEN..HEADER_LEN + key_len] != key[..] {
        return Err(Rejected::Key);
    }
    let payload = &data[HEADER_LEN + key_len..];
    if fnv1a(payload) != sum {
        return Err(Rejected::Checksum);
    }
    Ok(payload)
}

/// The magic, key and payload of a sealed file, split as its header says, without checking the
/// version or the checksum: for a test that rewrites a payload and seals it again. `None` for a
/// file whose lengths do not add up.
pub fn sealed_parts(data: &[u8]) -> Option<([u8; 8], &[u8], &[u8])> {
    if data.len() < HEADER_LEN {
        return None;
    }
    let key_len = u16::from_le_bytes(header_field(data, 10)) as usize;
    let payload_len = usize::try_from(u64::from_le_bytes(header_field(data, 12))).ok()?;
    if HEADER_LEN.checked_add(key_len)?.checked_add(payload_len)? != data.len() {
        return None;
    }
    let (key, payload) = data[HEADER_LEN..].split_at(key_len);
    Some((header_field(data, 0), key, payload))
}

/// The producer magic and envelope version a sealed file's header claims, read without checking
/// anything else: what a cleaner proves a file is its own by. `None` for a file shorter than the
/// header.
pub fn sealed_header(data: &[u8]) -> Option<([u8; 8], u16)> {
    if data.len() < HEADER_LEN {
        return None;
    }
    let magic = header_field(data, 0);
    Some((magic, u16::from_le_bytes(header_field(data, 8))))
}

/// Write `bytes` to `path` atomically AND durably: a unique temp file beside it (`<path stem>.tmp.
/// <pid>.<seq>`), then [`infr_plat::persist::commit_file`] (`fsync` → durable replace → directory
/// `fsync` on Unix / write-through replace on Windows). See [`kernel_cache`](super)'s module doc
/// for why plain `write` + `rename` is not enough. A failed write leaves the previous file
/// untouched and the temp file removed, never a half-written target.
pub fn write_sealed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = tmp_path(path);
    let write_and_commit = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        drop(f);
        infr_plat::persist::commit_file(&tmp, path)
    };
    if let Err(e) = write_and_commit() {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// A UNIQUE temp path for one [`KernelCache::store`](super::KernelCache::store):
/// `<path>.tmp.<pid>.<seq>`. The per-process [`SAVE_SEQ`] makes two concurrent saves in one process
/// write DISTINCT files, so neither clobbers the other's in-flight bytes before its own rename. A
/// free fn so the tests can assert distinct names without an instance.
pub(super) fn tmp_path(path: &Path) -> PathBuf {
    path.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        SAVE_SEQ.fetch_add(1, Ordering::Relaxed)
    ))
}
