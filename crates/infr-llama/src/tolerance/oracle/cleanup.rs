//! Which files under a cache root are the cache's own, and the cleanup that removes old ones.
use super::{
    generation_name, Limits, ENTRY_EXT, ENTRY_HEX, ENTRY_MAGIC, ENTRY_PREFIX, FAMILY, GEN_HEX,
    GEN_PREFIX, MARKER_MAGIC, MARKER_NAME, STAMP_MAGIC, STAMP_NAME,
};
use infr_core::kernel_cache::{sealed_header, unseal, write_sealed, FORMAT_VERSION, HEADER_LEN};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// What a file of the cache is, by its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Entry,
    Marker,
    Stamp,
    /// A write in progress, or one a dead writer left: `<stem>.tmp.<pid>.<seq>`, the temp name
    /// [`write_sealed`] gives, of a file of the kind inside.
    Temp(&'static Self),
}

impl Kind {
    fn magic(self) -> [u8; 8] {
        match self {
            Self::Entry => ENTRY_MAGIC,
            Self::Marker => MARKER_MAGIC,
            Self::Stamp => STAMP_MAGIC,
            Self::Temp(k) => k.magic(),
        }
    }
}

pub(super) fn is_hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The kind of cache file `path` names, by its name alone.
pub(super) fn name_kind(path: &Path) -> Option<Kind> {
    let name = path.file_name()?.to_str()?;
    let entry_stem = |s: &str| {
        s.strip_prefix(ENTRY_PREFIX)
            .is_some_and(|h| is_hex(h, ENTRY_HEX))
    };
    if let Some((stem, rest)) = name.split_once(".tmp.") {
        let (pid, seq) = rest.split_once('.')?;
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(pid) || !digits(seq) {
            return None;
        }
        let stem_of = |file: &str| file.rsplit_once('.').map_or(file, |(s, _)| s).to_string();
        return if entry_stem(stem) {
            Some(Kind::Temp(&Kind::Entry))
        } else if stem == stem_of(MARKER_NAME) {
            Some(Kind::Temp(&Kind::Marker))
        } else if stem == stem_of(STAMP_NAME) {
            Some(Kind::Temp(&Kind::Stamp))
        } else {
            None
        };
    }
    match name {
        MARKER_NAME => Some(Kind::Marker),
        STAMP_NAME => Some(Kind::Stamp),
        _ => name
            .strip_suffix(&format!(".{ENTRY_EXT}"))
            .filter(|s| entry_stem(s))
            .map(|_| Kind::Entry),
    }
}

/// A file the cache can prove its own: its name is one the cache gives, it is a regular file and
/// not a symlink, and its header carries a magic of the cache's family for that kind.
#[derive(Debug)]
pub(super) struct Owned {
    path: PathBuf,
    kind: Kind,
    bytes: u64,
    modified: SystemTime,
    /// The header is the current magic and envelope version, not an older layout's.
    current: bool,
    /// A temp file whose header is not the cache's (a writer that died before writing it): its
    /// name is the only proof, which [`stale_by_name`] accepts only once it is old.
    pub(super) by_name_only: bool,
}

/// Whether a file proven only by its name is old enough to delete: past the grace period and the
/// age limit, long after any writer that could still be filling it.
pub(super) fn stale_by_name(f: &Owned, now: SystemTime, limits: Limits) -> bool {
    older_than(f, now, limits.grace) && older_than(f, now, limits.max_age)
}

fn own_file(path: &Path) -> Option<Owned> {
    let kind = name_kind(path)?;
    let md = std::fs::symlink_metadata(path).ok()?;
    if !md.file_type().is_file() {
        return None;
    }
    let mut head = Vec::with_capacity(HEADER_LEN);
    File::open(path)
        .ok()?
        .take(HEADER_LEN as u64)
        .read_to_end(&mut head)
        .ok()?;
    let want = kind.magic();
    let header = sealed_header(&head).filter(|(magic, _)| {
        magic[..FAMILY.len()] == FAMILY[..] && magic[FAMILY.len()] == want[FAMILY.len()]
    });
    let (current, by_name_only) = match header {
        Some((magic, version)) => (magic == want && version == FORMAT_VERSION, false),
        None if matches!(kind, Kind::Temp(_)) => (true, true),
        None => return None,
    };
    Some(Owned {
        path: path.to_path_buf(),
        kind,
        bytes: md.len(),
        modified: md.modified().ok()?,
        current,
        by_name_only,
    })
}

/// A generation directory the cache can prove its own: a directory (not a symlink) named as the
/// cache names them, holding a marker of its own; with every file of its own in it.
pub(super) struct Generation {
    dir: PathBuf,
    name: String,
    pub(super) files: Vec<Owned>,
    /// When it was last opened: its stamp's time, or else its marker's modification time.
    last_used: SystemTime,
}

pub(super) fn generations(root: &Path) -> Vec<Generation> {
    let Ok(dirs) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for e in dirs.flatten() {
        let dir = e.path();
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if !name
            .strip_prefix(GEN_PREFIX)
            .is_some_and(|h| is_hex(h, GEN_HEX))
        {
            continue;
        }
        if !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_dir()) {
            continue;
        }
        let Some(marker) = own_file(&dir.join(MARKER_NAME)) else {
            continue;
        };
        let files: Vec<Owned> = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|f| own_file(&f.path()))
            .collect();
        let stamped = std::fs::read(dir.join(STAMP_NAME)).ok().and_then(|d| {
            let secs = unseal(&d, STAMP_MAGIC, b"").ok()?.try_into().ok()?;
            Some(SystemTime::UNIX_EPOCH + Duration::from_secs(u64::from_le_bytes(secs)))
        });
        out.push(Generation {
            dir,
            name,
            last_used: stamped.unwrap_or(marker.modified),
            files,
        });
    }
    out
}

/// Remove each of `files` that `pick` accepts, one by one; the count removed.
pub(super) fn remove_owned<'a>(
    files: impl IntoIterator<Item = &'a Owned>,
    pick: impl Fn(&Owned) -> bool,
) -> usize {
    files
        .into_iter()
        .filter(|f| f.kind != Kind::Marker && pick(f))
        .filter(|f| std::fs::remove_file(&f.path).is_ok())
        .count()
}

/// Remove `generation`'s marker and directory once nothing else is left in it, the marker only
/// when older than `grace` (`None`: whatever its age); the count of files removed.
pub(super) fn remove_generation_if_bare(
    generation: &Generation,
    grace: Option<(SystemTime, Duration)>,
) -> usize {
    remove_generation_if_bare_with(generation, grace, || {})
}

pub(super) fn remove_generation_if_bare_with(
    generation: &Generation,
    grace: Option<(SystemTime, Duration)>,
    before_rmdir: impl FnOnce(),
) -> usize {
    let left: Vec<PathBuf> = std::fs::read_dir(&generation.dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    let marker = generation.dir.join(MARKER_NAME);
    if left.iter().any(|p| *p != marker) {
        return 0;
    }
    let Some(m) = own_file(&marker) else {
        return 0;
    };
    if grace.is_some_and(|(now, g)| !older_than(&m, now, g)) {
        return 0;
    }
    let Ok(marker_bytes) = std::fs::read(&marker) else {
        return 0;
    };
    if std::fs::remove_file(&marker).is_err() {
        return 0;
    }
    before_rmdir();
    // Only an empty directory goes: `remove_dir` refuses any other. If a concurrent writer landed
    // a file here between the directory scan and `remove_dir`, restore the marker so the
    // generation stays identifiable to later `cleanup` and `clear` passes instead of becoming an
    // unowned orphan on disk.
    match std::fs::remove_dir(&generation.dir) {
        Ok(()) => 1,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 1,
        Err(_) => {
            if !marker.exists() {
                let _ = write_sealed(&marker, &marker_bytes);
            }
            0
        }
    }
}

fn older_than(f: &Owned, now: SystemTime, age: Duration) -> bool {
    now.duration_since(f.modified).is_ok_and(|d| d > age)
}

/// The cache's cleanup at `root` for the generation of `fingerprint`, as of `now`, each step
/// deleting only files [`own_file`] proves the cache's and that are older than `limits.grace`:
///
/// 1. A generation other than the current one, unused for longer than `limits.max_age`, is
///    removed: its files one by one, then its marker and directory when nothing else is left.
/// 2. Entries of the current generation (and temp files a dead writer left) unused that long are
///    removed.
/// 3. While the entries of every generation take more than `limits.size_cap` bytes, the least
///    recently used is removed.
/// 4. Files of an older magic or envelope version are removed.
///
/// Returns how many files were removed.
pub fn cleanup(root: &Path, fingerprint: &str, limits: Limits, now: SystemTime) -> usize {
    let current = generation_name(fingerprint);
    let fresh = |f: &Owned| !older_than(f, now, limits.grace);
    // Whether a step may delete `f` at all: never within the grace period, and a file proven
    // only by its name only once it is stale.
    let deletable = |f: &Owned| !fresh(f) && (!f.by_name_only || stale_by_name(f, now, limits));
    let mut removed = 0;
    // Rule 4 first, so an old layout never counts against the cap.
    for generation in generations(root) {
        removed += remove_owned(&generation.files, |f| !f.current && deletable(f));
    }
    for generation in generations(root) {
        let unused = now
            .duration_since(generation.last_used)
            .is_ok_and(|d| d > limits.max_age);
        if generation.name != current && unused {
            removed += remove_owned(&generation.files, deletable);
            removed += remove_generation_if_bare(&generation, Some((now, limits.grace)));
        } else if generation.name == current {
            removed += remove_owned(&generation.files, |f| {
                matches!(f.kind, Kind::Entry | Kind::Temp(_))
                    && older_than(f, now, limits.max_age)
                    && deletable(f)
            });
        }
    }
    let gens = generations(root);
    let mut pool: Vec<&Owned> = gens
        .iter()
        .flat_map(|g| &g.files)
        .filter(|f| matches!(f.kind, Kind::Entry | Kind::Temp(_)))
        .collect();
    pool.sort_by_key(|f| f.modified);
    let mut total: u64 = pool.iter().map(|f| f.bytes).sum();
    for f in pool {
        if total <= limits.size_cap || fresh(f) {
            break;
        }
        if !deletable(f) {
            continue;
        }
        if std::fs::remove_file(&f.path).is_ok() {
            total -= f.bytes;
            removed += 1;
        }
    }
    removed
}
