//! What a chat template does, learnt by rendering it once: the cache of a probe's answers, its
//! deadline and its retry. What a probe asks is its caller's.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::RenderError;

/// The most templates whose answer is kept. A process hosts a few models, so a full cache is
/// emptied rather than ordered.
pub const PROBE_CACHE_CAPACITY: usize = 64;

/// How long all the renders of one probe may take together. A real template takes milliseconds
/// for each; this is far short of what one render of a long conversation may take.
pub const PROBE_TIME_MAX: Duration = Duration::from_secs(10);

/// How long after a probe that got no answer the next one is tried.
pub const PROBE_RETRY_DELAY: Duration = Duration::from_secs(60);

/// What is kept of one template's probe.
#[derive(Clone)]
pub enum Probed<T> {
    Known(T),
    /// The template's own error ends every probe of it.
    Unknowable,
    /// A probe got no answer; none is tried before this.
    NotBefore(Instant),
}

pub type Cache<T> = Mutex<HashMap<String, Probed<T>>>;

/// Why a render of a probe gave no prompt.
pub enum ProbeError {
    /// The template's `raise_exception`, with its message.
    Raised(String),
    /// Another error of the template's own.
    Failed,
    NoAnswer,
}

impl From<RenderError> for ProbeError {
    fn from(e: RenderError) -> Self {
        match e.raised() {
            Some(message) => Self::Raised(message.to_owned()),
            None if e.transient => Self::NoAnswer,
            None => Self::Failed,
        }
    }
}

pub fn lock<T>(cache: &Cache<T>) -> MutexGuard<'_, HashMap<String, Probed<T>>> {
    cache
        .lock()
        .expect("nothing panics while this lock is held: it only reads and edits the map")
}

/// What `probe` finds of `template` at the instant `now`, kept in `cache`. `probe` renders through
/// what it is handed: `render`, which is also told when the probe's time is up. No lock is held
/// while it renders, so two requests may probe one template at once.
///
/// `None` where the probe did not finish. A template's own error is kept; a probe with no answer is
/// tried again after a while.
pub fn cached<T: Clone, V>(
    cache: &Cache<T>,
    template: &str,
    now: Instant,
    mut render: impl FnMut(V, Instant) -> Result<String, RenderError>,
    probe: impl FnOnce(&mut dyn FnMut(V) -> Result<String, ProbeError>) -> Result<T, ProbeError>,
) -> Option<T> {
    match lock(cache).get(template) {
        Some(Probed::Known(found)) => return Some(found.clone()),
        Some(Probed::Unknowable) => return None,
        Some(Probed::NotBefore(at)) if now < *at => return None,
        Some(Probed::NotBefore(_)) | None => {}
    }
    let deadline = now + PROBE_TIME_MAX;
    let probed = probe(&mut |variant| {
        // A render is not stopped half way here, only the next one not started.
        if Instant::now() >= deadline || infr_core::shutdown::shutdown_requested() {
            return Err(ProbeError::NoAnswer);
        }
        render(variant, deadline).map_err(ProbeError::from)
    });
    let (kept, found) = match probed {
        Ok(found) => (Probed::Known(found.clone()), Some(found)),
        Err(ProbeError::NoAnswer) => (Probed::NotBefore(now + PROBE_RETRY_DELAY), None),
        Err(ProbeError::Raised(_) | ProbeError::Failed) => (Probed::Unknowable, None),
    };
    let mut cache = lock(cache);
    if cache.len() >= PROBE_CACHE_CAPACITY {
        cache.clear();
    }
    cache.insert(template.to_owned(), kept);
    found
}
