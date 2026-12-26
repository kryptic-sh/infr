//! How a precision report is serialized, so that a run's can be saved and read back: its kernel
//! and op names are interned on the way back, and its maps travel as lists of pairs.
//!
//! The format is not stable: it follows the types, and only the binary that wrote a report is
//! expected to read it back.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use std::collections::HashSet;
use std::sync::{LazyLock, Mutex, PoisonError};

/// `&'static str` under another name. The derive borrows a field written `&str` from its input,
/// which asks for an input that is never freed; it takes this one as it is told to.
pub type Name = &'static str;

/// `name` as the `'static` string the report's types hold, kept once per distinct name for the
/// rest of the process. For names this program makes a bounded set of: the kernels and ops of a
/// report read back, and profiling labels.
pub fn intern(name: &str) -> &'static str {
    static NAMES: LazyLock<Mutex<HashSet<&'static str>>> = LazyLock::new(Mutex::default);
    let mut names = NAMES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(&kept) = names.get(name) {
        return kept;
    }
    let kept: &'static str = Box::leak(name.into());
    names.insert(kept);
    kept
}

/// A field with names in it: what it reads as with owned strings, and itself from that.
pub trait Interned: Sized {
    type Read: DeserializeOwned;
    fn interned(read: Self::Read) -> Self;
}

/// `deserialize_with` for a field with names in it.
pub fn names<'de, T: Interned, D: Deserializer<'de>>(d: D) -> Result<T, D::Error> {
    T::Read::deserialize(d).map(T::interned)
}

impl Interned for &'static str {
    type Read = String;
    fn interned(read: String) -> Self {
        intern(&read)
    }
}

impl<T: Interned> Interned for Option<T> {
    type Read = Option<T::Read>;
    fn interned(read: Self::Read) -> Self {
        read.map(T::interned)
    }
}

impl<T: Interned> Interned for Vec<T> {
    type Read = Vec<T::Read>;
    fn interned(read: Self::Read) -> Self {
        read.into_iter().map(T::interned).collect()
    }
}

impl<A: DeserializeOwned> Interned for (A, &'static str) {
    type Read = (A, String);
    fn interned((a, name): Self::Read) -> Self {
        (a, intern(&name))
    }
}

impl<A: DeserializeOwned, B: DeserializeOwned> Interned for (A, B, &'static str) {
    type Read = (A, B, String);
    fn interned((a, b, name): Self::Read) -> Self {
        (a, b, intern(&name))
    }
}

/// The op kinds and kernels the backend could not place: a name between a role and an optional
/// one.
impl<A: DeserializeOwned> Interned for (A, &'static str, Option<&'static str>) {
    type Read = (A, String, Option<String>);
    fn interned((a, op, kernel): Self::Read) -> Self {
        (a, intern(&op), kernel.as_deref().map(intern))
    }
}

/// A map whose keys are not strings, as a list of pairs.
pub mod pairs {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<K: Serialize, V: Serialize, S: Serializer>(
        map: &BTreeMap<K, V>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.collect_seq(map)
    }

    pub fn deserialize<'de, K, V, D>(d: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Deserialize<'de> + Ord,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Vec::<(K, V)>::deserialize(d).map(|pairs| pairs.into_iter().collect())
    }
}
