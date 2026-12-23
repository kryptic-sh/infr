//! A safetensors header's JSON, checked as it is read.
//!
//! Each tensor entry becomes its [`StTensor`] as soon as it has been read, and the first thing
//! refused ends the parse. Nothing is built that the checks do not read: of an array the leading
//! elements up to a limit and the count, of a `__metadata__` value only whether it is a string. So
//! what parsing holds is the tensors and a hash of each name.
//!
//! A tensor name, an entry's field or `__metadata__` itself written twice is refused. The keys
//! inside `__metadata__` are not held, so one may repeat: nothing reads them.

use super::{invalid_json, parse_entry, StTensor, MAX_TENSOR_DIMS, METADATA_KEY};
use crate::Error;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::{
    borrow::Cow,
    collections::{hash_map::RandomState, HashSet},
    fmt,
    hash::BuildHasher,
    mem,
};

/// One JSON value, as far as a check looks into it.
pub(super) enum Shallow {
    Uint(u64),
    Text(String),
    /// Any other number, a boolean or a null, as JSON writes it.
    Literal(String),
    /// The leading elements and how many there are in all.
    Array(Vec<Self>, usize),
    Object,
}

impl fmt::Display for Shallow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uint(n) => write!(f, "{n}"),
            Self::Text(s) => write!(f, "{s:?}"),
            Self::Literal(s) => f.write_str(s),
            Self::Array(..) => f.write_str("(an array)"),
            Self::Object => f.write_str("(an object)"),
        }
    }
}

/// A tensor entry's fields.
#[derive(Default)]
pub(super) struct Fields {
    pub(super) dtype: Option<Shallow>,
    pub(super) shape: Option<Shallow>,
    pub(super) data_offsets: Option<Shallow>,
}

/// The tensors the header's text describes, in the order written.
pub(super) fn tensors(text: &str) -> crate::Result<Vec<StTensor>> {
    let mut refused = Refused(None);
    let mut json = serde_json::Deserializer::from_str(text);
    let read = (&mut json)
        .deserialize_map(Header(&mut refused))
        .and_then(|tensors| json.end().map(|()| tensors));
    match (refused.0, read) {
        (Some(refusal), _) => Err(refusal),
        (None, Ok(tensors)) => Ok(tensors),
        (None, Err(e)) => Err(invalid_json(&e)),
    }
}

/// Where a refusal waits while the parse ends on it: a serde error is only text, and would lose
/// the refusal's kind.
struct Refused(Option<Error>);

impl Refused {
    /// Keep `refusal` and give the error that ends the parse.
    fn end<E: de::Error>(&mut self, refusal: Error) -> E {
        self.0 = Some(refusal);
        E::custom("refused")
    }
}

/// The header object.
struct Header<'a>(&'a mut Refused);

impl<'de> Visitor<'de> for Header<'_> {
    type Value = Vec<StTensor>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let refused = self.0;
        let mut tensors: Vec<StTensor> = Vec::new();
        let mut metadata = false;
        // The names' hashes, as the tensors hold the names themselves: they are compared only when
        // a hash comes again.
        let hasher = RandomState::new();
        let mut seen = HashSet::new();
        while let Some(name) = map.next_key::<String>()? {
            let is_metadata = name == METADATA_KEY;
            let twice = if is_metadata {
                mem::replace(&mut metadata, true)
            } else {
                !seen.insert(hasher.hash_one(&name)) && tensors.iter().any(|t| t.name == name)
            };
            if twice {
                return Err(refused.end(Error::malformed(format!(
                    "safetensors: '{name}' is written twice"
                ))));
            }
            if is_metadata {
                if map
                    .next_value_seed(IfObject(Strings(&mut *refused)))?
                    .is_none()
                {
                    return Err(refused.end(Error::malformed(format!(
                        "safetensors: {METADATA_KEY} is not an object"
                    ))));
                }
            } else {
                let fields = map.next_value_seed(IfObject(Entry {
                    name: &name,
                    refused: &mut *refused,
                }))?;
                match parse_entry(name, fields) {
                    Ok(tensor) => tensors.push(tensor),
                    Err(e) => return Err(refused.end(e)),
                }
            }
        }
        drop(seen);
        tensors.shrink_to_fit();
        Ok(tensors)
    }
}

/// What reads an object, field by field.
trait ReadObject {
    type Output;

    fn read<'de, A: MapAccess<'de>>(self, map: A) -> Result<Self::Output, A::Error>;
}

/// A tensor entry's object.
struct Entry<'a> {
    name: &'a str,
    refused: &'a mut Refused,
}

impl ReadObject for Entry<'_> {
    type Output = Fields;

    fn read<'de, A: MapAccess<'de>>(self, mut map: A) -> Result<Fields, A::Error> {
        let Self { name, refused } = self;
        let bad = |what: String| Error::malformed(format!("safetensors: tensor '{name}': {what}"));
        let mut fields = Fields::default();
        while let Some(key) = map.next_key::<String>()? {
            let (field, keep) = match key.as_str() {
                "dtype" => (&mut fields.dtype, 0),
                "shape" => (&mut fields.shape, MAX_TENSOR_DIMS),
                "data_offsets" => (&mut fields.data_offsets, 2),
                _ => return Err(refused.end(bad(format!("unknown field {key:?}")))),
            };
            if field.is_some() {
                return Err(refused.end(bad(format!("field {key:?} is written twice"))));
            }
            *field = Some(map.next_value_seed(Keep(keep))?);
        }
        Ok(fields)
    }
}

/// The `__metadata__` object: every value a string.
struct Strings<'a>(&'a mut Refused);

impl ReadObject for Strings<'_> {
    type Output = ();

    fn read<'de, A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key_seed(Key)? {
            if !map.next_value_seed(IsString)? {
                return Err(self.0.end(Error::malformed(format!(
                    "safetensors: {METADATA_KEY}.{key} is not a string"
                ))));
            }
        }
        Ok(())
    }
}

/// Reads any value: whether it is a string, without keeping it.
struct IsString;

impl<'de> DeserializeSeed<'de> for IsString {
    type Value = bool;

    fn deserialize<D: Deserializer<'de>>(self, value: D) -> Result<bool, D::Error> {
        value.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for IsString {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_str<E>(self, _: &str) -> Result<bool, E> {
        Ok(true)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(false)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(false)
    }

    fn visit_bool<E>(self, _: bool) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_u64<E>(self, _: u64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_i64<E>(self, _: i64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_f64<E>(self, _: f64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_unit<E>(self) -> Result<bool, E> {
        Ok(false)
    }
}

/// An object's key, borrowed from the header's text where it is written there as it reads.
struct Key;

impl<'de> DeserializeSeed<'de> for Key {
    type Value = Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(self, value: D) -> Result<Self::Value, D::Error> {
        value.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for Key {
    type Value = Cow<'de, str>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string")
    }

    fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(Cow::Borrowed(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Cow::Owned(v.to_string()))
    }
}

/// Reads any value: `Some` of an object through `T`, `None` of anything else.
struct IfObject<T>(T);

impl<'de, T: ReadObject> DeserializeSeed<'de> for IfObject<T> {
    type Value = Option<T::Output>;

    fn deserialize<D: Deserializer<'de>>(self, value: D) -> Result<Self::Value, D::Error> {
        value.deserialize_any(self)
    }
}

impl<'de, T: ReadObject> Visitor<'de> for IfObject<T> {
    type Value = Option<T::Output>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.read(map).map(Some)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// Reads any value as a [`Shallow`], keeping at most this many elements of an array.
struct Keep(usize);

impl<'de> DeserializeSeed<'de> for Keep {
    type Value = Shallow;

    fn deserialize<D: Deserializer<'de>>(self, value: D) -> Result<Self::Value, D::Error> {
        value.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Keep {
    type Value = Shallow;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_u64<E>(self, v: u64) -> Result<Shallow, E> {
        Ok(Shallow::Uint(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Shallow, E> {
        Ok(Shallow::Literal(v.to_string()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Shallow, E> {
        Ok(Shallow::Literal(serde_json::Value::from(v).to_string()))
    }

    fn visit_bool<E>(self, v: bool) -> Result<Shallow, E> {
        Ok(Shallow::Literal(v.to_string()))
    }

    fn visit_str<E>(self, v: &str) -> Result<Shallow, E> {
        Ok(Shallow::Text(v.to_string()))
    }

    fn visit_unit<E>(self) -> Result<Shallow, E> {
        Ok(Shallow::Literal("null".to_string()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Shallow, A::Error> {
        let mut kept = Vec::new();
        while kept.len() < self.0 {
            let Some(element) = seq.next_element_seed(Self(0))? else {
                let len = kept.len();
                return Ok(Shallow::Array(kept, len));
            };
            kept.push(element);
        }
        let mut len = kept.len();
        while seq.next_element::<IgnoredAny>()?.is_some() {
            len += 1;
        }
        Ok(Shallow::Array(kept, len))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Shallow, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Shallow::Object)
    }
}
