//! The partial-layer machinery: `cfg_struct!`, which generates BOTH halves of every config
//! section (the resolved struct and its `Partial*` twin, both re-exported from [`super`]), plus
//! the value grammar (`ConfigValue`) the dotted-path setter needs.
//!
//! Why one macro for both halves: a `PartialConfig` is the resolved `Config` with every leaf
//! wrapped in `Option` — "this layer specified it" vs "it didn't". Writing the two by hand gives
//! every knob a chance to drift, and a drifted partial silently drops it (exactly the failure
//! mode `env_layer_reads_every_key` exists to catch). The macro also emits the dotted-path
//! accessors, so the TOML schema, `--set`'s path grammar and the tests' field probes are all THE
//! SAME table by construction.
//!
//! The generated items land where the macro is invoked: `PartialConfig` in [`super`], each
//! section's partial in that section's module, re-exported from [`super`]. This module owns their
//! behaviour.
//!
//! Fold rule: a layer only overrides a field it actually specifies. `merge` therefore keeps
//! `self`'s value whenever `other`'s is `None` — a `None` never clobbers a `Some`.

use std::path::PathBuf;

use crate::{DType, SizeSpec};

/// Why a dotted path could not be set. The caller (`--set`, the file layer) turns this into a
/// user-facing message, because only it knows the FULL path (the sections see suffixes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetPathError {
    /// No such field. `--set` makes this a hard error with a did-you-mean; the file layer warns
    /// and ignores.
    Unknown,
    /// The path exists but the value does not parse into the field's type.
    Value(String),
}

/// A value as a layer spells it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Spelled<'a> {
    /// One string: `--set`'s, or a TOML scalar.
    Text(&'a str),
    /// A TOML array's elements.
    Array(&'a [String]),
}

impl Spelled<'_> {
    /// Read as a `T`.
    pub(crate) fn read<T: ConfigValue>(self) -> Result<T, String> {
        match self {
            Self::Text(raw) => T::parse_set(raw),
            Self::Array(items) => T::parse_array(items),
        }
    }
}

/// A config leaf's value grammar: how `--set`/the TOML file spell it, and how it prints back.
pub trait ConfigValue: Sized {
    /// Parse a `--set` / TOML scalar into the field's type.
    fn parse_set(raw: &str) -> Result<Self, String>;
    /// Parse a TOML array's elements. A list takes each element whole; every other type reads
    /// them joined by commas.
    fn parse_array(items: &[String]) -> Result<Self, String> {
        Self::parse_set(&items.join(","))
    }
    /// Render for `path_value` (diagnostics + the polarity tests).
    fn to_display(&self) -> String;
    /// Set a path BELOW this leaf (`leaf.rest`). Only an open map (a leaf whose keys are not
    /// fixed by the schema, like `kernels.vulkan.tune`) accepts one; every other type refuses.
    fn set_below(slot: &mut Option<Self>, rest: &str, raw: &str) -> Result<(), SetPathError> {
        let _ = (slot, rest, raw);
        Err(SetPathError::Unknown)
    }
    /// Fold a HIGHER-precedence layer's value over this layer's. A plain value replaces; an open
    /// map keeps both layers' entries, so a later layer adds to an earlier one instead of
    /// erasing it.
    fn fold(slot: &mut Option<Self>, other: Self) {
        *slot = Some(other);
    }
}

macro_rules! impl_config_value_fromstr {
    ($($t:ty),* $(,)?) => {$(
        impl ConfigValue for $t {
            fn parse_set(raw: &str) -> Result<Self, String> {
                raw.trim()
                    .parse::<$t>()
                    .map_err(|e| format!("expected a {}: {e}", stringify!($t)))
            }
            fn to_display(&self) -> String {
                self.to_string()
            }
        }
    )*};
}

impl_config_value_fromstr!(usize, u32, u64, i32, f32);

impl ConfigValue for bool {
    fn parse_set(raw: &str) -> Result<Self, String> {
        crate::budget::parse_switch(raw.trim()).ok_or_else(|| {
            let words = crate::budget::SWITCH_WORDS;
            format!("expected {words} (got {raw:?})")
        })
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

impl ConfigValue for String {
    fn parse_set(raw: &str) -> Result<Self, String> {
        Ok(raw.to_string())
    }
    fn to_display(&self) -> String {
        self.clone()
    }
}

impl ConfigValue for PathBuf {
    fn parse_set(raw: &str) -> Result<Self, String> {
        Ok(Self::from(raw))
    }
    fn to_display(&self) -> String {
        self.display().to_string()
    }
}

impl ConfigValue for SizeSpec {
    fn parse_set(raw: &str) -> Result<Self, String> {
        crate::parse_size(raw.trim())
            .ok_or_else(|| format!("expected a size/count like 8192, 256k or 50% (got {raw:?})"))
    }
    fn to_display(&self) -> String {
        match self {
            Self::Bytes(b) => b.to_string(),
            Self::Percent(f) => format!("{}%", f * 100.0),
        }
    }
}

impl ConfigValue for DType {
    /// The ONE KV-format name table (`budget::parse_kv_dtype`) — the same spellings the
    /// `INFR_KV_TYPE_K` / `_V` env grammar accepts, so a file entry and an env value cannot mean
    /// different formats.
    fn parse_set(raw: &str) -> Result<Self, String> {
        crate::budget::parse_kv_dtype(raw.trim())
            .ok_or_else(|| format!("not a KV cache format name: {raw:?}"))
    }
    fn to_display(&self) -> String {
        format!("{self:?}")
    }
}

impl ConfigValue for super::MetalDeviceTime {
    /// Named modes (`off` / `flush` / `counters`), not an integer level. An unparseable value is
    /// an error here (the file and `--set` layers are strict for known keys), so none can read
    /// as "on, at a level nobody knows".
    fn parse_set(raw: &str) -> Result<Self, String> {
        raw.parse()
            .map_err(|()| format!("expected off, flush or counters (got {raw:?})"))
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

impl ConfigValue for super::AllReduceDType {
    /// `f32`, `f16` or `bf16`; anything else is refused, since a typo that silently changed
    /// all-reduce transport precision would measure the wrong thing.
    fn parse_set(raw: &str) -> Result<Self, String> {
        raw.parse()
            .map_err(|()| format!("expected f32, f16 or bf16 (got {raw:?})"))
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

impl ConfigValue for super::ExpertParallelSplit {
    /// `equal`, `auto`, or comma-separated positive expert counts (e.g. `24,8`).
    fn parse_set(raw: &str) -> Result<Self, String> {
        raw.parse()
    }
    /// A TOML array spells explicit positive per-rank expert counts (e.g. `[24, 8]`).
    fn parse_array(items: &[String]) -> Result<Self, String> {
        if items.is_empty() {
            return Err(
                "expected at least one positive expert count (got empty array)".to_string(),
            );
        }
        let mut counts = Vec::with_capacity(items.len());
        for item in items {
            let p = item.trim();
            let n: usize = p
                .parse()
                .map_err(|_| format!("expected positive integer expert count (got {item:?})"))?;
            if n == 0 {
                return Err(
                    "expert count must be >= 1 (every EP rank must own at least one expert)"
                        .to_string(),
                );
            }
            counts.push(n);
        }
        Ok(Self::Counts(counts))
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

impl ConfigValue for super::RopeScaling {
    /// `file` or `yarn`; anything else is refused, since a typo that silently kept the file's
    /// rope would measure the wrong thing.
    fn parse_set(raw: &str) -> Result<Self, String> {
        raw.parse()
            .map_err(|()| format!("expected file or yarn (got {raw:?})"))
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

impl ConfigValue for super::PackedTile {
    /// A tile width the packed GEMM is built for; anything else is refused, since a setting that
    /// silently ran another width would measure the wrong thing.
    fn parse_set(raw: &str) -> Result<Self, String> {
        raw.parse().map_err(|()| {
            let widths: Vec<String> = Self::ALL.iter().map(Self::to_string).collect();
            format!("expected one of {} (got {raw:?})", widths.join(", "))
        })
    }
    fn to_display(&self) -> String {
        self.to_string()
    }
}

impl ConfigValue for crate::simd::SimdTier {
    /// A tier name as [`crate::simd::SimdTier::name`] spells it, of any architecture; anything
    /// else is refused, since a debug switch that silently ran the default tier would measure
    /// the wrong thing.
    fn parse_set(raw: &str) -> Result<Self, String> {
        Self::parse(raw).ok_or_else(|| {
            let names: Vec<&str> = Self::NAMED.iter().map(|t| t.name()).collect();
            format!("expected one of {} (got {raw:?})", names.join(", "))
        })
    }
    fn to_display(&self) -> String {
        self.name().to_string()
    }
}

/// The names among `items`: each trimmed, the empty ones skipped.
fn names<'a>(items: impl Iterator<Item = &'a str>) -> Vec<String> {
    items
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

impl ConfigValue for Vec<String> {
    /// A comma-separated list of names. Items are trimmed and empty ones skipped, so `""` is the
    /// empty list.
    fn parse_set(raw: &str) -> Result<Self, String> {
        Ok(names(raw.split(',')))
    }
    fn parse_array(items: &[String]) -> Result<Self, String> {
        Ok(names(items.iter().map(String::as_str)))
    }
    fn to_display(&self) -> String {
        self.join(",")
    }
}

impl ConfigValue for Vec<usize> {
    /// The multi-GPU device-list grammar, [`super::parse_device_spec`]. The per-knob minimum
    /// device count is NOT checked here (`min: 0`): that is policy and belongs to the consumer;
    /// the env layer applies it so that too few devices is a loud error.
    fn parse_set(raw: &str) -> Result<Self, String> {
        super::parse_device_spec(raw, 0)
    }
    fn parse_array(items: &[String]) -> Result<Self, String> {
        items
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(super::device::parse_device)
            .collect()
    }
    fn to_display(&self) -> String {
        self.iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

impl<T: ConfigValue> ConfigValue for Option<T> {
    fn parse_set(raw: &str) -> Result<Self, String> {
        if raw.is_empty() || raw.eq_ignore_ascii_case("none") {
            Ok(None)
        } else {
            T::parse_set(raw).map(Some)
        }
    }
    /// An array with nothing in it is unset; `"none"` in one is an element like any other.
    fn parse_array(items: &[String]) -> Result<Self, String> {
        if items.iter().all(|s| s.trim().is_empty()) {
            Ok(None)
        } else {
            T::parse_array(items).map(Some)
        }
    }
    fn to_display(&self) -> String {
        match self {
            None => "none".to_string(),
            Some(v) => v.to_display(),
        }
    }
}

/// Split `a.b.c` into `("a", Some("b.c"))`; a bare `a` into `("a", None)`.
pub(crate) fn split_path(path: &str) -> (&str, Option<&str>) {
    match path.split_once('.') {
        Some((head, tail)) => (head, Some(tail)),
        None => (path, None),
    }
}

/// Declare one config section: the resolved struct, its `Default` (the built-in behaviour),
/// its partial twin, the fold, and the dotted-path accessors.
///
/// Two forms. A section with nested sub-sections spells both groups:
///
/// ```text
/// cfg_struct! {
///     KernelCfg / PartialKernelCfg {
///         subs   { vulkan: VulkanCfg => PartialVulkanCfg, }
///         leaves { qkv_fuse: bool = true, }
///     }
/// }
/// ```
///
/// A leaf-only section writes just the fields (the braced groups are what keep the two
/// repetitions unambiguous — a doc comment can start either kind of entry, so they cannot simply
/// sit next to each other):
///
/// ```text
/// cfg_struct! { ServeCfg / PartialServeCfg { max_reply_tokens: u32 = 131_072, } }
/// ```
macro_rules! cfg_struct {
    (
        $(#[$smeta:meta])*
        $Name:ident / $Partial:ident {
            subs {
                $(
                    $(#[$submeta:meta])*
                    $sf:ident : $ST:ty => $SP:ty,
                )*
            }
            leaves {
                $(
                    $(#[$lmeta:meta])*
                    $lf:ident : $LT:ty = $ldef:expr,
                )*
            }
        }
    ) => {
        $(#[$smeta])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $Name {
            $( $(#[$submeta])* pub $sf: $ST, )*
            $( $(#[$lmeta])* pub $lf: $LT, )*
        }

        impl Default for $Name {
            fn default() -> Self {
                Self {
                    $( $sf: <$ST as Default>::default(), )*
                    $( $lf: $ldef, )*
                }
            }
        }

        impl $Name {
            /// Read one dotted path as a display string. `None` = no such path.
            pub fn path_value(&self, path: &str) -> Option<String> {
                let (head, tail) = $crate::config::partial::split_path(path);
                $(
                    if head == stringify!($sf) {
                        return tail.and_then(|t| self.$sf.path_value(t));
                    }
                )*
                $(
                    if head == stringify!($lf) && tail.is_none() {
                        return Some($crate::config::partial::ConfigValue::to_display(&self.$lf));
                    }
                )*
                None
            }

            /// Append every dotted path under `prefix` (the TOML schema AND `--set`'s path set).
            pub fn collect_paths(prefix: &str, out: &mut Vec<String>) {
                $( <$ST>::collect_paths(&format!("{prefix}{}.", stringify!($sf)), out); )*
                $( out.push(format!("{prefix}{}", stringify!($lf))); )*
            }
        }

        /// Partial twin of the section: every leaf `Option`-wrapped, `None` = "this layer did not
        /// specify it". Generated by `cfg_struct!` — see [`crate::config::partial`].
        #[derive(Debug, Clone, Default, PartialEq)]
        pub struct $Partial {
            $( pub $sf: $SP, )*
            $( pub $lf: ::core::option::Option<$LT>, )*
        }

        impl $Partial {
            /// Fold `other` (a HIGHER-precedence layer) over `self`. A `None` never clobbers.
            pub fn merge(&mut self, other: Self) {
                $( self.$sf.merge(other.$sf); )*
                $(
                    if let ::core::option::Option::Some(v) = other.$lf {
                        <$LT as $crate::config::partial::ConfigValue>::fold(&mut self.$lf, v);
                    }
                )*
            }

            /// Write whatever this layer specified onto an already-defaulted section.
            pub fn apply(self, base: &mut $Name) {
                $( self.$sf.apply(&mut base.$sf); )*
                $( if let ::core::option::Option::Some(v) = self.$lf { base.$lf = v; } )*
            }

            /// Set one dotted path from its `--set` / TOML scalar spelling.
            pub fn set_path(
                &mut self,
                path: &str,
                raw: &str,
            ) -> ::core::result::Result<(), $crate::config::SetPathError> {
                self.set_spelled(path, $crate::config::partial::Spelled::Text(raw))
            }

            /// [`Self::set_path`] for a value in either spelling.
            pub(crate) fn set_spelled(
                &mut self,
                path: &str,
                value: $crate::config::partial::Spelled<'_>,
            ) -> ::core::result::Result<(), $crate::config::SetPathError> {
                let (head, tail) = $crate::config::partial::split_path(path);
                $(
                    if head == stringify!($sf) {
                        return match tail {
                            ::core::option::Option::Some(t) => self.$sf.set_spelled(t, value),
                            ::core::option::Option::None => {
                                ::core::result::Result::Err($crate::config::SetPathError::Unknown)
                            }
                        };
                    }
                )*
                $(
                    if head == stringify!($lf) {
                        let ::core::option::Option::Some(t) = tail else {
                            let v = value
                                .read::<$LT>()
                                .map_err($crate::config::SetPathError::Value)?;
                            // Within a layer, too, an open map keeps what it already holds.
                            <$LT as $crate::config::partial::ConfigValue>::fold(&mut self.$lf, v);
                            return ::core::result::Result::Ok(());
                        };
                        // A key below an open map holds one value, arrays joined.
                        let joined;
                        let raw = match value {
                            $crate::config::partial::Spelled::Text(raw) => raw,
                            $crate::config::partial::Spelled::Array(items) => {
                                joined = items.join(",");
                                &joined
                            }
                        };
                        return <$LT as $crate::config::partial::ConfigValue>::set_below(
                            &mut self.$lf,
                            t,
                            raw,
                        );
                    }
                )*
                ::core::result::Result::Err($crate::config::SetPathError::Unknown)
            }

            /// Copy what THIS layer specified at `path` onto `into`, as the typed value (no trip
            /// through its display string). `false` = no such leaf, or this layer left it unset.
            pub fn copy_path_to(&self, path: &str, into: &mut Self) -> bool {
                let (head, tail) = $crate::config::partial::split_path(path);
                $(
                    if head == stringify!($sf) {
                        return tail.is_some_and(|t| self.$sf.copy_path_to(t, &mut into.$sf));
                    }
                )*
                $(
                    if head == stringify!($lf) && tail.is_none() {
                        return match &self.$lf {
                            ::core::option::Option::Some(v) => {
                                into.$lf = ::core::option::Option::Some(v.clone());
                                true
                            }
                            ::core::option::Option::None => false,
                        };
                    }
                )*
                false
            }

            /// Did THIS layer specify `path`? (`--set` vs a bespoke CLI flag.)
            pub fn is_path_set(&self, path: &str) -> bool {
                let (head, tail) = $crate::config::partial::split_path(path);
                $(
                    if head == stringify!($sf) {
                        return tail.is_some_and(|t| self.$sf.is_path_set(t));
                    }
                )*
                $(
                    if head == stringify!($lf) && tail.is_none() {
                        return self.$lf.is_some();
                    }
                )*
                false
            }

            /// Does this layer specify anything at all (recursively)?
            pub fn is_empty(&self) -> bool {
                true $( && self.$sf.is_empty() )* $( && self.$lf.is_none() )*
            }
        }
    };

    // Leaf-only shorthand: forward to the full form with an empty `subs` group.
    (
        $(#[$smeta:meta])*
        $Name:ident / $Partial:ident { $($leaves:tt)* }
    ) => {
        cfg_struct! {
            $(#[$smeta])*
            $Name / $Partial {
                subs {}
                leaves { $($leaves)* }
            }
        }
    };
}

pub(crate) use cfg_struct;
