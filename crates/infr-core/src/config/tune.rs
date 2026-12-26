//! The Vulkan kernel tuning settings as the config layers see them: `[kernels.vulkan.tune]`,
//! `INFR_TUNE` and `--set kernels.vulkan.tune.<key>=<value>`.
//!
//! The config layers only check the SHAPE of a key (`family.param[@qualifier]`). Whether that
//! parameter exists, and whether its value is in range, is decided by the Vulkan backend's tuning
//! resolver (`infr-vulkan`'s `tuning` module), which owns the parameter list; an unknown key or a
//! bad value is a hard error there, naming the key.
//!
//! Why each entry records its layer: a resolved `Config` is a fold of every layer, so it no longer
//! says whether a setting came from the file or from `INFR_TUNE`. The tuning resolver has to know,
//! because the file, the environment and the command line are different levels of the
//! tuning order. Each layer parser therefore stamps its own level onto its entries
//! ([`stamp_layer`]).

use super::partial::ConfigValue;
use super::{PartialConfig, SetPathError};

/// Which config layer a tuning setting came from, lowest precedence first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum TuneLevel {
    /// The config file (and any layer that was not stamped, such as a hand-built test layer).
    #[default]
    Config,
    /// The `INFR_*` environment.
    Env,
    /// The command line (`--set`).
    Cli,
    /// A pin written in code on a config it built ([`TuneMap::pin`]): a test, or a forced
    /// configuration such as the tolerance gate's float runs, which must hold whatever a user
    /// layer set.
    Code,
}

impl std::fmt::Display for TuneLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Config => "config",
            Self::Env => "env",
            Self::Cli => "cli",
            Self::Code => "code",
        })
    }
}

/// One `family.param[@qualifier] = value` setting, in the order its layer gave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneEntry {
    /// `family.param` or `family.param@qualifier`, as typed (shape-checked, not resolved).
    pub key: String,
    /// The value as typed; the resolver parses it into the parameter's type.
    pub value: String,
    /// The layer it came from.
    pub level: TuneLevel,
}

/// The `kernels.vulkan.tune` leaf: an OPEN map, whose keys the schema does not fix.
///
/// Folding two layers keeps both layers' entries (a later layer adds to an earlier one), in
/// precedence order, so the resolver can apply them in order and let the last one win.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TuneMap {
    /// Explicit tuning settings, lowest-precedence layer first, each layer in typed order.
    pub entries: Vec<TuneEntry>,
}

impl TuneMap {
    /// Nothing set.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The value these entries give the slot `key` names, as the Vulkan resolver applies them: an
    /// entry applies to the slot when it names the same parameter with no qualifier or with the
    /// slot's own, and the one last in [`apply_order`] wins. An unqualified `key` is read from
    /// the unqualified entries alone. `None` when no entry applies (the levels below the config
    /// decide).
    pub fn value_for(&self, key: &str) -> Option<&str> {
        let (name, qual) = split_key(key);
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let (n, q) = split_key(&e.key);
                n == name && (q.is_none() || q == qual)
            })
            .max_by_key(|&(i, e)| apply_order(e, i))
            .map(|(_, e)| e.value.as_str())
    }

    /// Pin the tuning parameter `key` to `value` at [`TuneLevel::Code`], above every config layer:
    /// for code that pins a parameter on a config it built itself, so that neither a table row
    /// nor the file, the environment or the command line overrides it. Like every tuning entry,
    /// the key and value are checked by the Vulkan backend's resolver, not here.
    pub fn pin(&mut self, key: &str, value: &str) {
        self.entries.push(TuneEntry {
            key: key.to_string(),
            value: value.to_string(),
            level: TuneLevel::Code,
        });
    }
}

/// A tuning key split into its `family.param` name and its qualifier (`family.param@qualifier`),
/// the one split every reader of a key uses: [`check_key`], [`TuneMap::value_for`] and the Vulkan
/// resolver.
pub fn split_key(key: &str) -> (&str, Option<&str>) {
    match key.split_once('@') {
        Some((name, qual)) => (name, Some(qual)),
        None => (key, None),
    }
}

/// The order in which the user's tuning entries apply, for the entry at `index` of a
/// [`TuneMap`]: by level, then an unqualified key before a qualified one, then in list order. The
/// entry applied last wins. The Vulkan resolver sorts its user-level settings by this key, and
/// [`TuneMap::value_for`] picks by it, so the two cannot disagree.
pub fn apply_order(entry: &TuneEntry, index: usize) -> (TuneLevel, bool, usize) {
    (entry.level, split_key(&entry.key).1.is_some(), index)
}

/// Check a tuning key's shape: `family.param` or `family.param@qualifier`, each part made of
/// lowercase ASCII letters, digits and `_`, and not empty.
pub fn check_key(key: &str) -> Result<(), String> {
    let ident = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    };
    let (name, qual) = split_key(key);
    let ok = match name.split_once('.') {
        Some((family, param)) => ident(family) && ident(param) && qual.is_none_or(ident),
        None => false,
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "`{key}` is not a tuning key: expected `family.param` or `family.param@qualifier` \
             (lowercase letters, digits and `_`)"
        ))
    }
}

/// Parse the list grammar `INFR_TUNE` and `--set kernels.vulkan.tune=…` share:
/// `family.param[@qualifier]=value`, comma-separated. Spaces around items are ignored and an empty
/// item is skipped, so `""` is the empty list.
pub fn parse_list(raw: &str) -> Result<Vec<TuneEntry>, String> {
    parse_items(raw.split(','))
}

/// One `family.param[@qualifier]=value` per item.
fn parse_items<'a>(items: impl Iterator<Item = &'a str>) -> Result<Vec<TuneEntry>, String> {
    items
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|item| {
            let (key, value) = item
                .split_once('=')
                .ok_or_else(|| format!("`{item}`: expected `family.param=value`"))?;
            let (key, value) = (key.trim(), value.trim());
            check_key(key)?;
            if value.is_empty() {
                return Err(format!("`{key}`: empty value"));
            }
            Ok(TuneEntry {
                key: key.to_string(),
                value: value.to_string(),
                level: TuneLevel::default(),
            })
        })
        .collect()
}

impl ConfigValue for TuneMap {
    fn parse_set(raw: &str) -> Result<Self, String> {
        Ok(Self {
            entries: parse_list(raw)?,
        })
    }

    fn parse_array(items: &[String]) -> Result<Self, String> {
        Ok(Self {
            entries: parse_items(items.iter().map(String::as_str))?,
        })
    }

    fn to_display(&self) -> String {
        self.entries
            .iter()
            .map(|e| format!("{}={}", e.key, e.value))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn set_below(slot: &mut Option<Self>, rest: &str, raw: &str) -> Result<(), SetPathError> {
        check_key(rest).map_err(SetPathError::Value)?;
        let value = raw.trim();
        if value.is_empty() {
            return Err(SetPathError::Value(format!("`{rest}`: empty value")));
        }
        slot.get_or_insert_with(Self::default)
            .entries
            .push(TuneEntry {
                key: rest.to_string(),
                value: value.to_string(),
                level: TuneLevel::default(),
            });
        Ok(())
    }

    fn fold(slot: &mut Option<Self>, other: Self) {
        let map = slot.get_or_insert_with(Self::default);
        map.entries.extend(other.entries);
    }
}

/// Stamp a freshly parsed layer with its level: every tuning entry it holds. Each layer parser
/// calls this once, on its own layer, before the layers are folded.
pub fn stamp_layer(layer: &mut PartialConfig, level: TuneLevel) {
    if let Some(map) = &mut layer.kernels.vulkan.tune {
        for e in &mut map.entries {
            e.level = level;
        }
    }
}
