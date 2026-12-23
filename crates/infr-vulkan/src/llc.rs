//! `device.llc_bytes`: the GPU's last-level cache size (`docs/plan/26-cache-aware-gpu-sizing.md`).
//!
//! Vulkan reports no cache size, so the figure comes from, in order of what wins: a setting
//! (`INFR_TUNE`, config, command line), a tuning-table row holding the card's published figure,
//! or a measurement. A setting or row resolves at device open with every other parameter; the
//! measurement is settled the first time something reads the figure ([`VulkanBackend::llc`]),
//! from the kept file or, failing that, a sweep run then, so an open pays nothing for a figure
//! no decision reads.
//!
//! **The sweep** reads buffers of growing size, several times each, and times the reads: a
//! buffer that fits the cache is served from it after the first pass, one that does not streams
//! from memory. The effective cache size is where the read rate falls from the last cache level's
//! to the memory's ([`knee`]). The read is `bw_check.comp`'s `-DSWEEP` build, the same linear read
//! the placement probe (`uma_probe.rs`) and `bw_scan.comp` time.
//!
//! **The store** keeps the result beside the pipeline cache, in the infr cache directory, one
//! file per device and keyed by its driver version and name, sealed like every other file there
//! (`infr_core::kernel_cache::seal`), so the sweep runs once per device and driver. Deleting the
//! file ([`store_path`]) measures again at the next read. With `kernels.vulkan.pipeline_cache_disk
//! = false` the store is off with the pipeline cache: nothing is read or written, and every
//! process that reads the figure sweeps.

mod store;
mod sweep;

use std::path::Path;

use infr_core::config::Config;

#[cfg(doc)]
use sweep::knee;

use crate::tuning::resolve::TuningFile;
use crate::tuning::{DeviceFacts, TuningReport};
use crate::VulkanBackend;

pub(crate) use store::store_dir;
use store::{load, save, store_path};

/// The tuning parameter this module settles.
pub(crate) const KEY: &str = "device.llc_bytes";

/// `device.llc_bytes` and where it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlcFigure {
    /// The figure in bytes, `Some(0)` when it is not known; `None` when a device listing, which
    /// does not open the device, cannot tell: the figure has not been measured yet, or the
    /// tuning does not resolve.
    pub bytes: Option<u64>,
    /// Where it came from, as `infr tune show` words it: the setting or row, or the measurement.
    pub source: String,
}

/// The setting or row that gives `device.llc_bytes` in `report`, if one does: a source other
/// than the default.
fn set_by(report: &TuningReport) -> Option<(u64, String)> {
    let p = report.params.iter().find(|p| p.key == KEY)?;
    if p.is_default() {
        return None;
    }
    let bytes = if p.value.eq_ignore_ascii_case("max") {
        u64::MAX
    } else {
        p.value
            .parse()
            .expect("device.llc_bytes resolves to an integer or \"max\"")
    };
    Some((bytes, p.source.clone()))
}

/// The kept figure for this device under `store`, worded as a source.
fn kept(store: Option<&Path>, facts: &DeviceFacts) -> Option<(u64, String)> {
    let dir = store?;
    let bytes = load(dir, facts)?;
    Some((
        bytes,
        format!(
            "measured by the bandwidth sweep, kept in {}",
            store_path(dir, facts).display()
        ),
    ))
}

/// The order the figure settles in: a setting or row, else the kept measurement, else `measure`.
/// Each later source is consulted only when every earlier one gave nothing.
fn settle(
    set: Option<(u64, String)>,
    kept: impl FnOnce() -> Option<(u64, String)>,
    measure: impl FnOnce() -> (u64, String),
) -> LlcFigure {
    let (bytes, source) = set.or_else(kept).unwrap_or_else(measure);
    LlcFigure {
        bytes: Some(bytes),
        source,
    }
}

/// The figure a device listing prints for an unopened device with `facts`: a setting, a row or
/// a kept measurement, else not measured yet. Never measures. `file` is the user's tuning file,
/// read once for the whole listing ([`crate::tuning::resolve::read_tuning_file`]), whose own
/// warnings the listing gives once ([`crate::tuning::resolve::check_file`]) rather than once per
/// device.
pub(crate) fn listed(
    facts: &DeviceFacts,
    cfg: &Config,
    file: &std::result::Result<Option<TuningFile>, String>,
) -> LlcFigure {
    let not_resolved = |e: &str| LlcFigure {
        bytes: None,
        source: format!("not known: the tuning does not resolve ({e})"),
    };
    let report = match file {
        Ok(file) => {
            match crate::tuning::resolve::resolve_with_file_quiet(facts, cfg, file.as_ref()) {
                Ok(r) => r.report,
                Err(e) => return not_resolved(&e),
            }
        }
        Err(e) => return not_resolved(e),
    };
    match set_by(&report).or_else(|| kept(store_dir(cfg).as_deref(), facts)) {
        Some((bytes, source)) => LlcFigure {
            bytes: Some(bytes),
            source,
        },
        None => LlcFigure {
            bytes: None,
            source: "not measured yet (`infr tune show` measures it)".to_string(),
        },
    }
}

impl VulkanBackend {
    /// `device.llc_bytes`, settled on the first call: a setting or row, else the kept
    /// measurement, else a bandwidth sweep run now, kept only when it found a knee over every
    /// size the device's fixed limits allow. Every later call returns the same figure. A sweep
    /// that cannot run, or whose buffer is not in device-local memory, gives 0 (not known) for
    /// this process and keeps nothing, so a later process tries again.
    ///
    /// Call it at a quiet point: after the device opens, or before or between forwards, never
    /// while a forward's segments are in flight. Every segment's GPU time is added to one
    /// backend-wide counter that both the submit splitter's clock and the sweep read as a
    /// difference: a sweep inside a forward's window is charged to that forward, skewing the
    /// splitter's learned throughput, and a forward completing inside the sweep's window is
    /// charged to the sweep, lowering the rate it measures. While it runs (up to about a second,
    /// on an integrated GPU) every other caller blocks here.
    pub fn llc(&self) -> &LlcFigure {
        self.shared.llc.get_or_init(|| {
            let report = &self.shared.tuning_report;
            let store = self.shared.llc_store.as_deref();
            settle(
                set_by(report),
                || kept(store, &report.device),
                || self.measure_llc(store, &report.device),
            )
        })
    }

    /// The tuning report with `device.llc_bytes` settled ([`Self::llc`]), which may run the
    /// sweep: what `infr tune show` prints. Its hash is [`Self::tuning_report`]'s, since a
    /// measured figure is not hashed.
    pub fn tuning_report_measured(&self) -> TuningReport {
        let mut report = self.shared.tuning_report.clone();
        if set_by(&report).is_none() {
            let f = self.llc();
            report.settle(KEY, &f.bytes.unwrap_or(0).to_string(), &f.source);
        }
        report
    }

    /// Sweep, keep the figure in `store`, and word where it came from.
    fn measure_llc(&self, store: Option<&Path>, facts: &DeviceFacts) -> (u64, String) {
        let sweep = match self.sweep_llc() {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("[infr] vulkan: {KEY}: the bandwidth sweep did not run: {e}");
                return (
                    0,
                    format!("not known: the bandwidth sweep did not run ({e})"),
                );
            }
        };
        let bytes = sweep.llc_bytes();
        let kept = match (sweep.to_keep(), store) {
            (Err(why), _) => {
                tracing::warn!(
                    "[infr] vulkan: {KEY}: {why}; {bytes} holds for this process only, and a \
                     later one measures again"
                );
                why.to_string()
            }
            (Ok(keep), Some(d)) => match save(d, facts, keep) {
                Ok(()) => format!("kept in {}", store_path(d, facts).display()),
                Err(e) => format!("not kept: {e}"),
            },
            (Ok(_), None) => "not kept: the disk store is off or unavailable".to_string(),
        };
        let source = format!(
            "measured by the bandwidth sweep: {}, {kept}",
            sweep.describe()
        );
        tracing::info!("[infr] vulkan: {KEY} = {bytes}: {source}");
        (bytes, source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::store::tests::facts;
    use super::sweep::sweep_sizes;
    use super::sweep::tests::{within_a_step, MIB};

    #[test]
    fn the_figure_settles_on_a_setting_then_the_kept_file_then_a_sweep() {
        let no_kept = || -> Option<(u64, String)> { panic!("read the kept file past a setting") };
        let no_sweep = || -> (u64, String) { panic!("swept past a setting or a kept file") };
        let row = "device row amd-proprietary-rx7900xtx-llc".to_string();
        assert_eq!(
            settle(Some((96 << 20, row.clone())), no_kept, no_sweep),
            LlcFigure {
                bytes: Some(96 << 20),
                source: row
            }
        );
        assert_eq!(
            settle(None, || Some((5, "kept".to_string())), no_sweep),
            LlcFigure {
                bytes: Some(5),
                source: "kept".to_string()
            }
        );
        let mut swept = false;
        let f = settle(
            None,
            || None,
            || {
                swept = true;
                (7, "swept".to_string())
            },
        );
        assert!(swept);
        assert_eq!(f.bytes, Some(7));
    }

    /// The rows among `rows` that set `device.llc_bytes` and match on a fact `listing_facts`
    /// does not read as an open does (the subgroup range), by id: `infr devices` could list
    /// another figure for them than an open settles.
    fn rows_a_listing_misreads(rows: &[crate::tuning::table::Row]) -> Vec<String> {
        rows.iter()
            .filter(|r| r.params.iter().any(|(k, _)| k == KEY))
            .filter(|r| r.matcher.subgroup_min.is_some() || r.matcher.subgroup_max.is_some())
            .map(|r| r.id.clone())
            .collect()
    }

    #[test]
    fn rows_giving_the_figure_match_only_on_listed_facts() {
        let builtin = crate::tuning::table::builtin();
        assert!(
            builtin
                .iter()
                .any(|r| r.params.iter().any(|(k, _)| k == KEY)),
            "no row gives the figure, so the check below checks nothing"
        );
        assert_eq!(rows_a_listing_misreads(builtin), Vec::<String>::new());
        // The check can fail: a row keyed on the subgroup range is caught.
        let planted = crate::tuning::table::parse(
            r#"
[[row]]
id = "planted"
match = { vendor = "amd", subgroup_min = 32 }
params = { "device.llc_bytes" = 1 }
"#,
            "planted",
        )
        .unwrap();
        assert_eq!(
            rows_a_listing_misreads(&planted),
            vec!["planted".to_string()]
        );
    }

    #[test]
    fn a_listing_never_measures() {
        let mut off = Config::default();
        off.kernels.vulkan.pipeline_cache_disk = false;
        // A row: the published figure.
        let xtx = crate::tuning::tests::fixture("rx7900xtx-amdwin");
        let f = listed(&xtx, &off, &Ok(None));
        assert_eq!(f.bytes, Some(96 << 20));
        assert_eq!(f.source, "device row amd-proprietary-rx7900xtx-llc");
        // No row and nothing kept: not measured yet, and nothing ran to find out.
        let f = listed(&facts(), &off, &Ok(None));
        assert_eq!(f.bytes, None);
        assert!(f.source.contains("infr tune show"), "{}", f.source);
        // A setting.
        let mut set = off.clone();
        set.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::tune::TuneEntry {
                level: infr_core::config::TuneLevel::Env,
                key: KEY.to_string(),
                value: "12345".to_string(),
            });
        assert_eq!(listed(&facts(), &set, &Ok(None)).bytes, Some(12345));
    }

    /// The sweep on a real device, through the lazy path, with every row that gives the figure
    /// bypassed and the store off, so it must measure: run on the device `INFR_DEV` names.
    ///
    ///   INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib llc::tests::llc_sweep -- \
    ///     --ignored --nocapture
    #[test]
    #[ignore = "requires a Vulkan GPU (last-level cache sweep)"]
    fn llc_sweep() {
        let mut cfg = infr_testkit::env_device_config();
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        // The sweep has to run, so a tuning file row that sets the figure must not decide it.
        cfg.kernels.vulkan.tuning.file = None;
        cfg.kernels.vulkan.tuning.disable = crate::tuning::table::builtin()
            .iter()
            .filter(|r| r.params.iter().any(|(k, _)| k == KEY))
            .map(|r| r.id.clone())
            .collect();
        let Some(be) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        let d = &be.tuning_report().device;
        println!("device: {} ({}, {:?})", d.name, d.arch, d.driver);
        // Opening settles nothing and sweeps nothing.
        assert!(be.shared.llc.get().is_none(), "the open settled the figure");
        let peak = infr_core::backend::DeviceMemory::activation_peak(&be);
        let f = be.llc();
        println!("{f:?}");
        assert!(
            f.source.starts_with("measured by the bandwidth sweep: ")
                && f.source
                    .ends_with("not kept: the disk store is off or unavailable"),
            "{}",
            f.source
        );
        assert_eq!(be.llc(), f, "a second read settles again");
        assert_eq!(
            infr_core::backend::DeviceMemory::activation_peak(&be),
            peak,
            "the sweep charged the activations"
        );
        let measured = be.tuning_report_measured();
        assert_eq!(measured.hash(), be.tuning_report().hash());

        // One read of the caps for the check below: the sweep reads them itself before it
        // allocates, and `caps.live` moves with load, so a read after the sweep could see another
        // live cap than the one that cut it short.
        let caps = be.sweep_caps();
        let sweep = be.sweep_llc().expect("the sweep runs");
        for p in &sweep.points {
            println!(
                "  {:>12} B  {:>9.2} MiB  {:>8.1} GB/s",
                p.bytes,
                p.bytes as f64 / MIB,
                p.gbs
            );
        }
        println!("{}", sweep.describe());
        println!("{caps:?}, read up to the fixed cap: {}", sweep.full);
        assert_eq!(
            sweep.points.len(),
            sweep_sizes(caps.fixed.min(caps.live)).len()
        );
        assert!(sweep
            .points
            .iter()
            .all(|p| p.gbs.is_finite() && p.gbs > 0.0));
        let k = sweep
            .knee
            .expect("a knee on every device this runs on so far");
        // The knee against the published figure, where a row covers this card (the rows the
        // sweep above bypassed). Every other card's figure is still owed. Only the device rows
        // set the key, one per card and driver, so at most one matches a device today; the pick
        // is resolution's — the later of two equally specific rows wins.
        let published = crate::tuning::table::builtin()
            .iter()
            .filter(|r| r.matcher.matches(d))
            .filter(|r| r.params.iter().any(|(key, _)| key == KEY))
            .max_by_key(|r| (r.matcher.is_device(), r.matcher.fields()))
            .and_then(|r| r.params.iter().find(|(key, _)| key == KEY).map(|(_, v)| v))
            .map(|v| v.parse::<u64>().expect("a byte count"));
        match published {
            Some(want) => assert!(
                within_a_step(k.bytes, want as f64),
                "knee at {} MiB, the published figure is {} MiB",
                k.bytes as f64 / MIB,
                want as f64 / MIB
            ),
            None => println!("no built-in row gives {KEY} on this device: the knee is unchecked"),
        }
    }

    #[test]
    fn set_by_parses_max_and_numeric_values_without_panicking() {
        let facts = DeviceFacts {
            name: "Synthetic GPU".to_string(),
            vendor_id: 0x1002,
            device_id: 0x0001,
            driver: Some("MESA_RADV".to_string()),
            driver_version: 1,
            arch: "Other",
            integrated: false,
            compute_units: 16,
            subgroup_min: 32,
            subgroup_max: 64,
            wave64: false,
            max_shared_memory: 65536,
            matrix_units: false,
            dot_accelerated: false,
        };
        let resolve = |raw: Option<&str>| {
            let mut cfg = Config::default();
            if let Some(val) = raw {
                cfg.kernels
                    .vulkan
                    .tune
                    .entries
                    .push(infr_core::config::TuneEntry {
                        key: KEY.to_string(),
                        value: val.to_string(),
                        level: infr_core::config::TuneLevel::Env,
                    });
            }
            crate::tuning::resolve::resolve_with(&facts, &cfg, &[], None)
                .expect("resolves")
                .report
        };

        assert_eq!(set_by(&resolve(None)), None);
        assert_eq!(
            set_by(&resolve(Some("max"))),
            Some((u64::MAX, format!("env INFR_TUNE ({KEY})")))
        );
        assert_eq!(
            set_by(&resolve(Some("18446744073709551615"))),
            Some((u64::MAX, format!("env INFR_TUNE ({KEY})")))
        );
        assert_eq!(
            set_by(&resolve(Some("0"))),
            Some((0, format!("env INFR_TUNE ({KEY})")))
        );
        assert_eq!(
            set_by(&resolve(Some("33554432"))),
            Some((33_554_432, format!("env INFR_TUNE ({KEY})")))
        );
    }
}
