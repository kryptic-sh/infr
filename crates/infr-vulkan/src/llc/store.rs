//! The file a measured figure is kept in: one per device, sealed and keyed by its driver.

use std::path::{Path, PathBuf};

use infr_core::config::Config;
use infr_core::kernel_cache::{seal, unseal, write_sealed, Rejected};

use crate::tuning::DeviceFacts;

/// The store's producer magic and layout version. A change to how the sweep measures bumps it,
/// so a figure taken the old way is measured again.
const STORE_MAGIC: [u8; 8] = *b"INFRLLC1";

/// The store's file for a device: one per PCI vendor and device id, with a hash of the device
/// name because two cards can share an id (0x744c is the RX 7900 XT and XTX), and the key that
/// tells them apart cannot be read before the file is found.
pub(crate) fn store_path(dir: &Path, facts: &DeviceFacts) -> PathBuf {
    dir.join(format!(
        "vk-llc-{:08x}-{:08x}-{:016x}.bin",
        facts.vendor_id,
        facts.device_id,
        infr_core::kernel_cache::fnv1a(facts.name.as_bytes())
    ))
}

/// What makes a kept figure stale: another driver version, or another device behind the same ids.
fn store_key(facts: &DeviceFacts) -> Vec<u8> {
    let mut key = facts.driver_version.to_le_bytes().to_vec();
    key.extend_from_slice(facts.name.as_bytes());
    key
}

/// The byte count in a store file's payload, or why it is not one. A zero is not a figure: it
/// reads back as "not known", so a later process would neither use it nor sweep.
fn stored_figure(payload: &[u8]) -> std::result::Result<u64, &'static str> {
    let bytes: [u8; 8] = payload
        .try_into()
        .map_err(|_| "its payload is not a byte count")?;
    match u64::from_le_bytes(bytes) {
        0 => Err("its payload is not a positive figure"),
        bytes => Ok(bytes),
    }
}

/// Remove a store file that cannot be read, warning if the removal fails.
fn discard(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        tracing::warn!(
            "[infr] vulkan: could not remove the damaged {}: {e}",
            path.display()
        );
    }
}

/// The figure kept for this device and driver under `dir`, or `None` when there is none (no
/// file, or another driver behind the same path). A file that cannot be read, or whose payload
/// is not a positive figure, is removed, so a damaged one does not make every later process
/// sweep.
pub(crate) fn load(dir: &Path, facts: &DeviceFacts) -> Option<u64> {
    let path = store_path(dir, facts);
    let data = std::fs::read(&path).ok()?;
    match unseal(&data, STORE_MAGIC, &store_key(facts)) {
        Ok(payload) => match stored_figure(payload) {
            Ok(bytes) => Some(bytes),
            Err(why) => {
                tracing::warn!(
                    "[infr] vulkan: discarding the store {}: {why}",
                    path.display()
                );
                discard(&path);
                None
            }
        },
        Err(Rejected::Key) => None,
        Err(Rejected::Malformed | Rejected::Checksum) => {
            discard(&path);
            None
        }
    }
}

/// Keep `llc_bytes` for this device and driver under `dir`.
pub(crate) fn save(dir: &Path, facts: &DeviceFacts, llc_bytes: u64) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let bytes = seal(STORE_MAGIC, &store_key(facts), &llc_bytes.to_le_bytes())?;
    write_sealed(&store_path(dir, facts), &bytes)
}

/// The infr cache directory the figure is kept in, `None` when the store is off.
pub(crate) fn store_dir(cfg: &Config) -> Option<PathBuf> {
    cfg.kernels
        .vulkan
        .pipeline_cache_disk
        .then(infr_core::kernel_cache::cache_dir)
        .flatten()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::llc) fn facts() -> DeviceFacts {
        crate::tuning::tests::fixture("raphael-igpu-amdwin")
    }

    /// A store directory of one test's own, removed with the one file the tests write in it.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("infr-llc-test-{}-{tag}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let file = store_path(&self.0, &facts());
            if file.exists() {
                if let Err(e) = std::fs::remove_file(&file) {
                    eprintln!("note: could not remove {}: {e}", file.display());
                }
            }
            if let Err(e) = std::fs::remove_dir(&self.0) {
                eprintln!("note: could not remove {}: {e}", self.0.display());
            }
        }
    }

    #[test]
    fn store_round_trips_and_is_keyed_by_driver_and_name() {
        let dir = Scratch::new("round-trip");
        let f = facts();
        assert_eq!(load(&dir.0, &f), None);
        save(&dir.0, &f, 2 << 20).unwrap();
        assert_eq!(load(&dir.0, &f), Some(2 << 20));

        let newer = DeviceFacts {
            driver_version: f.driver_version + 1,
            ..f.clone()
        };
        assert_eq!(load(&dir.0, &newer), None);
        let renamed = DeviceFacts {
            name: format!("{} (another)", f.name),
            ..f.clone()
        };
        // Two cards can share PCI ids (0x744c is the RX 7900 XT and XTX): the name is in the
        // path, so they cannot overwrite each other's figure.
        assert_ne!(store_path(&dir.0, &renamed), store_path(&dir.0, &f));
        assert_eq!(load(&dir.0, &renamed), None);
        // Another device id is another file.
        let other = DeviceFacts {
            device_id: f.device_id + 1,
            ..f.clone()
        };
        assert_ne!(store_path(&dir.0, &other), store_path(&dir.0, &f));
    }

    #[test]
    fn a_damaged_store_is_removed() {
        let dir = Scratch::new("damaged");
        let f = facts();
        save(&dir.0, &f, 2 << 20).unwrap();
        let path = store_path(&dir.0, &f);
        let mut data = std::fs::read(&path).unwrap();
        *data.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &data).unwrap();
        assert_eq!(load(&dir.0, &f), None);
        assert!(!path.exists());
    }

    /// A store that is not this producer's file, or whose payload is not a byte count, is
    /// removed like a damaged one: left in place, it would make every later process sweep.
    #[test]
    fn a_store_that_cannot_be_read_is_removed() {
        let dir = Scratch::new("unreadable");
        let f = facts();
        let path = store_path(&dir.0, &f);
        let wrong_length = seal(STORE_MAGIC, &store_key(&f), &7u32.to_le_bytes()).unwrap();
        for data in [b"not a sealed store".to_vec(), wrong_length] {
            std::fs::write(&path, &data).unwrap();
            assert_eq!(load(&dir.0, &f), None);
            assert!(!path.exists(), "an unreadable store was left in place");
        }
    }

    /// A store sealed with a zero payload is not a figure: left in place, every later process
    /// would read `Some(0)` ("not known") and never sweep again.
    #[test]
    fn a_zero_store_is_removed() {
        let dir = Scratch::new("zero");
        let f = facts();
        let path = store_path(&dir.0, &f);
        let zero = seal(STORE_MAGIC, &store_key(&f), &0u64.to_le_bytes()).unwrap();
        std::fs::write(&path, &zero).unwrap();
        assert_eq!(load(&dir.0, &f), None);
        assert!(!path.exists(), "a zero store was left in place");
    }
}
