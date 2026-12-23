use super::*;
use infr_core::Backend;

#[path = "lib_tests/budget_probe.rs"]
mod budget_probe;
#[path = "lib_tests/buffer.rs"]
mod buffer;
#[path = "lib_tests/device_memory.rs"]
mod device_memory;
#[path = "lib_tests/device_select.rs"]
mod device_select;
#[path = "lib_tests/init.rs"]
mod init;
#[path = "lib_tests/kv.rs"]
mod kv;
#[path = "lib_tests/pacing.rs"]
mod pacing;
#[path = "lib_tests/staging.rs"]
mod staging;
#[path = "lib_tests/vram.rs"]
mod vram;
#[path = "lib_tests/vram_prof.rs"]
mod vram_prof;
