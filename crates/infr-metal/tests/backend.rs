//! Backend-plumbing tests: device init + buffer memory roundtrip.
//!
//! macOS-only, `#[ignore]`d (needs a real Metal device) — run with
//! `cargo test -p infr-metal -- --include-ignored`.
#![cfg(target_os = "macos")]

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc};
use infr_metal::MetalBackend;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[test]
#[ignore = "requires a Metal GPU"]
fn buffer_upload_download_roundtrip() {
    let be = MetalBackend::new().expect("open metal backend");
    let data: Vec<u8> = (0..1024u32).map(|i| (i.wrapping_mul(7)) as u8).collect();
    let buf = be.alloc(data.len(), BufferUsage::Weights).expect("alloc");
    be.upload(buf.as_ref(), &data).expect("upload");
    let mut back = vec![0u8; data.len()];
    be.download(buf.as_ref(), &mut back).expect("download");
    assert_eq!(data, back, "downloaded bytes must equal uploaded bytes");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn backend_reports_metal_name() {
    let be = MetalBackend::new().expect("open metal backend");
    assert_eq!(be.name(), "metal");
    assert!(!be.capabilities().name.is_empty(), "device name populated");
    assert_eq!(
        be.capabilities().exl3,
        infr_core::Exl3Weights::DenseF16Unpadded
    );
}

/// A buffer Metal cannot make is an error naming its size. A request past the device's
/// maximum buffer length used to come back as a nil `MTLBuffer` that `alloc` zero-filled
/// through, crashing the process instead of failing the call.
#[test]
#[ignore = "requires a Metal GPU"]
fn an_impossible_allocation_is_an_error_naming_its_size() {
    let be = MetalBackend::new().expect("open metal backend");
    // 1 PiB: past any device's maximum buffer length.
    let bytes = 1usize << 50;
    for (what, res) in [
        ("alloc", be.alloc(bytes, BufferUsage::Activations)),
        (
            "alloc_uninit",
            be.alloc_uninit(bytes, BufferUsage::Activations),
        ),
    ] {
        let err = match res {
            Ok(_) => panic!("{what} of {bytes} bytes succeeded"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains(&bytes.to_string()), "{what}: {err}");
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn a_short_frequency_table_is_refused_at_compile() {
    let be = MetalBackend::new().expect("open metal backend");
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![8], DType::F32));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let freq_factors = g.input(TensorDesc::new(vec![3], DType::F32));
    let dst = g.output(TensorDesc::new(vec![8], DType::F32));
    g.push(Op::Rope {
        x,
        positions,
        dst,
        rows: 1,
        n_head: 1,
        head_dim: 8,
        rope_dim: 8,
        theta: 1e4,
        freq_factors: Some(freq_factors),
        neox: false,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    let err = match be.compile(&g) {
        Ok(_) => panic!("a 3-element table for 4 pairs compiled"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("its frequency table holds 3"), "{err}");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn a_buffer_of_another_metal_backend_is_refused() {
    let mine = MetalBackend::new().expect("open metal backend");
    let theirs = MetalBackend::new().expect("open metal backend");
    let foreign = theirs.alloc(16, BufferUsage::Activations).expect("alloc");
    let own = mine.alloc(16, BufferUsage::Activations).expect("alloc");

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![4], DType::F32));
    let y = g.output(TensorDesc::new(vec![4], DType::F32));
    g.push(Op::Add {
        a: x,
        b: x,
        dst: y,
        n: 4,
    });
    let plan = mine.compile(&g).expect("compile");
    let mut bindings = Bindings::new();
    bindings.bind(x, foreign.as_ref()).bind(y, own.as_ref());

    for (what, res) in [
        ("upload", mine.upload(foreign.as_ref(), &[0; 16])),
        ("download", mine.download(foreign.as_ref(), &mut [0; 16])),
        ("execute", mine.execute(plan.as_ref(), &bindings)),
        (
            "execute_chain",
            mine.execute_chain(plan.as_ref(), &bindings, 2).map(|_| ()),
        ),
    ] {
        let err = res.expect_err(what).to_string();
        assert!(err.contains("another MetalBackend"), "{what}: {err}");
    }
}

/// An upload and a download of one buffer on two threads run one after the other, so a download
/// sees one upload whole.
///
/// Without the lock the two copies overlap: the buffer is large, the writer copies the whole time
/// the reader is reading, and both start together.
#[test]
#[ignore = "requires a Metal GPU"]
fn a_download_never_sees_half_an_upload() {
    const DOWNLOADS: usize = 200;
    let be = MetalBackend::new().expect("open metal backend");
    let len = 1 << 25;
    let buf = be.alloc(len, BufferUsage::Activations).expect("alloc");
    // Built up front, so the writer spends its time uploading and not filling its source.
    let patterns = [vec![1u8; len], vec![2u8; len]];
    be.upload(buf.as_ref(), &patterns[0]).expect("upload");
    let start = Barrier::new(2);
    let done = AtomicBool::new(false);
    let uploads = AtomicUsize::new(0);
    let (mut torn, mut uploaded, mut downloaded) = (0, 0, Ok(()));
    std::thread::scope(|s| {
        s.spawn(|| {
            start.wait();
            for pattern in patterns.iter().cycle() {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                be.upload(buf.as_ref(), pattern).expect("upload");
                uploads.fetch_add(1, Ordering::Relaxed);
                // The lock is not fair: let the reader take it.
                std::thread::yield_now();
            }
        });
        let mut back = vec![0u8; len];
        start.wait();
        let before = uploads.load(Ordering::Relaxed);
        // Nothing here panics before `done` is set, or the writer would never stop.
        for _ in 0..DOWNLOADS {
            downloaded = be.download(buf.as_ref(), &mut back);
            if downloaded.is_err() {
                break;
            }
            if patterns.iter().all(|p| *p != back) {
                torn += 1;
            }
        }
        uploaded = uploads.load(Ordering::Relaxed) - before;
        done.store(true, Ordering::Relaxed);
    });
    downloaded.expect("download");
    assert_eq!(torn, 0, "downloads that held parts of two uploads");
    assert!(uploaded > 0, "the writer never ran between the downloads");
}
