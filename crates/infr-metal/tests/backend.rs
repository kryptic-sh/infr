//! Backend-plumbing tests: device init + buffer memory roundtrip.
//!
//! macOS-only, `#[ignore]`d (needs a real Metal device) — run with
//! `cargo test -p infr-metal -- --include-ignored`.
#![cfg(target_os = "macos")]

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc};
use infr_metal::MetalBackend;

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
}

/// B109: a buffer Metal cannot make is an error naming its size. A request past the device's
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
