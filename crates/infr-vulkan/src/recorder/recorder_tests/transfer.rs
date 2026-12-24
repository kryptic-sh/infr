//! Copies and fills that do not fit their buffers.

use super::*;

/// One transfer, recorded.
type Record<'a> = &'a dyn Fn(&Recorder<'_>);

#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_copy_or_fill_that_does_not_fit_fails_the_recording() {
    let be = be_with(|_| {});
    let buf = || be.alloc(64, BufferUsage::Activations).unwrap();
    let (a, b) = (buf(), buf());
    let (a, b) = (a.as_ref(), b.as_ref());
    let run = |record: Record| {
        let rec = be.recorder().unwrap();
        record(&rec);
        rec.finish()
    };
    run(&|rec| {
        rec.zero(a, 16);
        // An empty fill is not recorded, and so not counted.
        let recorded = rec.dispatches();
        rec.zero(a, 0);
        assert_eq!(rec.dispatches(), recorded);
        rec.copy(a, 0, b, 0, 64);
        rec.copy(a, 0, a, 32, 32);
        rec.tap_copy(a, b, 64);
    })
    .expect("transfers that fit must run");
    let refused: [(&str, Record); 8] = [
        ("zero: 68 bytes into", &|rec| rec.zero(a, 17)),
        // Four bytes an element: the length in bytes would wrap to 4.
        ("zero:", &|rec| rec.zero(a, usize::MAX / 4 + 2)),
        ("bytes out of", &|rec| rec.copy(a, 4, b, 0, 64)),
        ("bytes into", &|rec| rec.copy(a, 0, b, 4, 64)),
        ("bytes into", &|rec| rec.copy(a, 0, b, usize::MAX, 4)),
        ("bytes out of", &|rec| rec.copy(a, usize::MAX, b, 0, 4)),
        ("overlapping", &|rec| rec.copy(a, 0, a, 16, 32)),
        ("bytes out of", &|rec| rec.tap_copy(a, b, 68)),
    ];
    for (why, record) in refused {
        let e = run(record).expect_err("recorded").to_string();
        assert!(e.contains(why), "{e}");
    }
}
