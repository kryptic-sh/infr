//! Prints a hash of each native-decode kernel's output, for comparing two builds or two drivers: a
//! decode change that must not move an output shows that here, on the device at hand. It asserts
//! only that each kernel ran (its zeroed output is no longer all zero) and gave finite values. It
//! judges no value against a reference, so a wrong decode that both sides share passes.
//!
//! One line per case: `DUMP kernel=.. format=.. rows=.. path=.. elems=.. fnv1a64=..`. The kernel
//! name is the one the call is expected to dispatch; it is not read back. `DUMP gemm=..` says
//! first whether the coopmat GEMM cases run, and `DUMP cases=N` ends a complete run: expect
//! `N = 66` with them and `N = 52` without.
//!
//! Covered: the formats in [`FORMATS`] (add one there, with its geometry and a seed, for another
//! decode), through the dense GEMV (not its `_res` builds), the expert GEMVs resident and paged
//! (paged at one row), the coopmat GEMM and, where the format has one, the embedding gather. The
//! inputs are seeded, so two runs see the same bytes.
//!
//! `INFR_DECODE_DUMP_DIR` (optional) also writes each case's raw output there, to size a
//! difference. `INFR_DECODE_DUMP_GEMM=0|1` (optional) overrides the choice of running the GEMM
//! cases, which by default run where the device reports the 16x16x16 f16 cooperative matrix.
//!
//! To compare the commit `<new>`, which has a decode change, with its parent on one device, run in
//! a checkout. Both trees get the new copy of this file and their own target directory (cargo can
//! otherwise reuse the other tree's build), and a side that fails leaves a line naming it, so it
//! never compares equal:
//!
//! ```text
//! mkdir -p ~/.cache && D=$(mktemp -d ~/.cache/decode-dump-XXXXXX) && echo $D && mkdir $D/old $D/new
//! git archive <new>~1 | tar -x -C $D/old
//! git archive <new> | tar -x -C $D/new
//! git show <new>:crates/infr-vulkan/tests/decode_output_dump.rs \
//!     > $D/old/crates/infr-vulkan/tests/decode_output_dump.rs
//! for s in old new; do
//!     if (cd $D/$s && INFR_DEV=Vulkan0 CARGO_TARGET_DIR=$D/$s/target cargo test -p infr-vulkan \
//!         --locked --test decode_output_dump -- --ignored --nocapture) > $D/$s.out 2>&1
//!     then grep -o 'DUMP .*' $D/$s.out > $D/$s.txt; tail -n 1 $D/$s.txt
//!     else echo "$s FAILED, see $D/$s.out" | tee $D/$s.txt
//!     fi
//! done
//! diff $D/old.txt $D/new.txt && echo SAME
//! ```
//!
//! To compare two drivers, run one build on both and diff the same way; drivers may differ in the
//! last bits.
use infr_core::backend::{Backend, Buffer, BufferUsage, COOPMAT_TILE_16};
use infr_core::DType;
use infr_vulkan::linear::pad_to_u32_align;
use infr_vulkan::pager::GpuPager;
use infr_vulkan::VulkanBackend;

/// The formats dumped, each with the seed of its weight bank.
const FORMATS: [(DType, u64); 7] = [
    (DType::Q1_0, 0x5e01),
    (DType::Pq1_0, 0x5e02),
    (DType::Tq1_0, 0x5e03),
    (DType::Ptq1_0, 0x5e04),
    (DType::Tq2_0, 0x5e05),
    (DType::Mxfp4, 0x5e06),
    (DType::Nvfp4, 0x5e07),
];

struct Rng(rngr::Lcg64);
impl Rng {
    fn byte(&mut self) -> u8 {
        (self.0.next_u64() >> 33) as u8
    }
}

/// `(elements per block, bytes per block, kernel name suffix)`.
fn geom(dt: DType) -> (usize, usize, &'static str) {
    match dt {
        DType::Mxfp4 => (32, 17, "mxfp4"),
        DType::Nvfp4 => (64, 36, "nvfp4"),
        DType::Tq1_0 => (256, 54, "tq1_0"),
        DType::Ptq1_0 => (128, 28, "ptq1_0"),
        DType::Tq2_0 => (256, 66, "tq2_0"),
        DType::Q1_0 => (128, 18, "q1_0"),
        DType::Pq1_0 => (64, 10, "pq1_0"),
        other => panic!("no geometry for {other:?}"),
    }
}

/// Seeded random blocks with small finite scales of both signs.
fn bank(dt: DType, n: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb, _) = geom(dt);
    let mut rng = Rng(rngr::Lcg64::new(seed));
    let mut out = Vec::new();
    for i in 0..n / epb {
        let mut b: Vec<u8> = (0..bpb).map(|_| rng.byte()).collect();
        let d = half::f16::from_f32(if i % 3 == 0 { -0.02 } else { 0.017 }).to_le_bytes();
        match dt {
            DType::Mxfp4 => b[0] = 122 + (rng.byte() & 3),
            DType::Nvfp4 => {
                for s in b.iter_mut().take(4) {
                    *s = 0x18 + (rng.byte() & 0x1F);
                }
            }
            DType::Tq1_0 => b[52..54].copy_from_slice(&d),
            DType::Ptq1_0 => b[26..28].copy_from_slice(&d),
            DType::Tq2_0 => b[64..66].copy_from_slice(&d),
            _ => b[0..2].copy_from_slice(&d),
        }
        out.extend(b);
    }
    out
}

/// 64-bit FNV-1a.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[test]
#[ignore = "prints output hashes to compare by hand; requires a Vulkan GPU"]
fn decode_output_dump() {
    let dir = std::env::var("INFR_DECODE_DUMP_DIR").ok();
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir).unwrap();
    }
    let be = VulkanBackend::new().unwrap();
    let gemm = match std::env::var("INFR_DECODE_DUMP_GEMM") {
        Err(std::env::VarError::NotPresent) => {
            be.capabilities().coopmat_f16 == Some(COOPMAT_TILE_16)
        }
        Ok(v) if v == "0" => false,
        Ok(v) if v == "1" => true,
        other => panic!("INFR_DECODE_DUMP_GEMM must be 0 or 1, not {other:?}"),
    };
    println!("DUMP gemm={}", u8::from(gemm));
    let cases = std::cell::Cell::new(0usize);
    // Prints the line of one case over the first `elems` f32 of `buf`.
    let emit = |kernel: String,
                dt: DType,
                rows: usize,
                path: &str,
                buf: &dyn Buffer,
                elems: usize| {
        let mut values = vec![0f32; elems];
        be.download(buf, bytemuck::cast_slice_mut(&mut values))
            .unwrap();
        let out: &[u8] = bytemuck::cast_slice(&values);
        assert!(
            values.iter().all(|v| v.is_finite()),
            "{kernel} {dt:?} {path}: an output value is not finite"
        );
        assert!(
            values.iter().any(|&v| v != 0.0),
            "{kernel} {dt:?} {path}: the output is all zero, so the kernel did not run"
        );
        println!(
            "DUMP kernel={kernel} format={dt:?} rows={rows} path={path} elems={elems} fnv1a64={:016x}",
            fnv1a(out)
        );
        if let Some(dir) = &dir {
            std::fs::write(format!("{dir}/{dt:?}_{path}_r{rows}.bin"), out).unwrap();
        }
        cases.set(cases.get() + 1);
    };
    let alloc = |bytes: &[u8], u: BufferUsage| {
        let b = be.alloc(bytes.len(), u).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    // Zeroed, so an output that stayed all zero shows a kernel that did not run.
    let out = |n: usize| alloc(&vec![0u8; n * 4], BufferUsage::Activations);
    let ids_of = |ids: &[u32]| alloc(bytemuck::cast_slice(ids), BufferUsage::Activations);

    for (dt, seed) in FORMATS {
        let (epb, bpb, s) = geom(dt);
        let (k, n, m, experts) = (768usize, 192usize, 96usize, 3usize);
        let stride = k * n;
        let w = bank(dt, experts * stride, seed);
        let wb = alloc(&pad_to_u32_align(&w), BufferUsage::Weights);
        let mut rng = Rng(rngr::Lcg64::new(7));
        let x: Vec<f32> = (0..m * k)
            .map(|_| (f32::from(rng.byte()) - 127.5) * 0.0041)
            .collect();
        let xb = alloc(bytemuck::cast_slice(&x), BufferUsage::Activations);

        if gemm {
            let padded = m.div_ceil(64) * 64;
            let c = out(padded * n);
            let c_off = out(padded * n);
            let rec = be.recorder().unwrap();
            rec.matmul_native(dt, xb.as_ref(), wb.as_ref(), c.as_ref(), m, k, n);
            let addr = wb.device_addr().unwrap();
            rec.matmul_native_off(dt, xb.as_ref(), addr, stride, c_off.as_ref(), m, k, n);
            rec.finish().unwrap();
            let name = format!("native_gemm_{s}");
            emit(name.clone(), dt, m, "gemm", c.as_ref(), m * n);
            emit(name, dt, m, "gemm_w_base", c_off.as_ref(), m * n);
        }

        for rows in [1usize, 4, 8] {
            let y = out(rows * n);
            let w_base = if rows == 1 { stride } else { 0 };
            let rec = be.recorder().unwrap();
            rec.linear_native(dt, wb.as_ref(), w_base, xb.as_ref(), y.as_ref(), rows, k, n);
            rec.finish().unwrap();
            emit(
                format!("native_{s}"),
                dt,
                rows,
                "gemv",
                y.as_ref(),
                rows * n,
            );
        }

        // Expert kernels on a resident bank. The multi-slot kernel reads `ids[row][slot]`, so its
        // ids hold one run of three per row.
        let rows = 4usize;
        let ids = ids_of(&[2, 0, 1]);
        let multi: Vec<u32> = (0..rows).flat_map(|_| [2u32, 0, 1]).collect();
        let multi_ids = ids_of(&multi);
        let y_id = out(rows * n);
        let y_idm = out(rows * experts * n);
        let rec = be.recorder().unwrap();
        rec.linear_native_id(
            dt,
            wb.as_ref(),
            ids.as_ref(),
            1,
            stride,
            xb.as_ref(),
            y_id.as_ref(),
            rows,
            k,
            n,
        );
        rec.linear_native_id_multi(
            dt,
            wb.as_ref(),
            multi_ids.as_ref(),
            experts,
            stride,
            xb.as_ref(),
            false,
            y_idm.as_ref(),
            k,
            n,
            rows,
        );
        rec.finish().unwrap();
        emit(
            format!("native_id_{s}"),
            dt,
            rows,
            "expert",
            y_id.as_ref(),
            rows * n,
        );
        emit(
            format!("native_idm_{s}"),
            dt,
            rows,
            "expert_multi",
            y_idm.as_ref(),
            rows * experts * n,
        );

        // Paged expert kernels, at one row. `ids`, `x` and `y` cover every row and slot.
        let (prows, slots) = (1usize, 2usize);
        let slot = stride / epb * bpb;
        let mut pager = GpuPager::new(&be, experts, 2, slot).unwrap();
        let staging = be.alloc_uninit(slot, BufferUsage::Staging).unwrap();
        for e in [2u32, 1] {
            let at = e as usize * slot;
            pager
                .ensure_resident(&be, staging.as_ref(), e, &w[at..at + slot])
                .unwrap();
        }
        pager.flush_lut(&be).unwrap();
        let paged_ids: Vec<u32> = (0..prows).flat_map(|_| [2u32, 1]).collect();
        let paged_ids = ids_of(&paged_ids);
        let y_paged = out(prows * n);
        let y_pagedm = out(prows * slots * n);
        let rec = be.recorder().unwrap();
        rec.linear_native_id_paged(
            dt,
            pager.arena_addr(),
            pager.slot_bytes() as u32,
            pager.lut_buffer(),
            paged_ids.as_ref(),
            1,
            0,
            xb.as_ref(),
            y_paged.as_ref(),
            prows,
            k,
            n,
        );
        rec.linear_native_id_multi_paged(
            dt,
            pager.arena_addr(),
            pager.slot_bytes() as u32,
            pager.lut_buffer(),
            paged_ids.as_ref(),
            slots,
            0,
            xb.as_ref(),
            false,
            y_pagedm.as_ref(),
            k,
            n,
            prows,
        );
        rec.finish().unwrap();
        emit(
            format!("native_id_{s}_paged"),
            dt,
            prows,
            "paged",
            y_paged.as_ref(),
            prows * n,
        );
        emit(
            format!("native_idm_{s}_paged"),
            dt,
            prows,
            "paged_multi",
            y_pagedm.as_ref(),
            prows * slots * n,
        );

        if matches!(dt, DType::Q1_0 | DType::Pq1_0 | DType::Ptq1_0) {
            let rows = 64usize;
            let tokens: Vec<u32> = (0..rows)
                .map(|i| ((i * 7) % (experts * n)) as u32)
                .collect();
            let tokens = ids_of(&tokens);
            let e = out(rows * k);
            let rec = be.recorder().unwrap();
            rec.embed_gather(dt, wb.as_ref(), tokens.as_ref(), e.as_ref(), rows, k, 1.5)
                .unwrap();
            rec.finish().unwrap();
            emit(
                format!("embed_gather_{s}"),
                dt,
                rows,
                "embed",
                e.as_ref(),
                rows * k,
            );
        }
    }
    println!("DUMP cases={}", cases.get());
}
