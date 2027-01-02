//! `lower_op`'s arms for the dense and strided copies.

use super::*;
use infr_core::DType;

#[derive(Debug, PartialEq, Eq)]
enum CopyPlan {
    CastF32ToF16 {
        n: usize,
        dst_off: usize,
    },
    Bytes {
        src_off_bytes: usize,
        dst_off_bytes: usize,
        len_bytes: usize,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum CopyStridedPlan {
    Word {
        rows: usize,
        n_words: usize,
        src_off_words: usize,
        src_stride_words: usize,
        dst_off_words: usize,
        dst_stride_words: usize,
    },
    ByteRows {
        rows: usize,
        src_off_bytes: usize,
        src_stride_bytes: usize,
        dst_off_bytes: usize,
        dst_stride_bytes: usize,
        len_bytes: usize,
    },
}

fn plan_copy(sdt: DType, ddt: DType, src_off: u32, dst_off: u32, n: u32) -> Result<CopyPlan> {
    if matches!(sdt, DType::F32) && matches!(ddt, DType::F16) {
        // Cross-dtype cast-copy (llama4's NoPE Q/K → the f16 rope scratch, unroped/
        // unnormed on those layers — see seam/runner/attention.rs): a raw byte copy would
        // corrupt values (f32 is 2x f16's width), so cast element-wise instead (reuses WriteKv's
        // f32→f16 kernel). `store_f16` has no source offset — every in-tree caller of a cross-dtype
        // Copy extracts a whole row range (`src_off == 0`). A structurally-valid IR with a
        // nonzero source offset is unsupported here, not a bug: return a recoverable error
        // (the seam falls back) rather than aborting the process like the sibling shape guards.
        if src_off != 0 {
            return Err(be(
                "vulkan adapter: cross-dtype Copy needs src_off==0 (store_f16 has no source offset)",
            ));
        }
        return Ok(CopyPlan::CastF32ToF16 {
            n: n as usize,
            dst_off: dst_off as usize,
        });
    }
    if sdt != ddt {
        // A byte copy between different dtypes reinterprets bits (an f16 row would land
        // in an f32 buffer at half width); only F32→F16 has a converting kernel.
        return Err(be(format!(
            "vulkan adapter: Op::Copy {sdt:?}→{ddt:?} has no conversion kernel (only \
             F32→F16, or a same-dtype copy)"
        )));
    }
    // IR offsets/counts are in ELEMENTS; the recorder copy takes BYTES.
    let eb = dense_elem_bytes("Op::Copy", sdt)?;
    Ok(CopyPlan::Bytes {
        src_off_bytes: src_off as usize * eb,
        dst_off_bytes: dst_off as usize * eb,
        len_bytes: n as usize * eb,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "all fields of Op::CopyStrided plus source and destination dtypes"
)]
fn plan_copy_strided(
    sdt: DType,
    ddt: DType,
    src_off: u32,
    src_stride: u32,
    dst_off: u32,
    dst_stride: u32,
    rows: u32,
    n: u32,
) -> Result<CopyStridedPlan> {
    if sdt != ddt {
        return Err(be(format!(
            "vulkan adapter: Op::CopyStrided {sdt:?}→{ddt:?} requires matching dtypes"
        )));
    }
    let eb = dense_elem_bytes("Op::CopyStrided", sdt)?;
    let (rows_, n_) = (rows as usize, n as usize);
    let (so, ss, do_, ds) = (
        src_off as usize,
        src_stride as usize,
        dst_off as usize,
        dst_stride as usize,
    );
    // One compute dispatch when everything is u32-word aligned (f32 always; f16 when the
    // element counts are even) — the per-row copy loop recorded `rows` vkCmdCopyBuffer +
    // hazard checks per split op (thousands per prefill chunk), dwarfing the bytes moved.
    let word_ok = [so * eb, ss * eb, do_ * eb, ds * eb, n_ * eb]
        .iter()
        .all(|b| b % 4 == 0);
    if word_ok {
        Ok(CopyStridedPlan::Word {
            rows: rows_,
            n_words: n_ * eb / 4,
            src_off_words: so * eb / 4,
            src_stride_words: ss * eb / 4,
            dst_off_words: do_ * eb / 4,
            dst_stride_words: ds * eb / 4,
        })
    } else {
        Ok(CopyStridedPlan::ByteRows {
            rows: rows_,
            src_off_bytes: so * eb,
            src_stride_bytes: ss * eb,
            dst_off_bytes: do_ * eb,
            dst_stride_bytes: ds * eb,
            len_bytes: n_ * eb,
        })
    }
}

pub(in crate::adapter) fn copy(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::Copy {
        src,
        src_off,
        dst,
        dst_off,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::Copy` here");
    };
    let (sdt, ddt) = (graph.desc(*src).dtype, graph.desc(*dst).dtype);
    match plan_copy(sdt, ddt, *src_off, *dst_off, *n)? {
        CopyPlan::CastF32ToF16 { n, dst_off } => {
            rec.store_f16(r(*src)?, r(*dst)?, n, dst_off);
        }
        CopyPlan::Bytes {
            src_off_bytes,
            dst_off_bytes,
            len_bytes,
        } => {
            rec.copy(r(*src)?, src_off_bytes, r(*dst)?, dst_off_bytes, len_bytes);
        }
    }
    Ok(())
}

/// Batched strided copy = `rows` buffer-copy regions (cheap vkCmdCopyBuffer). Splits a
/// batched interleaved buffer (conv q|k|v) into packed per-row slices.
pub(in crate::adapter) fn copy_strided(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { graph, rec, .. } = cx;
    let Op::CopyStrided {
        src,
        src_off,
        src_stride,
        dst,
        dst_off,
        dst_stride,
        rows,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::CopyStrided` here");
    };
    let (sdt, ddt) = (graph.desc(*src).dtype, graph.desc(*dst).dtype);
    match plan_copy_strided(
        sdt,
        ddt,
        *src_off,
        *src_stride,
        *dst_off,
        *dst_stride,
        *rows,
        *n,
    )? {
        CopyStridedPlan::Word {
            rows,
            n_words,
            src_off_words,
            src_stride_words,
            dst_off_words,
            dst_stride_words,
        } => {
            rec.copy_strided(
                r(*src)?,
                r(*dst)?,
                rows,
                n_words,
                src_off_words,
                src_stride_words,
                dst_off_words,
                dst_stride_words,
            );
        }
        CopyStridedPlan::ByteRows {
            rows,
            src_off_bytes,
            src_stride_bytes,
            dst_off_bytes,
            dst_stride_bytes,
            len_bytes,
        } => {
            for row in 0..rows {
                rec.copy(
                    r(*src)?,
                    src_off_bytes + row * src_stride_bytes,
                    r(*dst)?,
                    dst_off_bytes + row * dst_stride_bytes,
                    len_bytes,
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_dtype_copy_refuses_non_dense_dtypes() {
        for dt in [
            DType::Q4_0,
            DType::Q8_0,
            DType::Q4K,
            DType::I2S,
            DType::Exl3,
            DType::Turbo2,
        ] {
            let err =
                plan_copy(dt, dt, 0, 0, 32).expect_err("block-quantised Op::Copy must be refused");
            assert!(
                err.to_string().contains("requires a dense dtype"),
                "{dt:?}: unexpected error {err}"
            );
        }
    }

    #[test]
    fn copy_sizes_dense_dtypes_and_refuses_unsupported_casts() {
        assert_eq!(
            plan_copy(DType::F16, DType::F16, 3, 5, 7).unwrap(),
            CopyPlan::Bytes {
                src_off_bytes: 6,
                dst_off_bytes: 10,
                len_bytes: 14,
            }
        );
        assert_eq!(
            plan_copy(DType::F32, DType::F32, 3, 5, 7).unwrap(),
            CopyPlan::Bytes {
                src_off_bytes: 12,
                dst_off_bytes: 20,
                len_bytes: 28,
            }
        );
        assert_eq!(
            plan_copy(DType::I64, DType::I64, 1, 2, 3).unwrap(),
            CopyPlan::Bytes {
                src_off_bytes: 8,
                dst_off_bytes: 16,
                len_bytes: 24,
            }
        );
        assert_eq!(
            plan_copy(DType::F32, DType::F16, 0, 4, 8).unwrap(),
            CopyPlan::CastF32ToF16 { n: 8, dst_off: 4 }
        );
        assert!(plan_copy(DType::F32, DType::F16, 1, 0, 8).is_err());
        assert!(plan_copy(DType::F16, DType::F32, 0, 0, 8).is_err());
    }

    #[test]
    fn copy_strided_refuses_non_dense_and_mismatched_dtypes() {
        for dt in [
            DType::Q4_0,
            DType::Q8_0,
            DType::Q4K,
            DType::I2S,
            DType::Exl3,
        ] {
            assert!(
                plan_copy_strided(dt, dt, 0, 32, 0, 32, 2, 32).is_err(),
                "{dt:?} CopyStrided must be refused"
            );
        }
        assert!(plan_copy_strided(DType::F32, DType::F16, 0, 8, 0, 8, 2, 8).is_err());
        assert_eq!(
            plan_copy_strided(DType::F16, DType::F16, 1, 3, 0, 2, 4, 3).unwrap(),
            CopyStridedPlan::ByteRows {
                rows: 4,
                src_off_bytes: 2,
                src_stride_bytes: 6,
                dst_off_bytes: 0,
                dst_stride_bytes: 4,
                len_bytes: 6,
            }
        );
        assert_eq!(
            plan_copy_strided(DType::F16, DType::F16, 2, 6, 0, 4, 4, 4).unwrap(),
            CopyStridedPlan::Word {
                rows: 4,
                n_words: 2,
                src_off_words: 1,
                src_stride_words: 3,
                dst_off_words: 0,
                dst_stride_words: 2,
            }
        );
    }
}
