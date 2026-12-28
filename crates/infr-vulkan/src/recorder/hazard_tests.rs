//! The masks of the hazard barrier, with and without `synchronization2`.

use super::*;

const SCOPES: [HazardScope; 8] = {
    let mut all = [HazardScope {
        src_transfer: false,
        dst_transfer: false,
        indirect: false,
    }; 8];
    let mut i = 0;
    while i < all.len() {
        all[i] = HazardScope {
            src_transfer: i & 1 != 0,
            dst_transfer: i & 2 != 0,
            indirect: i & 4 != 0,
        };
        i += 1;
    }
    all
};

/// The two forms order the same stages and accesses, save that the storage form names a shader's
/// storage reads and writes where the other names all of its reads and writes.
#[test]
fn both_forms_of_the_hazard_barrier_order_the_same_work() {
    use vk::{AccessFlags as A1, AccessFlags2 as A2};
    let widened = |a: A2| {
        let mut out = A1::empty();
        for (two, one) in [
            (A2::SHADER_STORAGE_READ, A1::SHADER_READ),
            (A2::SHADER_STORAGE_WRITE, A1::SHADER_WRITE),
            (A2::TRANSFER_READ, A1::TRANSFER_READ),
            (A2::TRANSFER_WRITE, A1::TRANSFER_WRITE),
            (A2::INDIRECT_COMMAND_READ, A1::INDIRECT_COMMAND_READ),
        ] {
            if a.contains(two) {
                out |= one;
            }
        }
        out
    };
    for scope in SCOPES {
        let two = scope.storage_barrier();
        let (src, dst, one) = scope.shader_barrier();
        assert_eq!(
            two.src_stage_mask.as_raw(),
            u64::from(src.as_raw()),
            "{scope:?}"
        );
        assert_eq!(
            two.dst_stage_mask.as_raw(),
            u64::from(dst.as_raw()),
            "{scope:?}"
        );
        assert_eq!(
            widened(two.src_access_mask),
            one.src_access_mask,
            "{scope:?}"
        );
        assert_eq!(
            widened(two.dst_access_mask),
            one.dst_access_mask,
            "{scope:?}"
        );
        // Nothing `widened` would drop.
        let named = A2::SHADER_STORAGE_READ
            | A2::SHADER_STORAGE_WRITE
            | A2::TRANSFER_READ
            | A2::TRANSFER_WRITE
            | A2::INDIRECT_COMMAND_READ;
        assert!(
            named.contains(two.src_access_mask | two.dst_access_mask),
            "{scope:?}"
        );
    }
}

/// Each form orders exactly what the scope asks for: shader storage always, and a transfer or an
/// indirect read, stage and access together, when its field is set and not otherwise.
#[test]
fn each_form_orders_what_its_scope_asks_for() {
    use vk::{
        AccessFlags as A1, AccessFlags2 as A2, PipelineStageFlags as S1, PipelineStageFlags2 as S2,
    };
    for scope in SCOPES {
        let b = scope.storage_barrier();
        assert!(b.src_stage_mask.contains(S2::COMPUTE_SHADER), "{scope:?}");
        assert!(
            b.src_access_mask.contains(A2::SHADER_STORAGE_WRITE),
            "{scope:?}"
        );
        assert!(b.dst_stage_mask.contains(S2::COMPUTE_SHADER), "{scope:?}");
        assert!(
            b.dst_access_mask
                .contains(A2::SHADER_STORAGE_READ | A2::SHADER_STORAGE_WRITE),
            "{scope:?}"
        );
        let to = A2::TRANSFER_READ | A2::TRANSFER_WRITE;
        for (asked, stage, access, stages, accesses) in [
            (
                scope.src_transfer,
                S2::ALL_TRANSFER,
                A2::TRANSFER_WRITE,
                b.src_stage_mask,
                b.src_access_mask,
            ),
            (
                scope.dst_transfer,
                S2::ALL_TRANSFER,
                to,
                b.dst_stage_mask,
                b.dst_access_mask,
            ),
            (
                scope.indirect,
                S2::DRAW_INDIRECT,
                A2::INDIRECT_COMMAND_READ,
                b.dst_stage_mask,
                b.dst_access_mask,
            ),
        ] {
            assert_eq!(stages.contains(stage), asked, "{scope:?}: {stage:?}");
            assert_eq!(accesses.contains(access), asked, "{scope:?}: {access:?}");
        }

        let (src, dst, b) = scope.shader_barrier();
        assert!(
            src.contains(S1::COMPUTE_SHADER) && dst.contains(S1::COMPUTE_SHADER),
            "{scope:?}"
        );
        assert!(b.src_access_mask.contains(A1::SHADER_WRITE), "{scope:?}");
        assert!(
            b.dst_access_mask
                .contains(A1::SHADER_READ | A1::SHADER_WRITE),
            "{scope:?}"
        );
        let to = A1::TRANSFER_READ | A1::TRANSFER_WRITE;
        for (asked, stage, access, stages, accesses) in [
            (
                scope.src_transfer,
                S1::TRANSFER,
                A1::TRANSFER_WRITE,
                src,
                b.src_access_mask,
            ),
            (scope.dst_transfer, S1::TRANSFER, to, dst, b.dst_access_mask),
            (
                scope.indirect,
                S1::DRAW_INDIRECT,
                A1::INDIRECT_COMMAND_READ,
                dst,
                b.dst_access_mask,
            ),
        ] {
            assert_eq!(stages.contains(stage), asked, "{scope:?}: {stage:?}");
            assert_eq!(accesses.contains(access), asked, "{scope:?}: {access:?}");
        }
    }
}
