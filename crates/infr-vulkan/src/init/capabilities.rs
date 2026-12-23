//! The capability phase of device init.

/// The kernel tiers the backend will use, after driver trust and the config masks.
#[derive(Clone, Copy)]
pub(super) struct Tiers {
    pub(super) has_f16: bool,
    pub(super) coopmat_f8: Option<(u32, u32, u32)>,
    pub(super) coopmat_bf16: Option<(u32, u32, u32)>,
    pub(super) has_coop_matrix: bool,
    pub(super) has_f4_coopmat: bool,
    pub(super) has_bf16: bool,
    pub(super) has_bf16_dot: bool,
    pub(super) has_f8: bool,
    pub(super) has_coopmat2: bool,
    pub(super) has_coopvec: bool,
    pub(super) has_subgroup_rotate: bool,
    pub(super) enable_bf16_ext: bool,
    pub(super) enable_f8_ext: bool,
    pub(super) has_i8_dot: bool,
}
