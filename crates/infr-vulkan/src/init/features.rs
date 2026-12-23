//! The feature-query phase of device init.

/// Which of the extensions init may enable are there to use, one flag per extension the device
/// lists; `has_push_descriptor` also needs `kernels.vulkan.push_desc`, and `has_ext_mem_host` a
/// test build.
#[derive(Clone, Copy)]
pub(super) struct ExtPresence {
    pub(super) has_16bit_storage_ext: bool,
    pub(super) has_8bit_storage_ext: bool,
    pub(super) has_sgsize_ext: bool,
    pub(super) has_f16_int8_ext: bool,
    pub(super) has_memmodel_ext: bool,
    pub(super) has_bda_ext: bool,
    pub(super) has_timeline_ext: bool,
    pub(super) has_host_reset_ext: bool,
    pub(super) has_i8_dot_ext: bool,
    pub(super) has_subgroup_ext: bool,
    pub(super) has_mem_budget: bool,
    pub(super) has_ext_mem_fd: bool,
    pub(super) has_ext_mem_dma_buf: bool,
    pub(super) has_ext_mem_host: bool,
    pub(super) has_push_descriptor: bool,
}

/// The device features the logical device is created with, as the queries report them.
#[derive(Clone, Copy)]
pub(super) struct Features {
    pub(super) has_int16: bool,
    pub(super) has_int64: bool,
    pub(super) has_ext_sem: bool,
    pub(super) host_query_reset: bool,
    pub(super) has_16bit_storage: bool,
    pub(super) has_8bit_storage: bool,
    pub(super) has_memmodel: bool,
    pub(super) has_memmodel_dev: bool,
    pub(super) has_sgsize: bool,
    pub(super) has_full_sg: bool,
    pub(super) has_int8: bool,
}
