//! The specialization of one pipeline: the constants the host supplies for the values
//! `shaders/params.glsl` declares (and `W64`, `shaders/wave64.glsl`'s), and the subgroup pin that
//! goes with them.
//!
//! One [`Shape`] makes both, so a pipeline's pinned width and the width its shader was
//! specialized to come from one value and cannot disagree.

use crate::ops::{SubgroupPin, WAVE64_SPEC_ID, WAVE64_WIDTH, subgroup_pin};

/// `constant_id` of `params.glsl`'s `P_SG`: the subgroup width (and `gl_WorkGroupSize.x` for
/// single-subgroup workgroups).
pub const SG_SPEC_ID: u32 = 1010;
/// `constant_id` of `params.glsl`'s `P_WG_X`: `gl_WorkGroupSize.x` (`P_SG * P_WARPS`) for
/// multi-subgroup workgroups.
pub const WG_X_SPEC_ID: u32 = 1011;
/// `constant_id` of `params.glsl`'s `P_ROWS`: output rows per workgroup.
pub const ROWS_SPEC_ID: u32 = 1014;
/// `constant_id` of `params.glsl`'s `P_WARPS`: subgroups per workgroup.
pub const WARPS_SPEC_ID: u32 = 1015;

/// The lanes of the virtual subgroup `wave64.glsl` gives a kernel on the wave64 path: a kernel
/// specialized to this width there runs that emulation, and any other width runs natively.
pub const EMULATED_WIDTH: u32 = 32;

/// The parameters of a kernel whose source takes `params.glsl`. They are part of the kernel
/// cache's key: one name, one pipeline per value of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelParams {
    /// The subgroup width, natively (32 on the wave64 path is its emulation).
    pub sg: u32,
    pub rows: u32,
    /// Subgroups per workgroup (`1` for single-subgroup workgroups).
    pub warps: u32,
}

impl KernelParams {
    /// A single-subgroup workgroup (`P_SG = sg`, `P_ROWS = rows`, `P_WARPS = 1`).
    pub const fn single(sg: u32, rows: u32) -> Self {
        Self { sg, rows, warps: 1 }
    }

    /// A multi-subgroup workgroup (`P_SG = sg`, `P_WARPS = warps`, `P_WG_X = sg * warps`).
    pub const fn multi(sg: u32, warps: u32) -> Self {
        Self { sg, rows: 1, warps }
    }
}

/// The most constants one pipeline takes: `W64` and `params.glsl`'s.
const MAX_CONSTANTS: usize = 5;

/// A pipeline's specialization, `(constant_id, value)` pairs, kept with the kernel so its
/// `DISPATCH_BASE` twin is specialized the same way.
#[derive(Clone, Copy, Debug, Default)]
pub struct Constants {
    pairs: [(u32, u32); MAX_CONSTANTS],
    len: usize,
}

impl std::ops::Deref for Constants {
    type Target = [(u32, u32)];

    fn deref(&self) -> &Self::Target {
        &self.pairs[..self.len]
    }
}

/// What a pipeline is created with besides its module and layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// A kernel without parameters, at the driver's subgroup width.
    Driver,
    /// A kernel without parameters, pinned to this subgroup width.
    Pinned(u32),
    /// A `params.glsl` kernel.
    Params(KernelParams),
}

impl From<Option<u32>> for Shape {
    fn from(required_sg: Option<u32>) -> Self {
        required_sg.map_or(Self::Driver, Self::Pinned)
    }
}

impl Shape {
    pub(crate) fn params(self) -> Option<KernelParams> {
        match self {
            Self::Params(p) => Some(p),
            Self::Driver | Self::Pinned(_) => None,
        }
    }

    /// Whether `W64` is set for this pipeline on a device where `wave64` says the backend runs the
    /// wave64 path: a parameterized kernel wider than [`EMULATED_WIDTH`] uses the whole wave.
    fn emulated(self, wave64: bool) -> bool {
        wave64 && self.params().is_none_or(|p| p.sg == EMULATED_WIDTH)
    }

    /// Every `(constant_id, value)` pair the host knows for this shape, whether or not a module
    /// declares it. For a parameterized kernel `W64`, `P_SG` and `P_ROWS`; for any other, `W64`
    /// where it is set, and nothing otherwise.
    pub(crate) fn known_constants(self, wave64: bool) -> Vec<(u32, u32)> {
        let w64 = u32::from(self.emulated(wave64));
        match self.params() {
            Some(p) => vec![
                (WAVE64_SPEC_ID, w64),
                (SG_SPEC_ID, p.sg),
                (WG_X_SPEC_ID, p.sg * p.warps),
                (ROWS_SPEC_ID, p.rows),
                (WARPS_SPEC_ID, p.warps),
            ],
            None if wave64 => vec![(WAVE64_SPEC_ID, w64)],
            None => Vec::new(),
        }
    }

    /// The pairs the pipeline of `spv` is specialized with: a parameterized kernel gets exactly
    /// the ones its module declares, of those the host knows.
    pub(crate) fn constants(self, wave64: bool, spv: &[u32]) -> Constants {
        let mut known = self.known_constants(wave64);
        if self.params().is_some() {
            let declared = crate::spirv::spec_ids(spv);
            known.retain(|(id, _)| declared.contains(id));
        }
        let mut pairs = [(0, 0); MAX_CONSTANTS];
        pairs[..known.len()].copy_from_slice(&known);
        Constants {
            pairs,
            len: known.len(),
        }
    }

    /// The pipeline's subgroup pin. `spv` is the module: whether full subgroups may be asked for
    /// is read from its workgroup size as specialized.
    pub(crate) fn pin(self, wave64: bool, spv: &[u32]) -> Option<SubgroupPin> {
        match self {
            Self::Driver => subgroup_pin(None, wave64, crate::spirv::local_size(spv)),
            Self::Pinned(sg) => subgroup_pin(Some(sg), wave64, crate::spirv::local_size(spv)),
            Self::Params(p) => {
                let size = if self.emulated(wave64) {
                    WAVE64_WIDTH
                } else {
                    p.sg
                };
                let local = crate::spirv::local_size_with(spv, &self.known_constants(wave64));
                Some(SubgroupPin {
                    size,
                    full: local.is_some_and(|l| l[0] % size == 0),
                })
            }
        }
    }
}

/// Refuse a module that declares a specialization constant `constants` does not supply: it would
/// run at the source's default while the host divides by its own value. `W64` alone may be left
/// out, its default being the off the host means.
pub fn check_constants_supplied(spv: &[u32], constants: &[(u32, u32)]) -> Result<(), String> {
    for id in crate::spirv::spec_ids(spv) {
        if id != WAVE64_SPEC_ID && !constants.iter().any(|&(c, _)| c == id) {
            return Err(format!(
                "the module declares specialization constant {id}, which the host does not supply"
            ));
        }
    }
    Ok(())
}
