//! The specialization of one pipeline: the constants the host supplies for the values
//! `shaders/params.glsl` declares, and the subgroup pin that goes with them.
//!
//! One [`Shape`] makes both, so a pipeline's pinned width and the width its shader was
//! specialized to come from one value and cannot disagree.

use crate::ops::{SubgroupPin, subgroup_pin};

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

/// The parameters of a kernel whose source takes `params.glsl`. They are part of the kernel
/// cache's key: one name, one pipeline per value of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelParams {
    /// The native subgroup width (`4`, `8`, `16`, `32`, or `64`).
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

/// The most constants one pipeline takes: `params.glsl`'s four shape constants.
const MAX_CONSTANTS: usize = 4;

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

    /// Every `(constant_id, value)` pair the host knows for this shape, whether or not a module
    /// declares it. For a parameterized kernel: `P_SG`, `P_WG_X`, `P_ROWS`, and `P_WARPS`; for
    /// any other: empty.
    pub(crate) fn known_constants(self) -> Vec<(u32, u32)> {
        match self.params() {
            Some(p) => vec![
                (SG_SPEC_ID, p.sg),
                (WG_X_SPEC_ID, p.sg * p.warps),
                (ROWS_SPEC_ID, p.rows),
                (WARPS_SPEC_ID, p.warps),
            ],
            None => Vec::new(),
        }
    }

    /// The pairs the pipeline of `spv` is specialized with: a parameterized kernel gets exactly
    /// the ones its module declares, of those the host knows.
    pub(crate) fn constants(self, spv: &[u32]) -> Constants {
        let mut known = self.known_constants();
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
                let local = crate::spirv::local_size_with(spv, &self.known_constants());
                Some(SubgroupPin {
                    size: p.sg,
                    full: local.is_some_and(|l| l[0] % p.sg == 0),
                })
            }
        }
    }
}

/// Refuse a module that declares a specialization constant `constants` does not supply: it would
/// run at the source's default while the host divides by its own value.
pub fn check_constants_supplied(spv: &[u32], constants: &[(u32, u32)]) -> Result<(), String> {
    for id in crate::spirv::spec_ids(spv) {
        if !constants.iter().any(|&(c, _)| c == id) {
            return Err(format!(
                "the module declares specialization constant {id}, which the host does not supply"
            ));
        }
    }
    Ok(())
}
