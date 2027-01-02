//! Which kernels an entry's defect lives in, and whether a run dispatched them: an entry whose
//! route did not run cannot show, so its absence says nothing about it.

use super::DefectMatch;
use infr_core::precision::{MathClass, PhaseMath, PrecisionReport};

/// The kernels a [`KnownDefect`](super::KnownDefect) lives in, which every entry states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefectRoute {
    /// The int8-activation Linear kernels. The entry goes stale only where the run may have
    /// dispatched one in the phase its matcher names.
    Int8,
    /// Anything else: every run the entry applies to can show it.
    Other,
}

/// Per scored phase of one prompt's run, whether it may have dispatched an int8-activation
/// Linear. `false` only where the run's dispatch report shows that it did not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int8Phases {
    pub prefill: bool,
    pub decode: bool,
    pub denoise: bool,
}

impl Int8Phases {
    /// Nothing is known, so no entry is excused.
    pub const UNKNOWN: Self = Self {
        prefill: true,
        decode: true,
        denoise: true,
    };

    /// What `report` shows. A prefill or decode that records no Linear, and any phase holding an
    /// op the backend could not place, may have run anything.
    pub fn from_report(report: Option<&PrecisionReport>) -> Self {
        let Some(report) = report else {
            return Self::UNKNOWN;
        };
        let may = |p: &PhaseMath| {
            p.linear.is_empty()
                || !p.untagged.is_empty()
                || p.linear.iter().any(|m| m.class() == MathClass::Int8)
        };
        Self {
            prefill: may(&report.prefill),
            decode: may(&report.decode),
            // Only a block-diffusion run has denoise steps: an empty one is no gap in the
            // record.
            denoise: !report.denoise.is_empty() && may(&report.denoise),
        }
    }

    /// Whether a defect of `matcher` on the int8 route could have shown. The first rows are
    /// computed by the prefill; a matcher naming no single phase could show in any.
    pub(super) fn could_show(self, matcher: &DefectMatch) -> bool {
        let phase = match *matcher {
            DefectMatch::MixedPhase { phase, .. } | DefectMatch::Numeric { phase, .. } => phase,
            DefectMatch::NotEmulated { .. } => "",
        };
        match phase {
            "first" | "prefill" => self.prefill,
            "decode" => self.decode,
            _ => self.prefill || self.decode || self.denoise,
        }
    }
}

/// An applicable entry, or one of its scoped prompts, that did not show in a run which did not
/// dispatch its route. It fails nothing and stays in the table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotExercisedDefect {
    pub id: &'static str,
    pub backlog: &'static str,
    pub model: &'static str,
    pub config: &'static str,
    /// As [`StaleDefect::prompt`](super::StaleDefect::prompt).
    pub prompt: Option<usize>,
}

impl NotExercisedDefect {
    pub fn summary(&self) -> String {
        let prompt = self
            .prompt
            .map_or_else(String::new, |p| format!(" [prompt {p}]"));
        format!(
            "known defect {} ({}) on {} `{}`{prompt}: not exercised, the run dispatched no \
             int8-activation kernel where the entry's defect shows",
            self.id, self.backlog, self.model, self.config
        )
    }
}
