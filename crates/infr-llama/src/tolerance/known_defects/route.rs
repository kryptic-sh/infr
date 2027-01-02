//! Which kernels an entry's defect lives in, and whether a run dispatched them: an entry whose
//! route the run's settings turned off cannot show, so its absence says nothing about it.

use super::DefectMatch;
use infr_core::precision::{MathClass, PhaseMath, PrecisionReport};

/// The kernels a [`KnownDefect`](super::KnownDefect) lives in, which every entry states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefectRoute {
    /// The int8-activation Linear kernels. Where the run's kernel settings differ from the shipped
    /// ones, the entry goes stale only if the run may have dispatched one where its defect shows.
    Int8,
    /// Anything else: every run the entry applies to can show it.
    Other,
}

/// Per scored phase of one prompt's run, whether it may have dispatched an int8-activation
/// Linear. `false` only where the run's dispatch report names none.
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
    /// untagged op or an inconsistent dispatch, may have run anything.
    ///
    /// Only the classified Linears' tags are read. A kernel dispatched outside every op or under
    /// an op [`classify`](infr_core::precision::classify) skips, and a kernel marked neutral
    /// beside a tagged one, are not seen: every run has such dispatches (norms, the decode
    /// replay's bookkeeping), so their counts say nothing of int8.
    pub fn from_report(report: Option<&PrecisionReport>) -> Self {
        let Some(report) = report else {
            return Self::UNKNOWN;
        };
        let may = |p: &PhaseMath| {
            p.linear.is_empty()
                || !p.untagged.is_empty()
                || !p.inconsistent.is_empty()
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
    /// computed by the prefill. A mixed phase is that phase's own dispatches, but the decode
    /// rows' values also come from the KV cache the prefill wrote. A matcher naming no single
    /// phase could show in any.
    pub(super) fn could_show(self, matcher: &DefectMatch) -> bool {
        let any = self.prefill || self.decode || self.denoise;
        match *matcher {
            DefectMatch::MixedPhase { phase, .. } => match phase {
                "prefill" => self.prefill,
                "decode" => self.decode,
                _ => any,
            },
            DefectMatch::Numeric { phase, .. } => match phase {
                "first" | "prefill" => self.prefill,
                "decode" => self.prefill || self.decode,
                _ => any,
            },
            DefectMatch::NotEmulated { .. } => any,
        }
    }
}

/// An applicable entry, or one of its scoped prompts, that did not show in a run whose kernel
/// settings kept it off its route. It fails nothing and stays in the table.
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
            "known defect {} ({}) on {} `{}`{prompt}: not exercised with the kernel settings of \
             this run, which dispatched no int8-activation kernel where the defect shows; run \
             without them to judge the entry",
            self.id, self.backlog, self.model, self.config
        )
    }
}
