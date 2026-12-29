//! What a reference run is asked: its prompt and token picks, and the emulation it runs through.
use super::hex;
use crate::SeamModel;
use crate::seam::{DenoiseStep, ForcedLogits, ForcedOn, GraphShape, PrefillHead, Routing};
use crate::tolerance::gate::{argmax, kv_types};
use anyhow::{Result, ensure};
use infr_cpu::emulation::Emulation;
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// How a reference run picks the token it feeds after each decode row.
#[derive(Clone, Copy, Debug)]
pub enum Pick<'a> {
    /// Its own argmax: the reference's greedy run.
    Greedy,
    /// The given tokens, one per step: the reference forced along another run's tokens.
    Along(&'a [u32]),
}

/// The emulated CPU reference of a GPU run: the table built from that run's precision
/// report and the graph shape the run had, which the reference has to build for the table to
/// describe its ops. A run through it is a different run than the plain reference's, so its
/// cache key says so.
#[derive(Clone, Debug)]
pub struct Emulated {
    pub emulation: Arc<Emulation>,
    pub shape: GraphShape,
}

impl Emulated {
    /// What an entry's key says of the emulation: a digest of the table's
    /// [`fingerprint`](Emulation::fingerprint) and the graph shape, as key lines.
    pub(super) fn key_lines(&self) -> String {
        format!(
            "backend cpu-reference-emulated\nemulation {}\nshape {:?}\n",
            hex(&Sha256::digest(self.emulation.fingerprint().as_bytes())),
            self.shape
        )
    }
}

/// One CPU reference run, as [`SeamModel::forced_logits`] takes it on
/// [`ForcedOn::CpuReference`]: the engine configuration the model was loaded with, with the KV
/// format pair `kv` set when given.
#[derive(Clone, Copy, Debug)]
pub struct Query<'a> {
    pub prompt: &'a [u32],
    pub steps: usize,
    pub head: PrefillHead,
    pub pick: Pick<'a>,
    pub route: Option<&'a Routing>,
    pub kv: Option<(&'a str, &'a str)>,
    pub denoise: &'a [DenoiseStep],
    /// When `Some`, the f32 reference's denoise logits (`[denoise_rows * vocab]`): step `k >= 1`
    /// conditions on the reference's step `k - 1` logits rather than its own.
    pub denoise_sc: Option<&'a [f32]>,
}

impl<'a> Query<'a> {
    /// The greedy run of `steps` tokens after `prompt`, every prefill row scored.
    pub fn greedy(prompt: &'a [u32], steps: usize) -> Self {
        Self {
            prompt,
            steps,
            head: PrefillHead::All,
            pick: Pick::Greedy,
            route: None,
            kv: None,
            denoise: &[],
            denoise_sc: None,
        }
    }

    /// Forced along `run`'s tokens (its prompt, then the tokens it fed), on `route`'s expert
    /// selections when given.
    pub fn along(
        run: &'a ForcedLogits,
        head: PrefillHead,
        route: Option<&'a Routing>,
        kv: Option<(&'a str, &'a str)>,
    ) -> Self {
        let steps = run.decode_rows();
        let p = run.seq.len() - steps;
        Self {
            prompt: &run.seq[..p],
            steps,
            head,
            pick: Pick::Along(&run.seq[p..]),
            route,
            kv,
            denoise: &[],
            denoise_sc: None,
        }
    }

    /// Attach canvas denoise steps (and optional supplied reference logits) to this query.
    pub fn with_denoise(
        mut self,
        denoise: &'a [DenoiseStep],
        denoise_sc: Option<&'a [f32]>,
    ) -> Self {
        self.denoise = denoise;
        self.denoise_sc = denoise_sc;
        self
    }

    /// The run itself, never through a cache.
    pub fn compute(&self, model: &SeamModel) -> Result<ForcedLogits> {
        self.compute_with(model, None)
    }

    /// [`compute`](Self::compute), on the emulated reference `emulated` when given.
    pub fn compute_with(
        &self,
        model: &SeamModel,
        emulated: Option<&Emulated>,
    ) -> Result<ForcedLogits> {
        if let Pick::Along(t) = self.pick {
            ensure!(
                t.len() >= self.steps,
                "{} tokens to force along for {} steps",
                t.len(),
                self.steps
            );
        }
        let pick = self.pick;
        let edit = |c: &mut crate::EngineConfig| {
            if let Some((k, v)) = self.kv {
                kv_types(c, k, v);
            }
        };
        let next = move |s: usize, row: &[f32]| match pick {
            Pick::Greedy => argmax(row),
            Pick::Along(t) => t[s],
        };
        match emulated {
            None => model.forced_logits_with_denoise(
                ForcedOn::CpuReference,
                edit,
                self.prompt,
                self.steps,
                self.head,
                self.route,
                self.denoise,
                self.denoise_sc,
                next,
            ),
            Some(e) => model.forced_logits_emulated_with_denoise(
                e.emulation.clone(),
                e.shape,
                edit,
                self.prompt,
                self.steps,
                self.head,
                self.route,
                self.denoise,
                self.denoise_sc,
                next,
            ),
        }
    }

    /// The query in a few words, for the log.
    pub(super) fn summary(&self, emulated: Option<&Emulated>) -> String {
        let denoise = if self.denoise.is_empty() {
            String::new()
        } else {
            format!(
                ", {} denoise steps{}",
                self.denoise.len(),
                if self.denoise_sc.is_some() {
                    " (supplied sc)"
                } else {
                    ""
                }
            )
        };
        format!(
            "{}{} prompt tokens, {} steps{denoise}, head {:?}, {}, kv {}, {} routing",
            if emulated.is_some() { "emulated, " } else { "" },
            self.prompt.len(),
            self.steps,
            self.head,
            match self.pick {
                Pick::Greedy => "greedy",
                Pick::Along(_) => "forced along given tokens",
            },
            self.kv
                .map_or_else(|| "default".to_string(), |(k, v)| format!("{k}/{v}")),
            if self.route.is_some() {
                "forced"
            } else {
                "its own"
            },
        )
    }
}
