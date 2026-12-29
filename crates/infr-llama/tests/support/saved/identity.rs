//! What a saved run has to have in common with whatever scores it ([`Identity`]), and the card
//! it was made on ([`Card`]).

use super::hex;
use anyhow::{Context, Result, ensure};
use infr_core::config::resolve_vulkan_dev_index;
use infr_llama::EngineConfig;
use infr_llama::tolerance::PathClass;
use infr_llama::tolerance::gate;
use infr_llama::tolerance::oracle::weights_lines;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;

/// A hash of this test binary, which covers its sources, shaders and features.
pub fn binary_hash() -> Result<String> {
    let path = std::env::current_exe().context("find the test binary")?;
    let mut file = std::fs::File::open(&path).context("open the test binary")?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf).context("read the test binary")?;
        if n == 0 {
            return Ok(hex(&hash.finalize()));
        }
        hash.update(&buf[..n]);
    }
}

/// The engine configuration a model was loaded with, apart from the device it names: that is
/// [`Card`]'s, and scoring opens none.
pub fn engine_line(config: &EngineConfig) -> String {
    let mut config = config.clone();
    config.device.dev = None;
    format!("{config:?}")
}

/// What a saved run has to have in common with whatever scores it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    /// [`binary_hash`].
    pub binary: String,
    /// The content hashes of the model's files.
    pub model: String,
    /// [`engine_line`].
    pub engine: String,
    /// The test selections in the environment.
    pub selections: BTreeMap<String, String>,
    /// The case's own settings ([`gate::Case`]), its prompts among them, which also say how
    /// deep a deep case goes.
    pub tail: Option<usize>,
    pub deep_emulate: bool,
    pub chains: bool,
    pub batched_prefill: bool,
    pub prompts: Vec<Vec<u32>>,
    pub chat_prompt: Option<Vec<u32>>,
    pub decode_refusal: Option<String>,
    /// [`gate::Case::emulated_prompts`], as text.
    pub emulated_prompts: String,
    /// [`gate::Case::denoise`], as text.
    pub denoise: String,
    /// [`gate::Case::emulated_only`].
    pub emulated_only: bool,
    /// Each configuration scored, with the class it is scored as.
    pub runs: Vec<(String, String)>,
}

impl Identity {
    pub fn of(
        binary: &str,
        case: &gate::Case,
        runs: &[(&str, PathClass)],
        selections: BTreeMap<String, String>,
    ) -> Result<Self> {
        // Every field is named, so that a setting added to a case does not compile until it is
        // compared here.
        let gate::Case {
            model,
            prompts,
            batched_prefill,
            chains,
            decode_refusal,
            chat_prompt,
            tail,
            deep_emulate,
            emulated_prompts,
            denoise,
            emulated_only,
        } = case;
        Ok(Self {
            binary: binary.to_string(),
            model: weights_lines(model.gguf()).context("hash the model's weights")?,
            engine: engine_line(model.engine_config()),
            selections,
            tail: *tail,
            deep_emulate: *deep_emulate,
            chains: *chains,
            batched_prefill: *batched_prefill,
            prompts: prompts.clone(),
            chat_prompt: chat_prompt.clone(),
            decode_refusal: decode_refusal.map(str::to_string),
            emulated_prompts: format!("{emulated_prompts:?}"),
            denoise: format!("{denoise:?}"),
            emulated_only: *emulated_only,
            runs: runs
                .iter()
                .map(|(name, class)| (name.to_string(), format!("{class:?}")))
                .collect(),
        })
    }

    /// The fields in which `other` differs, by name.
    pub fn differing(&self, other: &Self) -> Vec<&'static str> {
        let Self {
            binary,
            model,
            engine,
            selections,
            tail,
            deep_emulate,
            chains,
            batched_prefill,
            prompts,
            chat_prompt,
            decode_refusal,
            emulated_prompts,
            denoise,
            emulated_only,
            runs,
        } = self;
        [
            ("test binary", *binary != other.binary),
            ("model", *model != other.model),
            ("engine configuration", *engine != other.engine),
            ("INFR_TOL_* selections", *selections != other.selections),
            ("tail", *tail != other.tail),
            ("deep emulation", *deep_emulate != other.deep_emulate),
            ("chained decode", *chains != other.chains),
            ("batched prefill", *batched_prefill != other.batched_prefill),
            (
                "prompts",
                *prompts != other.prompts || *chat_prompt != other.chat_prompt,
            ),
            ("decode refusal", *decode_refusal != other.decode_refusal),
            (
                "emulated prompts",
                *emulated_prompts != other.emulated_prompts,
            ),
            ("denoise", *denoise != other.denoise),
            ("emulated only", *emulated_only != other.emulated_only),
            ("configurations", *runs != other.runs),
        ]
        .into_iter()
        .filter_map(|(name, differs)| differs.then_some(name))
        .collect()
    }
}

/// The card a run was made on, for the verdict's lines and its defect entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Card {
    /// How the tests name it in their lines.
    pub name: String,
    /// The device's selector, `Vulkan<index>`.
    pub dev: String,
    pub driver: Option<String>,
    pub driver_version: u32,
    pub device_id: u32,
}

impl Card {
    /// Scoring opens no device, so it can only refuse an `INFR_DEV` that resolves to another
    /// index. One that names no Vulkan device asks for none.
    pub(super) fn check_asked(&self, asked: Option<&str>) -> Result<()> {
        let Some(index) = resolve_vulkan_dev_index(asked).map_err(anyhow::Error::msg)? else {
            return Ok(());
        };
        ensure!(
            resolve_vulkan_dev_index(Some(&self.dev)).map_err(anyhow::Error::msg)? == Some(index),
            "INFR_DEV is {}, and the run was made on {} ({})",
            asked.unwrap_or_default(),
            self.dev,
            self.name
        );
        Ok(())
    }
}
