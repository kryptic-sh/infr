//! llama.cpp as the external oracle of a synthetic MLA file: the checked-in logits fixture, the
//! check that it was made from the file the builder writes today, and its regeneration.

use super::*;
use std::fmt::Write as _;

/// The KV cache format the oracle runs at, on both engines, by the name llama.cpp's
/// `--cache-type-k`/`--cache-type-v` and infr's `kv.type_k`/`kv.type_v` share: f32, so that what
/// separates them is summation order and not where each rounds its cache to f16. infr's CPU MLA
/// arm reads it natively; llama.cpp also runs with flash attention off, whose CPU path rounds the
/// query to f16.
pub const ORACLE_KV: &str = "f32";

/// The bound on infr's CPU logits against llama.cpp's on an oracle file, both at [`ORACLE_KV`].
/// The fixture header records the gaps measured when the data was made.
pub const ORACLE_MAX_ABS: f32 = 1e-4;

/// [`load`] with both KV sides pinned to the format named `kv`.
pub fn load_kv(tmp: &TempGguf, kv: &str) -> infr_llama::SeamModel {
    let mut cfg = env_cfg();
    let dt = infr_core::budget::parse_kv_dtype(kv).expect("a KV format name");
    cfg.kv.type_k = Some(dt);
    cfg.kv.type_k_specified = true;
    cfg.kv.type_v = Some(dt);
    cfg.kv.type_v_specified = true;
    load_with(tmp, cfg)
}

/// `m` (an [`mla_model`] of `arch` with dims `d`) as llama.cpp loads it: a vocabulary it tokenizes
/// back to chosen ids, with no BOS, and the absorbed-MLA cache shape every DeepSeek converter
/// writes (`DeepseekV2Model`): one KV head of one `[latent | rope]` key row, with the latent as
/// the value. llama.cpp sizes its cache from them; infr derives all three from the MLA keys.
pub fn as_llama_cpp_file(m: SyntheticModel, arch: &str, d: &Ds2Dims) -> SyntheticModel {
    let k = |s: &str| format!("{arch}.{s}");
    let mut m = with_meta(
        m,
        "tokenizer.ggml.tokens",
        Meta::StrArr(
            (0..d.vocab as u32)
                .map(|i| token_text(i).to_string())
                .collect(),
        ),
    );
    m = with_new_meta(m, "tokenizer.ggml.add_bos_token", Meta::Bool(false));
    m = with_new_meta(m, &k("attention.head_count_kv"), Meta::U32(1));
    m = with_new_meta(m, &k("attention.key_length"), Meta::U32(d.kv_row() as u32));
    with_new_meta(
        m,
        &k("attention.value_length"),
        Meta::U32(d.kv_lora_rank as u32),
    )
}

/// The byte length and FNV-1a digest of `model`'s GGUF, as a fixture's `# gguf:` line records.
fn gguf_identity(model: &SyntheticModel) -> String {
    let bytes = model.to_gguf_bytes();
    format!(
        "{} bytes, fnv1a64 {:#018x}",
        bytes.len(),
        infr_testkit::gguf::fnv1a64(&bytes)
    )
}

/// One llama.cpp run in a fixture: the prompt ids and the last position's logits.
pub struct OracleRun {
    pub tokens: Vec<u32>,
    pub logits: Vec<f32>,
}

/// One checked-in llama.cpp fixture.
pub struct Oracle {
    /// The data file, relative to the crate.
    pub fixture: &'static str,
    /// The prompt lengths it holds, each a prefix of [`oracle_prompt`].
    pub lens: &'static [usize],
    /// The command that regenerates it.
    pub regenerate: &'static str,
}

impl Oracle {
    fn path(&self) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(self.fixture)
    }

    /// The fixture's `# gguf:` identity and its runs: `# tokens:` lists a run's prompt ids, and
    /// the value lines after it are its logits.
    fn read(&self) -> (String, Vec<OracleRun>) {
        let path = self.path();
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let mut identity = None;
        let mut runs: Vec<OracleRun> = Vec::new();
        for line in text.lines() {
            if let Some(id) = line.strip_prefix("# gguf: ") {
                identity = Some(id.to_string());
            } else if let Some(ids) = line.strip_prefix("# tokens:") {
                runs.push(OracleRun {
                    tokens: ids
                        .split_whitespace()
                        .map(|t| t.parse().expect("a token id"))
                        .collect(),
                    logits: Vec::new(),
                });
            } else if !line.starts_with('#') && !line.trim().is_empty() {
                runs.last_mut()
                    .unwrap_or_else(|| panic!("{}: a logit before any `# tokens:`", path.display()))
                    .logits
                    .push(line.trim().parse().expect("a logit"));
            }
        }
        let identity = identity.unwrap_or_else(|| panic!("{} names no `# gguf:`", path.display()));
        (identity, runs)
    }

    /// The fixture's runs, checked to be for [`Oracle::lens`]' prompts and the model's vocabulary.
    pub fn runs(&self) -> Vec<OracleRun> {
        let (_, runs) = self.read();
        let lens: Vec<usize> = runs.iter().map(|r| r.tokens.len()).collect();
        assert_eq!(lens, self.lens, "the fixture is for other lengths");
        let vocab = ds2_dims(N_GROUPS, N_GROUPS_USED, None).vocab;
        for OracleRun { tokens, logits } in &runs {
            assert_eq!(
                *tokens,
                oracle_prompt(tokens.len()),
                "the fixture is for another prompt"
            );
            assert_eq!(logits.len(), vocab, "the fixture is for another vocabulary");
        }
        runs
    }

    /// A change to the builder or to the testkit's GGUF writer that moves a byte of the file fails
    /// here, rather than leaving infr scored against data for another model.
    pub fn assert_made_from(&self, model: &SyntheticModel) {
        let (identity, _) = self.read();
        assert_eq!(
            identity,
            gguf_identity(model),
            "{} was made from another GGUF; regenerate it with `{}`",
            self.fixture,
            self.regenerate
        );
    }

    /// Write `model`, run `llama-debug --save-logits` (the binary `INFR_LLAMA_DEBUG` names) on
    /// each prompt's text, check llama.cpp tokenized it to exactly those ids, and record its
    /// last-position logits under `title` (the header's first lines) with the build's version
    /// line, the command, the file's identity, and what `measured` says about infr against each
    /// run. The result is compared with the checked-in file, or written into the directory
    /// `INFR_LLAMA_FIXTURE_OUT` names, so running every ignored test with llama.cpp configured
    /// never rewrites the tree. Without `INFR_LLAMA_DEBUG` it returns at once.
    pub fn regenerate_from(
        &self,
        tag: &str,
        model: &SyntheticModel,
        title: &str,
        mut measured: impl FnMut(&[u32], &[f32]) -> String,
    ) {
        use infr_testkit::llama_cpp::{
            llama_cpp_version, llama_debug_logits, run_headless, write_or_compare_fixture,
        };
        let Ok(exe) = std::env::var("INFR_LLAMA_DEBUG") else {
            infr_testkit::note_skip(&"INFR_LLAMA_DEBUG not set");
            return;
        };
        let tmp = TempGguf::write(tag, model);
        let version = llama_cpp_version(&exe);
        let kv = ORACLE_KV;
        // Flash attention off: llama.cpp's CPU flash path rounds the query to f16, which put the
        // two engines 4e-3 apart where the f32 path leaves them 4e-6 apart (measured at
        // generation). No device: a build with a GPU backend would otherwise offload and compute
        // other bits than the CPU-only build the data was made with, and compare mode needs
        // identical data lines.
        let args: [&std::ffi::OsStr; 8] = [
            "--cache-type-k".as_ref(),
            kv.as_ref(),
            "--cache-type-v".as_ref(),
            kv.as_ref(),
            "--flash-attn".as_ref(),
            "off".as_ref(),
            "--device".as_ref(),
            "none".as_ref(),
        ];
        // The build's own device list, recorded so a regeneration on another build can be told
        // apart.
        let devices: String = run_headless(&exe, &["--list-devices".as_ref()])
            .lines()
            .skip_while(|l| !l.starts_with("Available devices"))
            .map(|l| format!("#   {}\n", l.trim()))
            .collect();
        let mut header = format!(
            "{title}\
             # llama.cpp {version}, run on the CPU (`--device none`); `llama-debug --list-devices`:\n\
             {devices}\
             # Regenerate: {}\n\
             # which runs: llama-debug -m <synthetic gguf> -p <prompt as text> --save-logits \
             --logits-output-dir <dir> --cache-type-k {kv} --cache-type-v {kv} \
             --flash-attn off --device none\n\
             # gguf: {}\n",
            self.regenerate,
            gguf_identity(model)
        );
        let mut body = String::new();
        for &len in self.lens {
            let ids = oracle_prompt(len);
            let prompt: String = ids.iter().map(|&id| token_text(id)).collect();
            let (tokens, logits) = llama_debug_logits(&exe, tmp.path(), &prompt, &args);
            assert_eq!(tokens, ids, "llama.cpp tokenized the prompt differently");
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "non-finite llama.cpp logits"
            );
            let _ = writeln!(header, "# {}", measured(&ids, &logits));
            let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
            let _ = writeln!(body, "# tokens: {}", ids.join(" "));
            for v in &logits {
                let _ = writeln!(body, "{v}");
            }
        }
        let text = format!("{header}{body}");
        if let Some(written) = write_or_compare_fixture(&self.path(), &text) {
            println!("wrote {}", written.display());
        }
        print!("{header}");
    }
}
