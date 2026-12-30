//! The pure half of `infr compare --standard`: the shape cells, their canonical labels, the
//! standard set's plan, number formatting, and the refusals a cell gets before any process starts.
//! Nothing here runs a model or touches a file.

use anyhow::Context;

/// `n` as `<n/1024>k` when it is exactly divisible by 1024, else as plain digits, so 4096 prints
/// `4k` and 8000 prints `8000`. `0` prints `0`.
pub fn fmt_k(n: usize) -> String {
    if n > 0 && n.is_multiple_of(1024) {
        format!("{}k", n / 1024)
    } else {
        n.to_string()
    }
}

/// Tokens per second the way a device page prints it: one decimal below 100, integers from 100
/// up. A value that rounds up to 100 at one decimal prints as the integer.
pub fn fmt_ts(v: f64) -> String {
    if (v * 10.0).round() / 10.0 < 100.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.0}")
    }
}

/// The infr/llama ratio, three decimals, no unit.
pub fn fmt_ratio(v: f64) -> String {
    format!("{v:.3}")
}

/// What a cell measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Prefill of `P` tokens.
    Pp(usize),
    /// Decode of `G` tokens.
    Tg(usize),
    /// A whole turn: ingest `P`, then generate `G`.
    Pg(usize, usize),
}

/// One benchmark cell: a shape measured with `depth` tokens already in the KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub shape: Shape,
    pub depth: usize,
}

impl Cell {
    pub fn pp(p: usize, depth: usize) -> Self {
        Self {
            shape: Shape::Pp(p),
            depth,
        }
    }

    pub fn tg(g: usize, depth: usize) -> Self {
        Self {
            shape: Shape::Tg(g),
            depth,
        }
    }

    pub fn pg(p: usize, g: usize, depth: usize) -> Self {
        Self {
            shape: Shape::Pg(p, g),
            depth,
        }
    }

    /// The canonical name: `pp<P>@d<D>`, `tg<G>@d<D>` or `pg<P>,<G>@d<D>`, always with `@d`. D,
    /// and a `pp` size, print in k when exactly divisible by 1024 ([`fmt_k`]); `tg` and `pg`
    /// token counts stay plain.
    pub fn label(&self) -> String {
        let d = fmt_k(self.depth);
        match self.shape {
            Shape::Pp(p) => format!("pp{}@d{d}", fmt_k(p)),
            Shape::Tg(g) => format!("tg{g}@d{d}"),
            Shape::Pg(p, g) => format!("pg{p},{g}@d{d}"),
        }
    }

    /// The KV the cell needs: the depth fill, the prompt and the reply.
    pub fn tokens(&self) -> usize {
        let (p, g) = self.prompt_gen();
        self.depth.saturating_add(p).saturating_add(g)
    }

    /// `(prompt, generated)` tokens the cell times, which is also the `(n_prompt, n_gen)` pair
    /// `llama-bench` labels its row with.
    pub fn prompt_gen(&self) -> (usize, usize) {
        match self.shape {
            Shape::Pp(p) => (p, 0),
            Shape::Tg(g) => (0, g),
            Shape::Pg(p, g) => (p, g),
        }
    }

    /// The `infr bench` arguments that measure this cell.
    pub fn infr_args(&self) -> Vec<String> {
        let d = self.depth.to_string();
        match self.shape {
            Shape::Pp(p) => ["-p", &p.to_string(), "-n", "0", "-d", &d]
                .map(String::from)
                .to_vec(),
            Shape::Tg(g) => ["-p", "0", "-n", &g.to_string(), "-d", &d]
                .map(String::from)
                .to_vec(),
            Shape::Pg(p, g) => ["--pg", &format!("{p},{g}"), "-d", &d]
                .map(String::from)
                .to_vec(),
        }
    }

    /// The `llama-bench` arguments that measure the same cell (`-d` is its `n_depth`).
    pub fn llama_args(&self) -> Vec<String> {
        let d = self.depth.to_string();
        match self.shape {
            Shape::Pg(p, g) => ["-p", "0", "-n", "0", "-pg", &format!("{p},{g}"), "-d", &d]
                .map(String::from)
                .to_vec(),
            _ => self.infr_args(),
        }
    }
}

/// `P,G` as the pair, the form `--turn` takes.
pub fn parse_turn(t: &str) -> anyhow::Result<(usize, usize)> {
    let (p, g) = t.split_once(',').context("--turn expects `P,G`")?;
    Ok((p.trim().parse()?, g.trim().parse()?))
}

/// The `llama-bench` default prefill and decode shapes, run shallow.
const SHALLOW_PP: usize = 512;
const SHALLOW_TG: usize = 128;
/// The cells the existing device pages already record: a decode and a short prefill, both at
/// [`CONTINUITY_DEPTH`].
const CONTINUITY_DEPTH: usize = 4096;
const CONTINUITY_TG: usize = 64;
const CONTINUITY_PP: usize = 4;
/// The first-prompt size every device records besides one per `--ctx` depth.
const FIRST_PROMPT: usize = 8192;
/// The short-batch sizes: a short user message or a speculative verify batch, run shallow and
/// at every depth.
const SHORT_BATCH: [usize; 4] = [2, 4, 8, 16];
/// The tool-result sizes appended to a deep context.
const TOOL_RESULT: [usize; 2] = [512, 4096];

/// The standard cells for the depths `depths` (`--ctx`), reply length `gen_tokens` (`--gen`) and
/// full turns `turns` (`--turn`), in the order they run, each cell once:
///
/// - shallow: [`SHALLOW_PP`], [`SHALLOW_TG`] and the [`SHORT_BATCH`] sizes, at depth 0;
/// - continuity: the `CONTINUITY_*` cells, at [`CONTINUITY_DEPTH`];
/// - first prompt: [`FIRST_PROMPT`] and a prefill of each depth, at depth 0;
/// - at each depth: the [`TOOL_RESULT`] sizes, the [`SHORT_BATCH`] sizes, a decode of `gen_tokens`,
///   and each turn.
pub fn standard_cells(depths: &[usize], gen_tokens: usize, turns: &[(usize, usize)]) -> Vec<Cell> {
    let mut cells = vec![Cell::pp(SHALLOW_PP, 0), Cell::tg(SHALLOW_TG, 0)];
    cells.extend(SHORT_BATCH.map(|p| Cell::pp(p, 0)));
    cells.extend([
        Cell::tg(CONTINUITY_TG, CONTINUITY_DEPTH),
        Cell::pp(CONTINUITY_PP, CONTINUITY_DEPTH),
    ]);
    cells.push(Cell::pp(FIRST_PROMPT, 0));
    cells.extend(depths.iter().map(|&d| Cell::pp(d, 0)));
    for &d in depths {
        cells.extend(TOOL_RESULT.map(|p| Cell::pp(p, d)));
        cells.extend(SHORT_BATCH.map(|p| Cell::pp(p, d)));
        cells.push(Cell::tg(gen_tokens, d));
        cells.extend(turns.iter().map(|&(p, g)| Cell::pg(p, g, d)));
    }
    let mut seen = Vec::with_capacity(cells.len());
    for c in cells {
        if !seen.contains(&c) {
            seen.push(c);
        }
    }
    seen
}

/// Why a cell is not run when it needs more KV than the model was trained for, or `None` when it
/// fits: depth + prompt + reply past `n_ctx_train`.
pub fn refusal(cell: &Cell, n_ctx_train: usize) -> Option<&'static str> {
    (cell.tokens() > n_ctx_train).then_some("not run: context")
}

/// The two tools a cell runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    Infr,
    Llama,
}

/// The order a cell's runs take, so a drift in clocks or temperature lands on both tools: infr,
/// llama.cpp, llama.cpp, infr.
pub const ABBA: [Tool; 4] = [Tool::Infr, Tool::Llama, Tool::Llama, Tool::Infr];

/// The model's name when `path` is inside a Hugging Face cache entry: the `<name>` of its
/// `models--<org>--<name>` component. A model directory the hub resolved is a snapshot, named by
/// its hash, so the file name of that path says nothing.
pub fn model_dir_name(path: &std::path::Path) -> Option<String> {
    path.components().find_map(|c| {
        let entry = c.as_os_str().to_str()?.strip_prefix("models--")?;
        let (_org, name) = entry.split_once("--")?;
        (!name.is_empty()).then(|| name.to_string())
    })
}

/// `stem` without the `-00001-of-00002` of a split GGUF's shard name.
fn strip_shard_suffix(stem: &str) -> &str {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    stem.rsplit_once("-of-")
        .filter(|(_, total)| digits(total))
        .and_then(|(head, _)| head.rsplit_once('-'))
        .filter(|(_, index)| digits(index))
        .map_or(stem, |(rest, _)| rest)
}

fn is_quant_tag(tag: &str) -> bool {
    let q = tag.to_ascii_lowercase();
    matches!(q.as_str(), "f16" | "f32" | "bf16")
        || ["q", "iq", "mxfp", "tq", "pq", "ptq"].iter().any(|p| {
            q.strip_prefix(p)
                .is_some_and(|rest| rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
        })
}

/// The model and quant parts of a GGUF file name: `Qwen3-0.6B-Q4_K_M.gguf` is
/// (`Qwen3-0.6B`, `Q4_K_M`), and so is its split shard `Qwen3-0.6B-Q4_K_M-00001-of-00002.gguf` or
/// a repack with a trailing `-GGUF` tag (`Ternary-Bonsai-4B-PTQ1_0-GGUF.gguf`). A name whose
/// trailing `-` part is not a quant (or has no non-empty model prefix) is returned whole with `-`
/// for the quant.
pub fn split_model_name(file_name: &str) -> (String, String) {
    let stem = file_name
        .rsplit_once('.')
        .filter(|(_, ext)| ext.eq_ignore_ascii_case("gguf"))
        .map_or(file_name, |(base, _)| base);
    let stem = strip_shard_suffix(stem);
    if let Some((model, quant)) = stem.rsplit_once('-') {
        if !model.is_empty() && is_quant_tag(quant) {
            return (model.to_string(), quant.to_string());
        }
        if quant.eq_ignore_ascii_case("gguf")
            && let Some((base_model, inner_quant)) = model.rsplit_once('-')
            && !base_model.is_empty()
            && is_quant_tag(inner_quant)
        {
            return (base_model.to_string(), inner_quant.to_string());
        }
    }
    (stem.to_string(), "-".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(cells: &[Cell]) -> Vec<String> {
        cells.iter().map(Cell::label).collect()
    }

    #[test]
    fn fmt_k_only_when_exactly_divisible() {
        assert_eq!(fmt_k(8000), "8000");
        assert_eq!(fmt_k(8192), "8k");
        assert_eq!(fmt_k(0), "0");
        assert_eq!(fmt_k(1024), "1k");
        assert_eq!(fmt_k(40960), "40k");
        assert_eq!(fmt_k(1000), "1000");
    }

    #[test]
    fn labels_are_canonical() {
        assert_eq!(Cell::pp(512, 0).label(), "pp512@d0");
        assert_eq!(Cell::pp(8192, 0).label(), "pp8k@d0");
        assert_eq!(Cell::pp(4096, 16384).label(), "pp4k@d16k");
        assert_eq!(Cell::tg(256, 32768).label(), "tg256@d32k");
        assert_eq!(Cell::tg(64, 4096).label(), "tg64@d4k");
        assert_eq!(Cell::pg(2048, 256, 16384).label(), "pg2048,256@d16k");
        assert_eq!(Cell::pg(8192, 512, 16384).label(), "pg8192,512@d16k");
        assert_eq!(Cell::tg(128, 8000).label(), "tg128@d8000");
    }

    #[test]
    fn t_s_prints_one_decimal_below_100_and_integers_above() {
        assert_eq!(fmt_ts(12.34), "12.3");
        assert_eq!(fmt_ts(99.94), "99.9");
        assert_eq!(fmt_ts(99.96), "100");
        assert_eq!(fmt_ts(100.4), "100");
        assert_eq!(fmt_ts(1163.2), "1163");
        assert_eq!(fmt_ratio(1.04321), "1.043");
        assert_eq!(fmt_ratio(0.5), "0.500");
    }

    #[test]
    fn the_default_standard_set_is_the_plan_s_cells() {
        let got = labels(&standard_cells(&[16384, 32768], 256, &[(2048, 256)]));
        let want = [
            "pp512@d0",
            "tg128@d0",
            "pp2@d0",
            "pp4@d0",
            "pp8@d0",
            "pp16@d0",
            "tg64@d4k",
            "pp4@d4k",
            "pp8k@d0",
            "pp16k@d0",
            "pp32k@d0",
            "pp512@d16k",
            "pp4k@d16k",
            "pp2@d16k",
            "pp4@d16k",
            "pp8@d16k",
            "pp16@d16k",
            "tg256@d16k",
            "pg2048,256@d16k",
            "pp512@d32k",
            "pp4k@d32k",
            "pp2@d32k",
            "pp4@d32k",
            "pp8@d32k",
            "pp16@d32k",
            "tg256@d32k",
            "pg2048,256@d32k",
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn the_depth_and_turn_flags_shape_the_set() {
        let got = labels(&standard_cells(&[4096], 256, &[(2048, 256)]));
        // `pp4@d4k` is a continuity cell and a short-batch cell at depth 4096: it runs once.
        assert_eq!(got.iter().filter(|l| *l == "pp4@d4k").count(), 1, "{got:?}");
        assert!(got.contains(&"pp4k@d0".to_string()), "{got:?}");
        assert!(got.contains(&"pg2048,256@d4k".to_string()), "{got:?}");

        let big = labels(&standard_cells(&[16384], 256, &[(2048, 256), (8192, 512)]));
        assert!(big.contains(&"pg8192,512@d16k".to_string()), "{big:?}");
        let sixty_four = labels(&standard_cells(&[65536], 256, &[]));
        assert!(
            sixty_four.contains(&"tg256@d64k".to_string()),
            "{sixty_four:?}"
        );
    }

    #[test]
    fn a_cell_past_the_trained_context_is_refused() {
        let ctx = 40960;
        // 32768 + 8192 + 512 = 41472
        assert_eq!(
            refusal(&Cell::pg(8192, 512, 32768), ctx),
            Some("not run: context")
        );
        // 32768 + 4096 = 36864
        assert_eq!(refusal(&Cell::pp(4096, 32768), ctx), None);
        // Exactly the trained context runs; one more does not.
        assert_eq!(refusal(&Cell::pp(8192, 32768), ctx), None);
        assert_eq!(
            refusal(&Cell::pp(8193, 32768), ctx),
            Some("not run: context")
        );
    }

    #[test]
    fn cell_args_match_between_the_tools() {
        let pp = Cell::pp(4096, 16384);
        assert_eq!(pp.infr_args(), ["-p", "4096", "-n", "0", "-d", "16384"]);
        assert_eq!(pp.llama_args(), pp.infr_args());
        assert_eq!(pp.prompt_gen(), (4096, 0));
        let tg = Cell::tg(256, 4096);
        assert_eq!(tg.infr_args(), ["-p", "0", "-n", "256", "-d", "4096"]);
        assert_eq!(tg.prompt_gen(), (0, 256));
        let pg = Cell::pg(2048, 256, 32768);
        assert_eq!(pg.infr_args(), ["--pg", "2048,256", "-d", "32768"]);
        assert_eq!(
            pg.llama_args(),
            ["-p", "0", "-n", "0", "-pg", "2048,256", "-d", "32768"]
        );
        assert_eq!(pg.prompt_gen(), (2048, 256));
        assert_eq!(pg.tokens(), 32768 + 2048 + 256);
    }

    #[test]
    fn a_turn_is_two_numbers() {
        assert_eq!(parse_turn("2048,256").unwrap(), (2048, 256));
        assert_eq!(parse_turn(" 8192 , 512 ").unwrap(), (8192, 512));
        assert!(parse_turn("2048").is_err());
        assert!(parse_turn("a,b").is_err());
    }

    #[test]
    fn a_hub_snapshot_directory_is_named_by_its_repo() {
        use std::path::Path;
        let snapshot = Path::new("/h/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/0a1b2c3d");
        assert_eq!(model_dir_name(snapshot).as_deref(), Some("Qwen3-0.6B-GGUF"));
        assert_eq!(model_dir_name(Path::new("/models/Qwen3-0.6B")), None);
        assert_eq!(
            model_dir_name(Path::new("/h/models--solo/snapshots/x")),
            None
        );
    }

    #[test]
    fn a_gguf_name_splits_into_model_and_quant() {
        let split = |n: &str| split_model_name(n);
        assert_eq!(
            split("Qwen3-0.6B-Q4_K_M.gguf"),
            ("Qwen3-0.6B".into(), "Q4_K_M".into())
        );
        assert_eq!(
            split("ERNIE-4.5-0.3B-PT-F16.gguf"),
            ("ERNIE-4.5-0.3B-PT".into(), "F16".into())
        );
        assert_eq!(
            split("Qwen3-0.6B-Q4_K_M-00001-of-00002.gguf"),
            ("Qwen3-0.6B".into(), "Q4_K_M".into()),
            "a split shard names its quant before the shard suffix"
        );
        assert_eq!(
            split("model-00001-of-00003.gguf"),
            ("model".into(), "-".into())
        );
        assert_eq!(split("model.gguf"), ("model".into(), "-".into()));
        assert_eq!(
            split("gemma-3-1b-it.gguf"),
            ("gemma-3-1b-it".into(), "-".into())
        );
    }

    #[test]
    fn bonsai_quant_tags_split_into_model_and_quant() {
        let split = |n: &str| split_model_name(n);
        for (file, model, quant) in [
            (
                "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
                "Ternary-Bonsai-2-2B",
                "PTQ1_0",
            ),
            (
                "Ternary-Bonsai-2-2B-PQ2_0.gguf",
                "Ternary-Bonsai-2-2B",
                "PQ2_0",
            ),
            ("Bonsai-1.7B-PQ1_0.gguf", "Bonsai-1.7B", "PQ1_0"),
            ("Ternary-Bonsai-4B-TQ1_0.gguf", "Ternary-Bonsai-4B", "TQ1_0"),
            ("Ternary-Bonsai-4B-TQ2_0.gguf", "Ternary-Bonsai-4B", "TQ2_0"),
            ("Bonsai-1.7B-Q1_0.gguf", "Bonsai-1.7B", "Q1_0"),
            (
                "Ternary-Bonsai-2-2B-Q2_0.gguf",
                "Ternary-Bonsai-2-2B",
                "Q2_0",
            ),
            (
                "Ternary-Bonsai-1.7B-Q2_0_g64.gguf",
                "Ternary-Bonsai-1.7B",
                "Q2_0_g64",
            ),
            (
                "Ternary-Bonsai-2-2B-PTQ1_0_g64.gguf",
                "Ternary-Bonsai-2-2B",
                "PTQ1_0_g64",
            ),
            (
                "Ternary-Bonsai-2.5-27B-GGUF-PQ2_0.gguf",
                "Ternary-Bonsai-2.5-27B-GGUF",
                "PQ2_0",
            ),
            (
                "Ternary-Bonsai-4B-PTQ1_0-GGUF.gguf",
                "Ternary-Bonsai-4B",
                "PTQ1_0",
            ),
            (
                "Ternary-Bonsai-4B-PTQ1_0.GGUF",
                "Ternary-Bonsai-4B",
                "PTQ1_0",
            ),
            (
                "Ternary-Bonsai-2.5-27B-PTQ1_0-00001-of-00002.gguf",
                "Ternary-Bonsai-2.5-27B",
                "PTQ1_0",
            ),
            (
                "Ternary-Bonsai-2.5-27B-GGUF",
                "Ternary-Bonsai-2.5-27B-GGUF",
                "-",
            ),
            ("Foo-Qwen3-GGUF", "Foo-Qwen3-GGUF", "-"),
            ("Model-pq_v1.gguf", "Model-pq_v1", "-"),
            ("Model-ptq_v2.gguf", "Model-ptq_v2", "-"),
            ("-Q4_K_M.gguf", "-Q4_K_M", "-"),
            ("-PTQ1_0-GGUF.gguf", "-PTQ1_0-GGUF", "-"),
            ("ERNIE-4.5-0.3B-PT.gguf", "ERNIE-4.5-0.3B-PT", "-"),
            ("Model-v2-part1.gguf", "Model-v2-part1", "-"),
        ] {
            assert_eq!(split(file), (model.into(), quant.into()), "{file}");
        }
    }

    #[test]
    fn a_cell_larger_than_the_address_space_is_refused_for_context() {
        let cell = Cell::pg(usize::MAX, 1, 1);
        assert_eq!(cell.tokens(), usize::MAX);
        assert_eq!(refusal(&cell, 40960), Some("not run: context"));
    }
}
