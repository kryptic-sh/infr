//! Stopping a `--standard` run, and the file `--json-out` keeps of it, run through stub tools.
//! The stop asked here is the test's own, never the process's latch.

use super::tests::{stubs::Stub, test_probe};
use super::*;
use crate::cli::CompareFormat;
use crate::compare::CompareOpts;
use crate::compare::tests::bench_harness;
use crate::compare::writer::CompareWriter;
use std::cell::Cell as Count;
use std::path::PathBuf;

/// Reps of 2 s, so that each round of a tool is one run.
pub(in crate::compare) const LONG: u32 = 2;
/// Reps of 2 ms, so that a tool's first run leaves too few and is replaced.
const SHORT: u32 = 2000;

/// Both tools as scripts that note each of their runs in `runs`, beside which the test's files
/// go.
pub(in crate::compare) struct Tools {
    dir: Stub,
    infr: Stub,
    llama: Stub,
    pub(in crate::compare) opened: Count<usize>,
}

impl Tools {
    /// Tools whose reps each last 2 s over `rate` / [`LONG`]. `then` is shell run after a run is
    /// noted, with its number in `$n` and the directory of the test's files in `$dir`.
    pub(in crate::compare) fn new(rate: u32, then: &str) -> Self {
        let dir = Stub::new("exit 0");
        let tool = |name: &str, print: &str| {
            Stub::new(&format!(
                r#"[ $# -eq 0 ] && exit 0
r=1
p=0
g=0
while [ $# -gt 0 ]; do
  [ "$1" = -r ] && r=$2
  [ "$1" = -p ] && p=$2
  [ "$1" = -n ] && g=$2
  shift
done
dir="{dir}"
echo {name} >> "$dir/runs"
n=$(($(wc -l < "$dir/runs")))
{then}
awk -v r="$r" -v p="$p" -v g="$g" -v k={rate} 'function list(v,   i, s) {{
  s = v; for (i = 1; i < r; i++) s = s ", " v; return s }}
BEGIN {{ {print} }}'"#,
                dir = dir.dir.display()
            ))
        };
        // The `p + g` tokens timed, at `(p + g) * k / 4` t/s, take `4 / k` s.
        let infr = tool(
            "infr",
            r#"printf "[{\"reps_ts\": [%s]}]", list((p + g) * k / 4)"#,
        );
        let llama = tool(
            "llama",
            r#"printf "[{\"n_prompt\": %d, \"n_gen\": %d, \"samples_ts\": [%s], ", p, g, list((p + g) * k / 4);
printf "\"samples_ns\": [%s]}]", list(int(4000000000 / k))"#,
        );
        Self {
            dir,
            infr,
            llama,
            opened: Count::new(0),
        }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.dir.dir.join(name)
    }

    /// The tool of each run so far.
    pub(in crate::compare) fn runs(&self) -> Vec<String> {
        runs_in(&self.file("runs"))
    }

    /// A stop that comes during run `n`.
    pub(in crate::compare) fn stop_in_run(&self, n: usize) -> Stop {
        let runs = self.file("runs");
        Stop::when(move || runs_in(&runs).len() >= n)
    }

    pub(in crate::compare) fn bench(&self) -> ModelBench {
        let mut mb = bench_harness(self.infr.exe.clone(), Vec::new());
        mb.llama_bench = self.llama.exe.to_string_lossy().into_owned();
        mb
    }

    fn open(&self, model: &str) -> (ModelBench, ModelRun) {
        self.opened.set(self.opened.get() + 1);
        let mut run = ModelRun::failed(model.to_string(), "q".into(), Some(64), String::new());
        run.status = None;
        (self.bench(), run)
    }

    /// Two models of the cells `pp8` and `pp16`, the object also kept in `out`.
    fn run(&self, stop: &Stop, out: &std::path::Path) -> anyhow::Result<()> {
        let cells = [Cell::pp(8, 0), Cell::pp(16, 0)];
        run_of(&cells, stop, out, |m| Ok(self.open(m)))
    }

    /// Run to the end and read the object.
    fn object(&self, stop: &Stop) -> Value {
        let out = self.file("out.json");
        self.run(stop, &out).unwrap();
        read(&out)
    }
}

/// A run of the models `a` and `b` on `cells`, `open` opening them.
fn run_of(
    cells: &[Cell],
    stop: &Stop,
    out: &std::path::Path,
    open: impl FnMut(&str) -> Result<(ModelBench, ModelRun), Box<ModelRun>>,
) -> anyhow::Result<()> {
    let (turns, depths) = (Vec::new(), Vec::new());
    let opts = StandardOpts {
        common: CompareOpts {
            dev: "Vulkan0",
            ngl: 99,
            threads: 0,
            reps: 1,
            ubatch: 0,
            llama_bench: "llama-bench",
            format: CompareFormat::Json,
            out_dir: None,
            host_label: None,
            llama_build_type: None,
        },
        depths: &depths,
        gen_tokens: 1,
        turns: &turns,
        json_out: Some(out),
    };
    let mut run_info = start_standard_run_info(&opts.common, test_probe());
    let writer = CompareWriter::buffered(opts.common.format, None, &run_info.start_utc)?;
    let models = ["a".to_string(), "b".to_string()];
    run_models(&models, &opts, cells, stop, &mut run_info, writer, open)
}

fn runs_in(log: &std::path::Path) -> Vec<String> {
    // No file before the first run.
    let text = std::fs::read_to_string(log).unwrap_or_default();
    text.lines().map(str::to_string).collect()
}

fn read(path: &std::path::Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// What each side of each cell says, infr's then llama.cpp's, `partial` with its cause.
fn sides(object: &Value) -> Vec<String> {
    let mut all = Vec::new();
    for model in object["models"].as_array().unwrap() {
        for cell in model["cells"].as_array().unwrap() {
            for tool in ["infr", "llama_cpp"] {
                let side = &cell[tool];
                let mut text = side["status"].as_str().unwrap().to_string();
                if let Some(why) = side["failure"].as_str() {
                    text = format!("{text}: {why}");
                }
                all.push(text);
            }
        }
    }
    all
}

const OK: &str = "ok";
const CUT: &str = "partial: stopped";
const LEFT: &str = "not run: stopped";
const WAITING: &str = "not run: not reached";

#[test]
fn a_stop_before_the_first_cell_starts_nothing_and_lists_the_plan() {
    let tools = Tools::new(LONG, "");
    let object = tools.object(&Stop::when(|| true));
    assert!(tools.runs().is_empty());
    assert_eq!(tools.opened.get(), 0, "no model is resolved");
    assert_eq!(object["run"]["complete"], false);
    assert_eq!(sides(&object), [LEFT; 8]);
    assert_eq!(object["models"][1]["model"], "b");
    assert_eq!(object["models"][1]["status"], LEFT);
}

/// The run the stop came during ended whole, so its cell is complete.
#[test]
fn a_stop_between_cells_keeps_the_finished_one_and_starts_no_more() {
    let tools = Tools::new(LONG, "");
    let object = tools.object(&tools.stop_in_run(4));
    assert_eq!(tools.runs(), ["infr", "llama", "llama", "infr"]);
    assert_eq!(tools.opened.get(), 1);
    assert_eq!(object["run"]["complete"], false);
    assert_eq!(sides(&object), [OK, OK, LEFT, LEFT, LEFT, LEFT, LEFT, LEFT]);
    let cells = &object["models"][0]["cells"];
    assert_eq!(cells[0]["ratio"], 1.0);
    // A cell not measured has no load: it would enter the footer's range.
    assert!(cells[1]["load_1min"].is_null(), "{cells}");
}

#[test]
fn a_stop_in_a_cell_keeps_its_whole_rounds_with_no_ratio() {
    let tools = Tools::new(LONG, "");
    let object = tools.object(&tools.stop_in_run(3));
    assert_eq!(tools.runs(), ["infr", "llama", "llama"]);
    assert_eq!(sides(&object)[..4], [CUT, OK, LEFT, LEFT]);
    assert_eq!(object["run"]["complete"], false);
    let cell = &object["models"][0]["cells"][0];
    assert!(cell["ratio"].is_null());
    assert_eq!(cell["infr"]["rounds"].as_array().unwrap().len(), 1);
}

/// A child that the signal ended is not reported as the tool's error.
#[test]
fn a_run_that_fails_as_the_stop_comes_is_stopped_not_an_error() {
    let tools = Tools::new(LONG, r#"[ "$n" -eq 3 ] && { echo killed >&2; exit 1; }"#);
    let object = tools.object(&tools.stop_in_run(3));
    assert_eq!(tools.runs().len(), 3);
    assert_eq!(sides(&object)[..4], [CUT, CUT, LEFT, LEFT]);
}

#[test]
fn a_stop_in_a_run_too_short_to_count_starts_no_replacement() {
    let tools = Tools::new(SHORT, "");
    let object = tools.object(&tools.stop_in_run(1));
    assert_eq!(tools.runs(), ["infr"]);
    assert_eq!(sides(&object)[..2], [LEFT, LEFT]);
}

#[test]
fn a_stop_starts_no_retry() {
    for failing in ["infr", "llama"] {
        let then = format!(
            r#"[ "$(tail -n 1 "$dir/runs")" = {failing} ] && {{ echo boom >&2; exit 1; }}"#
        );
        let tools = Tools::new(LONG, &then);
        // The failing tool's run: infr goes first at depth 0.
        let last = if failing == "infr" { 1 } else { 2 };
        let mut mb = tools.bench();
        mb.stop = tools.stop_in_run(last);
        let (infr, llama) = mb.measure_both(&Cell::pp(8, 0), Some("cell"));
        assert_eq!(tools.runs().len(), last, "{failing}");
        assert_eq!(infr.is_ok(), failing == "llama", "{failing}");
        assert!(llama.is_none(), "{failing}");
    }
}

/// Each run sees the file as the cells before its own left it.
#[test]
fn the_file_after_each_cell_lists_the_whole_plan_and_says_it_is_incomplete() {
    let tools = Tools::new(LONG, r#"cp "$dir/out.json" "$dir/seen.$n""#);
    let last = tools.object(&Stop::when(|| false));
    assert_eq!(tools.runs().len(), 16);
    for cell in 0..4 {
        let seen = read(&tools.file(&format!("seen.{}", 4 * cell + 1)));
        assert_eq!(seen["run"]["complete"], false, "before cell {cell}");
        let mut want = vec![OK; 2 * cell];
        want.resize(8, WAITING);
        assert_eq!(sides(&seen), want, "before cell {cell}");
    }
    assert_eq!(last["run"]["complete"], true);
    assert_eq!(sides(&last), [OK; 8]);
}

#[test]
fn a_file_that_cannot_be_written_fails_before_any_run() {
    let tools = Tools::new(LONG, "");
    let out = tools.file("no-such-dir").join("out.json");
    let err = tools.run(&Stop::when(|| false), &out).unwrap_err();
    assert!(format!("{err:#}").contains("--json-out"), "{err:#}");
    assert!(tools.runs().is_empty());
    assert_eq!(tools.opened.get(), 0);
}

/// A directory in the file's place makes every write fail.
const BLOCK: &str = r#"[ "$n" -eq 1 ] && { rm "$dir/out.json"; mkdir "$dir/out.json"; }"#;

#[test]
fn a_write_that_fails_does_not_stop_the_run_but_fails_it_at_the_end() {
    let tools = Tools::new(LONG, BLOCK);
    let out = tools.file("out.json");
    let err = tools.run(&Stop::when(|| false), &out).unwrap_err();
    assert!(format!("{err:#}").contains("the last write"), "{err:#}");
    assert_eq!(tools.runs().len(), 16);
    let left: Vec<String> = std::fs::read_dir(&tools.dir.dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".tmp"))
        .collect();
    assert_eq!(left, Vec::<String>::new());
}

/// The next cell's write mends it.
#[test]
fn a_write_that_succeeds_again_leaves_the_run_successful() {
    let then = format!("{BLOCK}\n[ \"$n\" -eq 6 ] && rmdir \"$dir/out.json\"");
    let tools = Tools::new(LONG, &then);
    let object = tools.object(&Stop::when(|| false));
    assert_eq!(object["run"]["complete"], true);
}

/// A pull that the stop aborts is no error of the model.
#[test]
fn a_model_that_fails_to_open_as_the_stop_comes_is_stopped_not_an_error() {
    let tools = Tools::new(LONG, "");
    let came = std::rc::Rc::new(Count::new(false));
    let seen = came.clone();
    let stop = Stop::when(move || seen.get());
    let out = tools.file("out.json");
    let cells = [Cell::pp(8, 0)];
    run_of(&cells, &stop, &out, |m| {
        came.set(true);
        let why = "error: pull aborted".to_string();
        Err(Box::new(ModelRun::failed(m.into(), "-".into(), None, why)))
    })
    .unwrap();
    let object = read(&out);
    assert_eq!(object["models"][0]["status"], LEFT);
    assert_eq!(sides(&object), [LEFT; 4]);
}

/// A cell past the trained context is one the run came to: it has its load, stop or not, as a
/// cell the stop left out has not. Linux only: the load is read nowhere else.
#[cfg(target_os = "linux")]
#[test]
fn a_refused_cell_has_its_load_and_a_left_out_one_none() {
    let tools = Tools::new(LONG, "");
    let out = tools.file("out.json");
    // `Tools::open` gives a trained context of 64.
    let cells = [Cell::pp(1000, 0), Cell::pp(8, 0), Cell::pp(2000, 0)];
    run_of(&cells, &tools.stop_in_run(4), &out, |m| Ok(tools.open(m))).unwrap();
    let object = read(&out);
    let cells = &object["models"][0]["cells"];
    for refused in [&cells[0], &cells[2]] {
        assert_eq!(refused["infr"]["status"], "not run: context");
        assert!(refused["load_1min"].is_number(), "{refused}");
    }
    // The stop below counts runs from here.
    std::fs::remove_file(tools.file("runs")).unwrap();
    run_of(
        &[Cell::pp(8, 0), Cell::pp(16, 0), Cell::pp(1000, 0)],
        &tools.stop_in_run(1),
        &out,
        |m| Ok(tools.open(m)),
    )
    .unwrap();
    let cells = &read(&out)["models"][0]["cells"];
    assert!(cells[1]["load_1min"].is_null(), "{cells}");
    assert!(cells[2]["load_1min"].is_number(), "{cells}");
}

/// A child `infr bench` that was signalled exits with the signal's status, even after it
/// printed a figure: that figure is not read.
#[test]
fn a_signalled_infr_child_gives_no_figure_whatever_it_printed() {
    let child = Stub::new("echo '[{\"reps_ts\": [4, 4], \"mtp_ts\": 4}]'; exit 143");
    let mb = bench_harness(child.exe.clone(), Vec::new());
    let mut prov = Provenance::default();
    let standard = mb.standard_infr(&Cell::pp(8, 0), 2, None, &mut prov);
    assert!(standard.is_err(), "{standard:?}");
    assert!(prov.infr.is_none(), "nor its placement");
    let other = mb.infr_json(2, &[]);
    assert!(other.is_err(), "{other:?}");
}
