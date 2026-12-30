//! What the MoE, EXL3 and recurrent families share: cases that drive the recorder (or one kernel)
//! directly, not through a graph op, so each case can hand a kernel exactly the inputs it reads and
//! read back exactly what it writes. A MoE router, an expert GEMM or a recurrence is one stage of
//! an op that runs several kernels; going through the op would put every stage's rounding into one
//! output and hide which kernel made it.
//!
//! A case names the stems it must dispatch (the run's recorded grids must be exactly those) and
//! the one stem it judges, whose row must name the case's family. The run records precision tags
//! under an open op, as a graph run files them: every tag is held to the table (`check_tag`), the
//! log must find no dispatch inconsistent with what its input was rounded to, and where the case
//! names the precision its judged kernel declares, that kernel's tag must carry it. What it returns
//! is
//! [`Judged`]: a score against the bound (and, where the RMS is judged, its floor), a failure of
//! an exact check where the kernel's output is spec-exact (codes, selections, moves), and a note
//! the report prints.

use super::elementwise::{backend, device_of, shown, verdict};
use crate::VulkanBackend;
use crate::precision_table::{TABLE, check_tag, row_of};
use crate::recorder::Recorder;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::precision::{Phase, Precision};
use infr_core::tensor::{DType, TensorDesc};
use infr_testkit::bound::Score;
use std::collections::BTreeSet;

/// What one case measured.
pub(super) struct Judged {
    /// The outputs held to a bound, where the case has any.
    pub(super) score: Option<Score>,
    /// Whether the score's RMS is judged against its floor.
    pub(super) rms: bool,
    /// A failed exact check (a code, a selection, a moved value that is not the one moved).
    pub(super) fail: Option<String>,
    /// What the report prints after the score.
    pub(super) note: String,
    /// Per model of the kernel's order (the floor's first, then the candidates the measurement
    /// tries): its name, how many outputs differ from it bit for bit, and how many were compared.
    pub(super) order: Vec<(&'static str, usize, usize)>,
}

impl Judged {
    /// The verdict: the exact checks, then the bound (and the RMS where judged).
    pub(super) fn verdict(&self) -> Result<(), String> {
        if let Some(why) = &self.fail {
            return Err(why.clone());
        }
        match &self.score {
            Some(s) => verdict(s, self.rms),
            None => Ok(()),
        }
    }
}

/// How a case runs on a backend.
pub(super) type RunCase = Box<dyn Fn(&VulkanBackend) -> Result<Judged, String>>;

/// One case of such a family.
pub(super) struct DirectCase {
    pub(super) family: &'static str,
    pub(super) label: String,
    /// Every stem the case dispatches.
    pub(super) stems: Vec<&'static str>,
    /// The stem whose output is judged; its row names `family`.
    pub(super) judged: &'static str,
    pub(super) tune: &'static [(&'static str, &'static str)],
    /// The precision the judged kernel must declare, where it declares one.
    pub(super) prec: Option<Precision>,
    pub(super) run: RunCase,
}

/// Open an op on `be`'s precision log, so the dispatches a case records directly are filed as a
/// graph op's are (the log files nothing outside an op). The op is a `Linear`, which the log
/// classifies as a matrix op: the role is not what the checks read; the kernel and its tag are.
pub(super) fn open_op(be: &VulkanBackend) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 1], DType::F32));
    let weight = g.weight(TensorDesc::new(vec![1, 1], DType::F32));
    let dst = g.output(TensorDesc::new(vec![1, 1], DType::F32));
    g.push(Op::Linear {
        x,
        weight,
        dst,
        m: 1,
        in_f: 1,
        out_f: 1,
        w_off: 0,
    });
    be.record_precision();
    be.op_phase(Phase::Prefill);
    be.precision_log().begin_op(&g, 0, &g.ops[0]);
}

/// The run's tags against the table, the log's consistency, and the judged kernel's declared
/// precision against `prec`.
fn check_tags(be: &VulkanBackend, judged: &str, prec: Option<Precision>) -> Result<(), String> {
    let tags = be.precision_log().tags();
    let refused: Vec<String> = tags.iter().filter_map(|t| check_tag(t).err()).collect();
    if !refused.is_empty() {
        return Err(refused.join("; "));
    }
    let report = be.precision();
    let phase = report.phase(Phase::Prefill);
    if !phase.inconsistent.is_empty() {
        return Err(format!("inconsistent dispatches: {phase}"));
    }
    if let Some(want) = prec {
        let got: Vec<Option<Precision>> = tags
            .iter()
            .filter(|t| t.kernel == judged)
            .map(|t| t.prec)
            .collect();
        if got != [Some(want)] {
            return Err(format!(
                "`{judged}` declared {got:?}, expected the one {want:?}"
            ));
        }
    }
    Ok(())
}

/// Run `case` on `be`: check its row, the stems it dispatched, and what it measured.
pub(super) fn run_direct_on(
    case: &DirectCase,
    be: &VulkanBackend,
) -> (Result<Judged, String>, String) {
    let device = device_of(be);
    let checked = (|| {
        let row = row_of(TABLE, case.judged)?;
        if row.case != Some(case.family) {
            return Err(format!(
                "`{}`'s row names {:?}, not `{}`",
                case.judged, row.case, case.family
            ));
        }
        open_op(be);
        let (out, grids) = crate::recorder::capture_test_grids(|| (case.run)(be));
        let ran: BTreeSet<&str> = grids.iter().map(|(k, _)| *k).collect();
        let want: BTreeSet<&str> = case.stems.iter().copied().collect();
        if ran != want {
            return Err(format!("dispatched {ran:?}, expected {want:?}"));
        }
        check_tags(be, case.judged, case.prec)?;
        out
    })();
    (checked, device)
}

/// Run `case` on a fresh backend: check its row, the stems it dispatched, and what it measured.
/// `None` where no device opens.
pub(super) fn run_direct(case: &DirectCase) -> Option<(Result<Judged, String>, String)> {
    let be = backend(case.tune)?;
    Some(run_direct_on(case, &be))
}

/// Run every case of `cases` (the family `id`) with `run_one` and hold each to its checks.
pub(super) fn run_direct_cases(
    id: &str,
    cases: &[DirectCase],
    mut run_one: impl FnMut(&DirectCase) -> Option<(Result<Judged, String>, String)>,
) {
    let (mut ran, mut failures) = (0, Vec::new());
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    let mut device = None;
    for case in cases.iter().filter(|c| c.family == id) {
        let Some((result, dev)) = run_one(case) else {
            assert!(
                ran == 0,
                "{id}: no device opened for `{}` after {ran} cases",
                case.label
            );
            infr_testkit::note_skip(&format_args!("{id}: no Vulkan device"));
            return;
        };
        ran += 1;
        device = Some(dev);
        let stem = case.judged;
        match result {
            Ok(j) => {
                let v = j.verdict();
                let score = j.score.as_ref().map(|s| shown(s, j.rms));
                say!(
                    "{id} {:<46} {stem:<26} {} {}{}",
                    case.label,
                    if v.is_ok() { "PASS" } else { "FAIL" },
                    score.as_deref().unwrap_or("exact"),
                    if j.note.is_empty() {
                        String::new()
                    } else {
                        format!("; {}", j.note)
                    }
                );
                if let Some(s) = &j.score {
                    worst = worst.max(s.worst_ratio);
                    if j.rms {
                        worst_rms = worst_rms.max(s.rms_over_floor());
                    }
                }
                if let Err(why) = v {
                    failures.push(format!("{} `{stem}`: {why}", case.label));
                }
            }
            Err(why) => failures.push(format!("{} `{stem}`: {why}", case.label)),
        }
    }
    assert!(ran > 0, "{id}: the family has no case");
    say!(
        "RAN {id} on {}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its \
         floor {worst_rms:.3}",
        device.as_deref().unwrap_or("no device")
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

/// Run every case of `cases` (the family `id`) and hold each to its checks.
pub(super) fn run_direct_family(id: &str, cases: Vec<DirectCase>) {
    run_direct_cases(id, &cases, run_direct);
}

/// MEASUREMENT: each case of `cases` that reports order figures, printed per model of the
/// kernel's order (the floor's, then the candidates): whether the GPU's output equals it bit for
/// bit. Gates nothing (a driver may contract or reorder within what the spec allows).
pub(super) fn measure_direct_orders(what: &str, cases: Vec<DirectCase>) {
    for case in &cases {
        match run_direct(case) {
            None => infr_testkit::note_skip(&format_args!(
                "order {what} `{}`: no Vulkan device",
                case.judged
            )),
            Some((Err(why), _)) => {
                infr_testkit::note_skip(&format_args!("order {what} `{}`: {why}", case.judged))
            }
            Some((Ok(j), dev)) => {
                for (model, d, n) in j.order {
                    if d == 0 {
                        say!(
                            "order {what} `{}` {} on {dev}, {model}: matches bit for bit ({n} \
                             outputs)",
                            case.judged,
                            case.label
                        );
                    } else {
                        say!(
                            "order {what} `{}` {} on {dev}, {model}: {d} of {n} outputs differ",
                            case.judged,
                            case.label
                        );
                    }
                }
            }
        }
    }
}

// ─── buffers ──────────────────────────────────────────────────────────────────────────────────

/// `bytes`, zero-padded to whole words, in a fresh buffer of `usage`.
pub(super) fn up(be: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let mut v = bytes.to_vec();
    v.resize(v.len().next_multiple_of(4).max(4), 0);
    let b = be.alloc(v.len(), usage).expect("allocate a case buffer");
    be.upload(b.as_ref(), &v).expect("upload a case buffer");
    b
}

pub(super) fn up_f32(be: &VulkanBackend, v: &[f32], usage: BufferUsage) -> Box<dyn Buffer> {
    up(be, bytemuck::cast_slice(v), usage)
}

pub(super) fn up_u32(be: &VulkanBackend, v: &[u32]) -> Box<dyn Buffer> {
    up(be, bytemuck::cast_slice(v), BufferUsage::Activations)
}

/// A zeroed buffer of `bytes` bytes.
pub(super) fn zeros(be: &VulkanBackend, bytes: usize) -> Box<dyn Buffer> {
    up(be, &vec![0u8; bytes], BufferUsage::Activations)
}

/// The first `bytes` bytes of `b`.
pub(super) fn down(be: &VulkanBackend, b: &dyn Buffer, bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    be.download(b, &mut out).expect("download a case buffer");
    out
}

pub(super) fn down_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    bytemuck::cast_slice(&down(be, b, n * 4)).to_vec()
}

pub(super) fn down_u32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<u32> {
    bytemuck::cast_slice(&down(be, b, n * 4)).to_vec()
}

/// Record what `f` records on one recorder and run it.
pub(super) fn record(
    be: &VulkanBackend,
    f: impl FnOnce(&Recorder<'_>) -> Result<(), String>,
) -> Result<(), String> {
    let rec = be.recorder().map_err(|e| e.to_string())?;
    if let Err(e) = f(&rec) {
        let _ = rec.discard(); // the recording error is the one to report
        return Err(e);
    }
    rec.finish().map_err(|e| e.to_string())
}
