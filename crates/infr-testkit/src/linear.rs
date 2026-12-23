//! `Op::Linear` parity cases: drive one through a backend and score it.

use crate::{
    dequant_oracle, f16_bytes, f32_bytes, gen_f32, nan_max, ref_linear, run_graph, synth_weight,
};
use infr_core::backend::Backend;
use infr_core::decode_spec::WEIGHT_QUANTS;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc};

/// One `Op::Linear` parity case: `dst[m, out_f] = x[m, in_f] · w[out_f, in_f]ᵀ` with `w` uploaded
/// as its RAW `dtype` bytes.
#[derive(Clone, Copy, Debug)]
pub struct LinearCase {
    pub dtype: DType,
    pub m: usize,
    pub in_f: usize,
    pub out_f: usize,
    /// Seed for both the synthetic weight and the activations, so a case is reproducible.
    pub seed: u32,
}

impl LinearCase {
    pub fn new(dtype: DType, m: usize, in_f: usize, out_f: usize) -> Self {
        Self {
            dtype,
            m,
            in_f,
            out_f,
            seed: 0x5eed,
        }
    }

    pub fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }
}

/// What a parity case measured.
#[derive(Clone, Debug)]
pub struct CaseReport {
    pub dtype: DType,
    pub m: usize,
    pub in_f: usize,
    pub out_f: usize,
    /// Max absolute deviation from the oracle.
    pub abs: f32,
    /// `abs / max|oracle|` — the number tolerances are stated in.
    pub rel: f32,
    /// `max|oracle|`; a case whose oracle is all-zero is VACUOUS, not passing.
    pub ref_mag: f32,
    /// Tolerance the case was scored against.
    pub tol: f32,
}

impl CaseReport {
    /// A case passes when it is non-vacuous AND inside tolerance.
    pub fn ok(&self) -> bool {
        self.ref_mag > 1e-3 && self.rel < self.tol
    }

    pub fn line(&self) -> String {
        let v = if self.ref_mag > 1e-3 {
            ""
        } else {
            "  << VACUOUS (oracle is all-zero)"
        };
        format!(
            "{:8?} m={:<3} {}x{} rel={:.3e} abs={:.3e} max|ref|={:.3e} tol={:.1e}{}{}",
            self.dtype,
            self.m,
            self.in_f,
            self.out_f,
            self.rel,
            self.abs,
            self.ref_mag,
            self.tol,
            if self.rel < self.tol { "" } else { "  << OVER" },
            v
        )
    }
}

/// The synthetic `(weight bytes, activations)` a [`LinearCase`] stands for — the same pair
/// [`check_linear`] scores, exposed so a caller can drive TWO backends (or two modes of one
/// backend) on identical inputs and compare them to each other instead of to the oracle.
pub fn case_inputs(case: LinearCase) -> (Vec<u8>, Vec<f32>) {
    let LinearCase {
        dtype,
        m,
        in_f,
        out_f,
        seed,
    } = case;
    let n = out_f * in_f;
    let w_bytes = if dtype == DType::F16 {
        f16_bytes(&gen_f32(n, seed as usize))
    } else if dtype == DType::F32 {
        f32_bytes(&gen_f32(n, seed as usize))
    } else {
        synth_weight(dtype, n, seed)
    };
    (w_bytes, gen_f32(m * in_f, seed as usize ^ 0x9e37))
}

/// Run one [`LinearCase`] on `be` and return the backend's raw output — [`check_linear`] without
/// the scoring. Use it to compare two backends (e.g. `CpuBackend::new()` vs
/// `CpuBackend::reference()`) on byte-identical inputs.
pub fn run_linear(be: &dyn Backend, case: LinearCase) -> Vec<f32> {
    let LinearCase {
        dtype,
        m,
        in_f,
        out_f,
        ..
    } = case;
    let (w_bytes, x) = case_inputs(case);
    let mut g = Graph::new();
    let xid = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wid = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    run_graph(
        be,
        &g,
        &[(xid, f32_bytes(&x)), (wid, w_bytes)],
        dst,
        m * out_f,
    )
}

/// Build + run one `Op::Linear` case on `be` and score it against the oracle
/// (`dequant_block` of the SAME bytes, then [`ref_linear`]).
///
/// The oracle is deliberately the HOST DECODE, not another backend: comparing two backends only
/// proves they agree, while comparing to `dequant_block` proves the device decoder implements the
/// format. `tol` is a RELATIVE bound against `max|oracle|` — see each call site for its rationale.
pub fn check_linear(be: &dyn Backend, case: LinearCase, tol: f32) -> CaseReport {
    let LinearCase {
        dtype,
        m,
        in_f,
        out_f,
        ..
    } = case;
    let (w_bytes, x) = case_inputs(case);
    let w_ref = dequant_oracle(dtype, &w_bytes);
    let want = ref_linear(&x, &w_ref, m, in_f, out_f);

    let mut g = Graph::new();
    let xid = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wid = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let got = run_graph(
        be,
        &g,
        &[(xid, f32_bytes(&x)), (wid, w_bytes)],
        dst,
        m * out_f,
    );
    score(case, &want, &got, tol)
}

/// Score a backend's `got` against the oracle's `want` for `case`.
pub fn score(case: LinearCase, want: &[f32], got: &[f32], tol: f32) -> CaseReport {
    let LinearCase {
        dtype,
        m,
        in_f,
        out_f,
        ..
    } = case;
    assert_eq!(want.len(), got.len(), "oracle and backend output lengths");
    let abs = want
        .iter()
        .zip(got)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, nan_max);
    let ref_mag = want.iter().map(|v| v.abs()).fold(0.0, nan_max);
    CaseReport {
        dtype,
        m,
        in_f,
        out_f,
        abs,
        rel: abs / ref_mag.max(1e-3),
        ref_mag,
        tol,
    }
}

/// Every real GGUF weight quant as a `LinearCase` at the given shape. `in_f * out_f` must be a
/// multiple of 256 (the largest block size) so one shape covers every format — 256×8 works.
pub fn weight_quant_cases(m: usize, in_f: usize, out_f: usize) -> Vec<LinearCase> {
    assert_eq!(
        (in_f * out_f) % 256,
        0,
        "in_f*out_f must be a multiple of 256 so every block size divides it"
    );
    WEIGHT_QUANTS
        .iter()
        .enumerate()
        .map(|(i, &dt)| LinearCase::new(dt, m, in_f, out_f).with_seed(0x201 + i as u32))
        .collect()
}

/// A whole sweep's worth of reports plus a label, so a test can print every number and then fail
/// ONCE with all the offenders — a per-case `assert!` hides how many formats are broken.
#[derive(Debug)]
pub struct SweepReport {
    pub label: String,
    pub cases: Vec<CaseReport>,
}

impl SweepReport {
    /// Print every case, then panic listing the failures (if any).
    pub fn assert_ok(&self) {
        for c in &self.cases {
            // print-ok: infr-testkit is the shared TEST harness — every caller is a `#[test]`, and
            // this is the per-case line the failing assertion below is read against. Category 3
            // (test output) applies to the crate's whole public surface.
            println!("[{}] {}", self.label, c.line());
        }
        let bad: Vec<String> = self
            .cases
            .iter()
            .filter(|c| !c.ok())
            .map(|c| c.line())
            .collect();
        assert!(
            bad.is_empty(),
            "{}: {} of {} parity cases failed:\n  {}",
            self.label,
            bad.len(),
            self.cases.len(),
            bad.join("\n  ")
        );
    }
}

/// Run `cases` on `be`, scoring each with `tol(dtype)`. `fresh` is called before every case to get
/// the backend to run it on — some backends key a dequantized-weight cache by the weight buffer's
/// raw device address, so back-to-back single-op cases must not share one (a freed buffer's
/// address can be recycled, and a stale cache hit would feed the previous format's rows).
pub fn sweep_linear<B: Backend>(
    label: &str,
    cases: &[LinearCase],
    tol: impl Fn(DType) -> f32,
    mut fresh: impl FnMut() -> B,
) -> SweepReport {
    SweepReport {
        label: label.to_string(),
        cases: cases
            .iter()
            .map(|&c| {
                let be = fresh();
                check_linear(&be, c, tol(c.dtype))
            })
            .collect(),
    }
}

/// Run `cases` on ONE long-lived backend. Use when the backend has no address-keyed weight cache
/// (the CPU interpreter, Vulkan) — much faster than re-creating a device per case.
pub fn sweep_linear_on(
    label: &str,
    be: &dyn Backend,
    cases: &[LinearCase],
    tol: impl Fn(DType) -> f32,
) -> SweepReport {
    SweepReport {
        label: label.to_string(),
        cases: cases
            .iter()
            .map(|&c| check_linear(be, c, tol(c.dtype)))
            .collect(),
    }
}
