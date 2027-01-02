#![cfg(not(target_os = "macos"))]
//! The narrow and the wide builds of the one-row norms at the widths around
//! `rmsnorm.wide_min_dim`, which every build here that has a wide twin follows.
//!
//! A time is a chain of one step, each reading what the one before wrote, with a full barrier
//! before every dispatch (`debug.full_barrier`) as in decode, divided by the chain's length. No
//! timestamp falls between two steps, so none can charge one dispatch's end to the next.
//!
//! Every run checks, per variant and width, that the step dispatched exactly the kernels its
//! label claims and that the chain stays finite. The table is printed only under
//! `INFR_MEASURE=1`, in microseconds per step: one round is the variants in order and then in
//! reverse, and a first round warms the clocks and is left out. Run:
//!   INFR_MEASURE=1 INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --test norm_width_bench -- --ignored --nocapture

use std::sync::Arc;

use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::{Recorder, VulkanBackend};

const DIMS: [usize; 10] = [256, 512, 640, 768, 896, 1024, 1152, 1536, 2048, 4096];
const EPS: f32 = 1e-6;
/// Steps in one timed chain.
const MEASURE_STEPS: usize = 1000;
/// Measured rounds, after the warm-up round.
const MEASURE_ROUNDS: usize = 5;
/// The chain of a run that only checks.
const CHECK_STEPS: usize = 4;

/// What one link of a chain records.
#[derive(Clone, Copy)]
enum Step {
    Norm,
    NormThenQuant,
    NormQ8,
    AddNorm,
    AddNormThenQuant,
    AddNormQ8,
    NormActQuant,
    ActQuant,
}

struct Variant {
    label: &'static str,
    /// Which backend records it: the one whose tuning takes every wide build, or none.
    wide: bool,
    step: Step,
    /// The kernels one step dispatches, sorted.
    kernels: &'static [&'static str],
}

const fn variant(
    label: &'static str,
    wide: bool,
    step: Step,
    kernels: &'static [&'static str],
) -> Variant {
    Variant {
        label,
        wide,
        step,
        kernels,
    }
}

const VARIANTS: &[Variant] = &[
    variant("rmsnorm", false, Step::Norm, &["rmsnorm"]),
    variant("rmsnorm_wide", true, Step::Norm, &["rmsnorm_wide"]),
    variant(
        "rmsnorm + quant_q8",
        false,
        Step::NormThenQuant,
        &["quant_q8", "rmsnorm"],
    ),
    variant(
        "rmsnorm_wide + quant_q8",
        true,
        Step::NormThenQuant,
        &["quant_q8", "rmsnorm_wide"],
    ),
    variant("rmsnorm_wide_q8", true, Step::NormQ8, &["rmsnorm_wide_q8"]),
    variant("rmsnorm_q8", false, Step::NormQ8, &["rmsnorm_q8"]),
    variant("add_rmsnorm", false, Step::AddNorm, &["add_rmsnorm"]),
    variant(
        "add_rmsnorm_wide",
        true,
        Step::AddNorm,
        &["add_rmsnorm_wide"],
    ),
    variant(
        "add_rmsnorm + quant_q8",
        false,
        Step::AddNormThenQuant,
        &["add_rmsnorm", "quant_q8"],
    ),
    variant(
        "add_rmsnorm_wide + quant_q8",
        true,
        Step::AddNormThenQuant,
        &["add_rmsnorm_wide", "quant_q8"],
    ),
    variant(
        "add_rmsnorm_wide_q8",
        true,
        Step::AddNormQ8,
        &["add_rmsnorm_wide_q8"],
    ),
    variant(
        "add_rmsnorm_q8",
        false,
        Step::AddNormQ8,
        &["add_rmsnorm_q8"],
    ),
    variant(
        "rmsnorm_act_quant",
        false,
        Step::NormActQuant,
        &["rmsnorm_act_quant"],
    ),
    variant(
        "rmsnorm_act_quant_wide",
        true,
        Step::NormActQuant,
        &["rmsnorm_act_quant_wide"],
    ),
    variant("act_quant", false, Step::ActQuant, &["act_quant"]),
    variant("act_quant_wide", true, Step::ActQuant, &["act_quant_wide"]),
];

/// One backend's buffers for one width.
struct Chain {
    /// Step `k` reads `links[k % 2]` and writes the other.
    links: [Box<dyn Buffer>; 2],
    w: Box<dyn Buffer>,
    addend: Box<dyn Buffer>,
    residual: Box<dyn Buffer>,
    qa: Box<dyn Buffer>,
    dact: Box<dyn Buffer>,
    sact: Box<dyn Buffer>,
    dim: usize,
}

impl Chain {
    fn new(be: &VulkanBackend, dim: usize) -> Self {
        let alloc = |bytes| be.alloc(bytes, BufferUsage::Activations).unwrap();
        let filled = |f: &dyn Fn(usize) -> f32| {
            let v: Vec<f32> = (0..dim).map(f).collect();
            let b = alloc(dim * 4);
            be.upload(b.as_ref(), bytemuck::cast_slice(&v)).unwrap();
            b
        };
        let x = |i: usize| ((i * 37 % 101) as f32 - 50.0) * 0.02;
        Self {
            links: [filled(&x), filled(&x)],
            // Signs only: a norm's output is then the next norm's input up to those signs, so a
            // long chain neither grows nor drains any element into denormals.
            w: filled(&|i| if i % 7 == 3 { -1.0 } else { 1.0 }),
            addend: filled(&|i| ((i % 13) as f32 - 6.0) * 0.05),
            residual: alloc(dim * 4),
            qa: alloc(dim),
            dact: alloc(dim / 32 * 2),
            sact: alloc(dim / 32 * 2),
            dim,
        }
    }

    fn record(&self, rec: &Recorder<'_>, step: Step, k: usize) {
        let (x, y) = (self.links[k % 2].as_ref(), self.links[(k + 1) % 2].as_ref());
        let (w, b, res) = (
            self.w.as_ref(),
            self.addend.as_ref(),
            self.residual.as_ref(),
        );
        let (qa, dact, sact) = (self.qa.as_ref(), self.dact.as_ref(), self.sact.as_ref());
        let dim = self.dim;
        match step {
            Step::Norm => rec.rmsnorm(x, w, y, 1, dim, EPS),
            Step::NormThenQuant => {
                rec.rmsnorm(x, w, y, 1, dim, EPS);
                rec.quant_q8(y, qa, dact, sact, 1, dim);
            }
            Step::NormQ8 => rec.rmsnorm_q8(x, w, y, qa, dact, sact, 1, dim, EPS),
            Step::AddNorm => rec.add_rmsnorm(x, b, w, res, y, 1, dim, EPS),
            Step::AddNormThenQuant => {
                rec.add_rmsnorm(x, b, w, res, y, 1, dim, EPS);
                rec.quant_q8(y, qa, dact, sact, 1, dim);
            }
            Step::AddNormQ8 => {
                rec.add_rmsnorm_q8(x, b, w, res, y, qa, dact, sact, 1, dim, EPS);
            }
            Step::NormActQuant => rec.rmsnorm_act_quant(x, w, y, 1, dim, EPS),
            Step::ActQuant => rec.act_quant(x, y, 1, dim),
        }
    }

    /// Microseconds of one step of a chain of `steps`.
    fn time(&self, be: &VulkanBackend, step: Step, steps: usize) -> f64 {
        let report = infr_vulkan::bench::run(be, steps, |rec, k| {
            self.record(rec, step, k);
            Ok(())
        })
        .unwrap();
        report.gpu_ns as f64 / steps as f64 / 1e3
    }

    fn assert_finite(&self, be: &VulkanBackend) {
        for link in &self.links {
            let mut v = vec![0f32; self.dim];
            be.download(link.as_ref(), bytemuck::cast_slice_mut(&mut v))
                .unwrap();
            assert!(
                v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0),
                "dim {}: the chain's values are not finite and non-zero",
                self.dim
            );
        }
    }
}

/// A backend with every wide norm build on (`wide`) or off, and a full barrier before every
/// dispatch.
fn backend(wide: bool) -> VulkanBackend {
    let tune: &[(&str, &str)] = if wide {
        &[("rmsnorm.wide", "true"), ("rmsnorm.wide_min_dim", "1")]
    } else {
        &[("rmsnorm.wide", "false")]
    };
    let mut cfg = infr_testkit::gpu_env::env_config_with_tune(tune);
    cfg.debug.full_barrier = true;
    VulkanBackend::new_with(Arc::new(cfg)).unwrap()
}

#[test]
#[ignore = "requires a Vulkan GPU; a microbenchmark"]
fn norm_width_bench() {
    let measure = infr_testkit::measure_requested();
    let (steps, rounds) = if measure {
        (MEASURE_STEPS, MEASURE_ROUNDS)
    } else {
        (CHECK_STEPS, 1)
    };
    let backends = [backend(false), backend(true)];
    let card = backends[0].capabilities().name;
    if measure {
        println!("norm width bench on {card}: us per step, chains of {steps}, {rounds} rounds");
    }
    for dim in DIMS {
        let chains = [Chain::new(&backends[0], dim), Chain::new(&backends[1], dim)];
        let on = |v: &Variant| {
            let i = usize::from(v.wide);
            (&backends[i], &chains[i])
        };
        for v in VARIANTS {
            let (be, chain) = on(v);
            be.reset_run_state();
            chain.time(be, v.step, CHECK_STEPS);
            assert_eq!(
                be.used_kernel_names(),
                v.kernels,
                "{} at dim {dim} on {card}",
                v.label
            );
        }
        let mut us = vec![Vec::with_capacity(rounds); VARIANTS.len()];
        // Round 0 warms the clocks and is not kept.
        for round in 0..=rounds {
            let mut sum = vec![0f64; VARIANTS.len()];
            let order = (0..VARIANTS.len()).chain((0..VARIANTS.len()).rev());
            for i in order {
                let (be, chain) = on(&VARIANTS[i]);
                sum[i] += chain.time(be, VARIANTS[i].step, steps);
            }
            if round > 0 {
                for (kept, s) in us.iter_mut().zip(sum) {
                    kept.push(s / 2.0);
                }
            }
        }
        for (chain, be) in chains.iter().zip(&backends) {
            chain.assert_finite(be);
        }
        if !measure {
            continue;
        }
        for (v, rounds_us) in VARIANTS.iter().zip(&mut us) {
            let each: Vec<String> = rounds_us.iter().map(|t| format!("{t:.2}")).collect();
            rounds_us.sort_by(f64::total_cmp);
            let median = rounds_us[rounds_us.len() / 2];
            println!(
                "dim {dim:>4} {:<28} median {median:>8.2}  rounds {}",
                v.label,
                each.join(" ")
            );
        }
    }
}
