//! The three-way measurement: CPU production and each Vulkan configuration against the CPU
//! reference.

use super::{
    Case, DIAGNOSIS_CONFIGS, GPU_CONFIGS, GpuConfig, Reference, deep_host_fits, env_tol_depth_raw,
    forced_along, integrated_device, line, open_case, open_deep_case, parse_tol_depth, ref_cache,
    reference_case, required_case, route_line, rows_line, score,
};
use infr_llama::seam::{ForcedLogits, ForcedOn, GreedyTail, PrefillHead};
use infr_llama::tolerance::gate;
use infr_llama::tolerance::oracle::{Pick, Query, RefCache, Seconds};

/// The prompt indices of `case` that `prompts` (`INFR_TOL_PROMPTS`) selects, in order.
pub fn selected_prompts(n_prompts: usize, prompts: Option<&[usize]>) -> Vec<usize> {
    (0..n_prompts)
        .filter(|pi| prompts.is_none_or(|p| p.contains(pi)))
        .collect()
}

/// The prompts a measurement of `n_prompts` takes under `INFR_TOL_PROMPTS` (`prompts`); an
/// error where that is none of them, so that a measurement of nothing is not one that passed.
pub fn measured_prompts(n_prompts: usize, prompts: Option<&[usize]>) -> Result<Vec<usize>, String> {
    let selected = selected_prompts(n_prompts, prompts);
    if selected.is_empty() {
        return Err(format!(
            "INFR_TOL_PROMPTS={prompts:?} selects none of the {n_prompts} prompts"
        ));
    }
    Ok(selected)
}

/// The configurations a measurement runs under `INFR_TOL_ONLY` (`only`): the gate's, or those
/// named, the diagnosis ones among them; an error where that is none.
pub fn measured_configs(only: Option<&[String]>) -> Result<Vec<&'static GpuConfig>, String> {
    let named = |name: &str| only.is_some_and(|o| o.iter().any(|n| n == name));
    let gated = GPU_CONFIGS
        .iter()
        .filter(|c| only.is_none() || named(c.name));
    let diagnosis = DIAGNOSIS_CONFIGS.iter().filter(|c| named(c.name));
    let configs: Vec<_> = gated.chain(diagnosis).collect();
    if configs.is_empty() {
        return Err(format!("INFR_TOL_ONLY={only:?} names no configuration"));
    }
    Ok(configs)
}

/// The reference [`gate::Case`] for [`measure`]: [`reference_case`] restricted to the prompt
/// indices in `selected`, so the reference model loads under [`reference_engine_config`] (with the
/// environment's rope and no GPU settings) and keys the cache identically to [`gate`] and
/// [`gate_deep`].
pub fn measure_reference_case(case: &Case, selected: &[usize]) -> gate::Case {
    let mut ref_case = reference_case(case);
    // The list's indices are into all the prompts, and a measurement reads no list.
    ref_case.emulated_prompts = gate::EmulatedPrompts::All;
    ref_case.prompts = selected
        .iter()
        .map(|&pi| case.prompts[pi].clone())
        .collect();
    ref_case
}

/// Build [`Reference`] for `ref_case`, serving and storing through `cache` when given (with the
/// same canary check as [`gate`] and [`gate_deep`]).
pub fn reference_with_cache<'a>(
    ref_case: &'a gate::Case,
    cache: Option<&'a RefCache>,
) -> Reference<'a> {
    match cache {
        Some(c) => Reference::cached(ref_case, c),
        None => Reference::new(ref_case),
    }
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// Resolve the per-configuration KV reference for [`measure`] through `reference`'s oracle (and
/// therefore its cache), returning `(kv_reference, computed_secs, read_secs)`.
pub fn measure_kv_reference(
    reference: &Reference<'_>,
    r: &ForcedLogits,
    kv: Option<(&str, &str)>,
) -> (Option<ForcedLogits>, f64, f64) {
    let Some((k, v)) = kv else {
        return (None, 0.0, 0.0);
    };
    let before = reference.oracle().seconds();
    let kv_ref = reference
        .along_kv(r, (k, v))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let after = reference.oracle().seconds();
    (
        Some(kv_ref),
        (after.computed - before.computed).max(0.0),
        (after.read - before.read).max(0.0),
    )
}

/// The three reference-timing summary lines matching [`gate::check_cached`].
pub fn format_ref_time_lines(key: &str, spent: Seconds) -> [String; 3] {
    [
        format!(
            "time {key}: the CPU reference's weights hashed {:.1}s",
            spent.hashed
        ),
        format!(
            "time {key}: the CPU reference computed {:.1}s",
            spent.computed
        ),
        format!(
            "time {key}: the CPU reference read from the cache {:.1}s",
            spent.read
        ),
    ]
}

/// The three-way measurement on one model: CPU production against the CPU reference, then each
/// [`GPU_CONFIGS`] entry against the CPU reference (run with the configuration's KV format) and
/// against CPU production. Both the main CPU reference (shallow or deep) and each configuration's
/// `reference_kv` CPU reference are served from and stored in [`ref_cache`] (`INFR_TOL_REFCACHE`),
/// keyed and canaried as [`gate`] and [`gate_deep`] do. `INFR_TOL_REPLAY=0` runs the Vulkan
/// decode on the per-token static path (what the scratch mutations need). `INFR_TOL_SPLIT` (a
/// token count) moves the end of the prompt: the reference's greedy sequence is kept, its first
/// that-many tokens are fed as the prompt and the rest forced, so the same positions are scored
/// with the prefill-to-decode boundary elsewhere; the forced run refuses a prompt shorter than its
/// batched prefill needs (the check at the top of `seam::forced_run`). `INFR_TOL_ROWS` adds a
/// [`rows_line`] per comparison and the kernels the run built. On a routed-expert model every run
/// is forced along the reference's expert selections and a [`route_line`] per comparison gives its
/// own; `INFR_TOL_OWN_ROUTING` leaves the CPU production and Vulkan runs on their own routers'
/// selections instead (what a user gets), the comparison a router near tie throws off
/// (`docs/testing/gpu-tolerance.md`), for telling a routing difference from an arithmetic one. The
/// `{name}-cpuprod` lines then compare two runs that each followed their own routers, not one
/// routing. `INFR_TOL_DEPTH` (a positive token count, [`parse_tol_depth`]) scores the deep case at
/// that depth instead ([`open_deep_case`]): its tail and decode rows, against the reference alone
/// (no CPU production run), once the host has the memory for it ([`deep_host_verdict`]).
pub fn measure(key: &str) {
    let Some(measurement) = Measurement::open(key, integrated_device) else {
        return;
    };
    let reference = reference_with_cache(&measurement.ref_case, ref_cache());
    measurement.score(&reference, &measurement.live(), true);
}

/// One model's measurement as the environment asks for it ([`measure`]), opened.
pub struct Measurement {
    key: String,
    pub case: Case,
    pub ref_case: gate::Case,
    depth: Option<usize>,
    configs: Vec<&'static GpuConfig>,
    static_decode: bool,
    submit: Option<usize>,
    ubatch: Option<usize>,
    head: PrefillHead,
    split: Option<usize>,
    rows: bool,
    own_routing: bool,
    selected: Vec<usize>,
}

impl Measurement {
    /// `None` without the model or without the host memory for its deep case (`integrated` says
    /// whether the device that would run it shares the host's memory). A panic where the
    /// environment selects no prompt or no configuration.
    pub fn open(key: &str, integrated: impl FnOnce() -> bool) -> Option<Self> {
        let count = |k: &str, v: Option<String>| v.map(|v| v.parse::<usize>().expect(k));
        let depth =
            parse_tol_depth(env_tol_depth_raw().as_deref()).unwrap_or_else(|e| panic!("{e}"));
        let opened = match depth {
            Some(d) => open_deep_case(key, d),
            None => open_case(key),
        };
        let case = required_case(opened, key)?;
        if depth.is_some() && !deep_host_fits(key, &case, integrated()) {
            return None;
        }
        let only: Option<Vec<String>> = std::env::var("INFR_TOL_ONLY")
            .ok()
            .map(|v| v.split(',').map(str::to_string).collect());
        let static_decode =
            infr_testkit::switch("INFR_TOL_REPLAY", std::env::var_os("INFR_TOL_REPLAY"))
                == Some(false);
        // Diagnosis knobs: the submit-splitter cap, the prefill chunk height, which prefill rows
        // get the harness's head, and which prompts run.
        let submit = count("INFR_TOL_SUBMIT", std::env::var("INFR_TOL_SUBMIT").ok());
        let ubatch = count("INFR_TOL_UBATCH", std::env::var("INFR_TOL_UBATCH").ok());
        let head = match std::env::var("INFR_TOL_HEAD").as_deref() {
            Ok("last") => PrefillHead::LastOfChunk,
            Ok("off") => PrefillHead::Off,
            _ => PrefillHead::All,
        };
        let prompts: Option<Vec<usize>> = std::env::var("INFR_TOL_PROMPTS").ok().map(|v| {
            v.split(',')
                .map(|i| i.parse().expect("prompt index"))
                .collect()
        });
        let split = count("INFR_TOL_SPLIT", std::env::var("INFR_TOL_SPLIT").ok());
        let rows =
            infr_testkit::switch("INFR_TOL_ROWS", std::env::var_os("INFR_TOL_ROWS")) == Some(true);
        let own_routing = infr_testkit::switch(
            "INFR_TOL_OWN_ROUTING",
            std::env::var_os("INFR_TOL_OWN_ROUTING"),
        ) == Some(true);
        let selected = measured_prompts(case.prompts.len(), prompts.as_deref())
            .unwrap_or_else(|e| panic!("{e}"));
        let configs = measured_configs(only.as_deref()).unwrap_or_else(|e| panic!("{e}"));
        let ref_case = measure_reference_case(&case, &selected);
        Some(Self {
            key: key.to_string(),
            case,
            ref_case,
            depth,
            configs,
            static_decode,
            submit,
            ubatch,
            head,
            split,
            rows,
            own_routing,
            selected,
        })
    }

    /// The device that makes the measurement's runs now.
    pub fn live(&self) -> Measuring<'_> {
        Measuring(self)
    }

    /// The reference's run the `si`th selected prompt, prompt `pi`, is forced along, and the
    /// prefill rows that are scored.
    fn position(
        &self,
        reference: &Reference<'_>,
        si: usize,
        pi: usize,
    ) -> (PrefillHead, ForcedLogits) {
        // A deep prompt scores its tail, whatever INFR_TOL_HEAD says: every row of it would be
        // gigabytes of logits.
        let head = if self.depth.is_some() {
            self.case.head(&self.case.prompts[pi])
        } else {
            self.head
        };
        let mut r = reference.runs[si].clone();
        if let Some(p) = self.split {
            // The same sequence with the prompt ending at `p`: on the CPU reference the rows are
            // the greedy run's (`forced_run_reproduces_the_cpu_reference_on_every_path`); only
            // which of them the batched prefill produced changes.
            let seq = r.seq;
            assert!(p < seq.len(), "INFR_TOL_SPLIT is past the sequence's end");
            let q = Query {
                prompt: &seq[..p],
                steps: seq.len() - p,
                head: PrefillHead::All,
                pick: Pick::Along(&seq[p..]),
                route: None,
                kv: None,
                denoise: &[],
                denoise_sc: None,
            };
            r = reference
                .oracle()
                .run(&q)
                .expect("cpu reference run at the moved prompt end");
        }
        (head, r)
    }

    /// Make every CPU reference run the measurement reads that no device run decides.
    pub fn prepare(&self, reference: &Reference<'_>) {
        for (si, &pi) in self.selected.iter().enumerate() {
            let (_, r) = self.position(reference, si, pi);
            for &config in &self.configs {
                measure_kv_reference(reference, &r, config.reference_kv);
            }
        }
    }

    /// Ask `device` every run [`Measurement::score`] asks of it, and score none.
    pub fn ask(&self, reference: &Reference<'_>, device: &dyn gate::Device) {
        for (si, &pi) in self.selected.iter().enumerate() {
            let (head, r) = self.position(reference, si, pi);
            for &config in &self.configs {
                device
                    .forced(&gate::ForcedCall {
                        config,
                        head,
                        along: &r,
                        denoise: &self.case.denoise,
                    })
                    .unwrap_or_else(|e| panic!("{} prompt {pi} {}: {e:#}", self.key, config.name));
            }
        }
    }

    /// Score `device`'s runs and print the measurement; `live` where they are made as they are
    /// asked for, so that the time each takes is its run's and is printed.
    pub fn score(&self, reference: &Reference<'_>, device: &dyn gate::Device, live: bool) {
        let (key, model) = (&self.key, &self.case.model);
        for (si, &pi) in self.selected.iter().enumerate() {
            let ids = &self.case.prompts[pi];
            let (head, r) = self.position(reference, si, pi);
            let t0 = std::time::Instant::now();
            // At depth the CPU production run costs minutes and sets no row, so it is left out.
            let prod = self.depth.is_none().then(|| {
                forced_along(
                    model,
                    ForcedOn::Cpu,
                    |_| {},
                    PrefillHead::All,
                    &r,
                    r.routing.as_ref().filter(|_| !self.own_routing),
                )
            });
            let t_prod = t0.elapsed();
            let tag = |what: &str| format!("model={key} prompt={pi} len={} {what}", ids.len());
            if let Some(prod) = &prod {
                println!(
                    "{}",
                    line(&tag("pair=cpuprod-ref"), &score(&r, prod, 0.0, 0.0))
                );
                if let Some(l) = route_line(&tag("pair=cpuprod-ref"), &r, prod) {
                    println!("{l}");
                }
            }
            let mut prompt_kv_computed = 0.0;
            let mut prompt_kv_read = 0.0;
            for &config in &self.configs {
                let &GpuConfig {
                    name,
                    reference_kv: kv,
                    ..
                } = config;
                let (kv_ref, kv_computed, kv_read) = measure_kv_reference(reference, &r, kv);
                prompt_kv_computed += kv_computed;
                prompt_kv_read += kv_read;
                let target_ref = kv_ref.as_ref().unwrap_or(&r);
                let t0 = std::time::Instant::now();
                let g = device
                    .forced(&gate::ForcedCall {
                        config,
                        head,
                        along: &r,
                        denoise: &self.case.denoise,
                    })
                    .unwrap_or_else(|e| panic!("{key} prompt {pi} {name}: {e:#}"));
                let t_gpu = t0.elapsed();
                println!(
                    "{}",
                    line(
                        &tag(&format!("pair={name}-ref")),
                        &score(target_ref, &g, 0.0, 0.0)
                    )
                );
                if let Some(prod) = &prod {
                    println!(
                        "{}",
                        line(
                            &tag(&format!("pair={name}-cpuprod")),
                            &score(prod, &g, 0.0, 0.0)
                        )
                    );
                }
                if let Some(l) = route_line(&tag(&format!("pair={name}-ref")), &r, &g) {
                    println!("{l}");
                }
                if self.rows {
                    println!(
                        "{}",
                        rows_line(&tag(&format!("pair={name}-ref")), target_ref, &g)
                    );
                    println!("KERNELS {} {:?}", tag(&format!("pair={name}")), g.kernels);
                }
                if live {
                    if kv.is_some() {
                        eprintln!(
                            "time {key} prompt {pi} {name}: {:.1}s (kv reference: computed {:.1}s, read {:.1}s)",
                            t_gpu.as_secs_f64(),
                            kv_computed,
                            kv_read,
                        );
                    } else {
                        eprintln!("time {key} prompt {pi} {name}: {:.1}s", t_gpu.as_secs_f64());
                    }
                }
            }
            eprintln!(
                "time {key} prompt {pi}: kv reference computed {:.1}s, read {:.1}s, cpu production {:.1}s",
                prompt_kv_computed,
                prompt_kv_read,
                t_prod.as_secs_f64()
            );
        }
        for line in format_ref_time_lines(key, reference.oracle().seconds()) {
            eprintln!("{line}");
        }
    }
}

/// [`Measurement::live`]'s device: the forced runs of a measurement, with its diagnosis knobs.
/// A measurement asks nothing else of a device.
pub struct Measuring<'a>(&'a Measurement);

impl gate::Device for Measuring<'_> {
    fn granted_ctx(&self, _: &gate::CtxCall) -> anyhow::Result<usize> {
        anyhow::bail!("a measurement asks only forced runs")
    }

    fn forced(&self, call: &gate::ForcedCall) -> anyhow::Result<ForcedLogits> {
        let m = self.0;
        Ok(forced_along(
            &m.case.model,
            ForcedOn::Vulkan,
            |c| {
                (call.config.edit)(c);
                c.kernels.vulkan.replay &= !m.static_decode;
                if let Some(n) = m.submit {
                    c.kernels
                        .vulkan
                        .tune
                        .pin("submit.initial_dispatches", &n.to_string());
                }
                if m.ubatch.is_some() {
                    c.device.ubatch = m.ubatch;
                }
            },
            call.head,
            call.along,
            call.along.routing.as_ref().filter(|_| !m.own_routing),
        ))
    }

    fn driver(&self, _: &gate::DriverCall) -> anyhow::Result<ForcedLogits> {
        anyhow::bail!("a measurement asks only forced runs")
    }

    fn tail(&self, _: &gate::TailCall) -> anyhow::Result<GreedyTail> {
        anyhow::bail!("a measurement asks only forced runs")
    }
}
