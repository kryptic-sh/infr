//! The probe on a device: its compilation, its dispatches and the position run.

use super::KEY;
use super::cases::{Args, Case, Push, Range};
use super::score::{Outcome, plant, same};
use crate::VulkanBackend;
use std::collections::HashMap;
use std::sync::Arc;

/// Inputs one dispatch of the generated build takes: 32768 workgroups of 64, under the 65535 a
/// dispatch is promised.
pub(super) const CHUNK: u32 = 1 << 21;

/// Inputs one dispatch of the from-buffers build takes.
pub(super) const SAMPLE_CHUNK: usize = 1 << 20;

/// The probe's source with `defines` written after its `#version` line.
pub(super) fn probe_source(defines: &[String]) -> String {
    let source = include_str!("probe.comp");
    let (version, rest) = source.split_once('\n').expect("a #version line");
    format!("{version}\n{}\n{rest}", defines.join("\n"))
}

/// The sources of `case`'s builds, one per expression: no expression shares a shader with
/// another, so none can change how another compiles (a product with a second use is not fused).
pub(super) fn sources(case: &Case, from_buffers: bool) -> Vec<String> {
    case.exprs
        .iter()
        .map(|(_, e)| {
            let mut defines = vec![
                format!("#define PROBE_KEY 0x{KEY:08x}u"),
                "#define PROBE_WORDS 1u".into(),
                format!("#define PROBE_BODY PROBE_PUT(i, ({e}));"),
            ];
            if from_buffers {
                defines.push("#define PROBE_FROM_BUFFERS".into());
            }
            probe_source(&defines)
        })
        .collect()
}

/// The defines of the position build of the one-argument expression `f` (over `a`).
pub(super) fn position_defines(f: &str) -> Vec<String> {
    vec![
        format!("#define PROBE_KEY 0x{KEY:08x}u"),
        format!("#define PROBE_F(a) ({f})"),
        "#define PROBE_POSITIONS".into(),
    ]
}

/// Compile the probe with the flags `silu_mul` is built with.
pub(super) fn compile(source: &str) -> Vec<u32> {
    let args = crate::precision_table::BUILT_ARGS
        .iter()
        .find(|(s, _)| *s == "silu_mul")
        .expect("silu_mul is built")
        .1;
    crate::shader_scan::compile_source(args, source)
}

pub(super) struct Gpu {
    pub(super) be: VulkanBackend,
    pub(super) device: String,
    /// The kernels built, by source.
    built: std::cell::RefCell<HashMap<String, crate::ops::ComputeKernel>>,
}

impl Gpu {
    pub(super) fn open() -> Option<Self> {
        let be = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(
            infr_testkit::env_config(),
        )))?;
        let f = &be.tuning_report().device;
        let v = f.driver_version;
        let device = format!(
            "{} ({}, {}, driver version {}.{}.{} = {v:#x})",
            f.name,
            f.arch,
            f.driver.as_deref().unwrap_or("no driver id"),
            ash::vk::api_version_major(v),
            ash::vk::api_version_minor(v),
            ash::vk::api_version_patch(v),
        );
        Some(Self {
            be,
            device,
            built: Default::default(),
        })
    }

    pub(super) fn kernel(&self, source: &str, buffers: usize) -> crate::ops::ComputeKernel {
        let mut built = self.built.borrow_mut();
        let n = built.len();
        *built.entry(source.to_string()).or_insert_with(|| {
            // The backend's cache is by name, and each source here is its own kernel.
            let name: &'static str = Box::leak(format!("builtin_probe_{n}").into_boxed_str());
            self.be.kernel(name, &compile(source), buffers, 20)
        })
    }

    /// Run each of `case`'s kernels that can still say something over `n` inputs, and lay their
    /// words out per input. A candidate that has missed in both classes is not dispatched: its
    /// words are a filler nothing compares.
    fn run_case(
        &self,
        kernels: &[crate::ops::ComputeKernel],
        inputs: &[&[f32]],
        push: &[u8],
        n: u32,
        so_far: &Outcome,
    ) -> Vec<u32> {
        let per = kernels.len();
        let mut words = vec![1u32; n as usize * per];
        for (k, &kernel) in kernels.iter().enumerate() {
            if k > 0 && so_far.missed(k - 1) {
                continue;
            }
            // The results, then one scratch word per invocation.
            let got = self.run(kernel, inputs, 2 * n as usize, push, n);
            for (word, got) in words
                .iter_mut()
                .skip(k)
                .step_by(per)
                .zip(&got[..n as usize])
            {
                *word = *got;
            }
        }
        words
    }

    pub(super) fn run(
        &self,
        k: crate::ops::ComputeKernel,
        inputs: &[&[f32]],
        words: usize,
        push: &[u8],
        n: u32,
    ) -> Vec<u32> {
        let out = self
            .be
            .run_kernel(k, inputs, words, push, n.div_ceil(64))
            .expect("run the probe");
        out.iter().map(|v| v.to_bits()).collect()
    }

    /// Run `case` over every bit pattern of `ranges`. Also the measured expression's results
    /// for `watch`, which must lie in them.
    pub(super) fn over_bits(
        &self,
        case: &Case,
        ranges: &[Range],
        push: Push,
        watch: &[f32],
    ) -> (Outcome, Vec<f32>) {
        let kernels: Vec<_> = sources(case, false)
            .iter()
            .map(|s| self.kernel(s, 1))
            .collect();
        let per = case.exprs.len();
        let mut out = Outcome::new(case.candidates());
        let mut seen = vec![None; watch.len()];
        let mut planted = false;
        for range in ranges {
            let mut done = 0u64;
            while done < range.len() {
                let n = (range.len() - done).min(u64::from(CHUNK)) as u32;
                let base = range.lo + done as u32;
                let words = self.run_case(&kernels, &[], &push.bytes(n, base, 0), n, &out);
                let args = |i: usize| [f32::from_bits(base + i as u32), 0.0, 0.0];
                if !planted {
                    plant(case, &words, args);
                    planted = true;
                }
                for (value, seen) in watch.iter().zip(&mut seen) {
                    let at = value.to_bits().wrapping_sub(base);
                    if at < n {
                        *seen = Some(f32::from_bits(words[at as usize * per] ^ KEY));
                    }
                }
                out = out.absorb(case, &words, args);
                done += u64::from(n);
            }
        }
        let seen = seen
            .into_iter()
            .map(|v| v.expect("a watched value in the ranges"))
            .collect();
        (out, seen)
    }

    /// Run `case` over `inputs`.
    pub(super) fn over_samples(&self, case: &Case, inputs: &[Args], push: Push) -> Outcome {
        let kernels: Vec<_> = sources(case, true)
            .iter()
            .map(|s| self.kernel(s, 4))
            .collect();
        let mut out = Outcome::new(case.candidates());
        for (chunk, piece) in inputs.chunks(SAMPLE_CHUNK).enumerate() {
            let column = |c: usize| piece.iter().map(|a| a[c]).collect::<Vec<f32>>();
            let (a, b, c) = (column(0), column(1), column(2));
            let n = piece.len() as u32;
            let words = self.run_case(&kernels, &[&a, &b, &c], &push.bytes(n, 0, 0), n, &out);
            let args = |i: usize| piece[i];
            if chunk == 0 {
                plant(case, &words, args);
            }
            out = out.absorb(case, &words, args);
        }
        out
    }

    /// Run `f` on each of `values` as a scalar at every subgroup position and as a component of
    /// a vec4 at every position, and report the results that differ from the first one, and the
    /// first ones that differ from `main`, the main run's.
    pub(super) fn positions(&self, name: &str, f: &str, values: &[f32], main: &[f32], push: Push) {
        let k = self.kernel(&probe_source(&position_defines(f)), 2);
        let n = values.len() as u32;
        let mut first = vec![0u32; values.len()];
        let (mut scalar, mut vector, mut unwritten) = (0u64, 0u64, 0u64);
        let mut width = 0;
        // 64 covers every lane of the widest subgroup.
        for rot in 0..64 {
            let words = self.run(k, &[values], values.len() * 6, &push.bytes(n, 0, rot), n);
            for (i, w) in words.chunks(6).enumerate() {
                let index = |c: usize| (i + rot as usize + c) % values.len();
                unwritten += w[..5].iter().filter(|&&v| v == 0).count() as u64;
                width = w[5];
                if rot == 0 {
                    first[index(0)] = w[0];
                }
            }
            for (i, w) in words.chunks(6).enumerate() {
                let index = |c: usize| (i + rot as usize + c) % values.len();
                let differs = |word: u32, at: usize| {
                    !same(f32::from_bits(word ^ KEY), f32::from_bits(first[at] ^ KEY))
                };
                scalar += u64::from(differs(w[0], index(0)));
                vector += (0..4).filter(|&c| differs(w[1 + c], index(c))).count() as u64;
            }
        }
        assert_eq!(unwritten, 0, "{name}: position results not written");
        assert_eq!(main.len(), values.len(), "{name}: main results");
        let from_main = first
            .iter()
            .zip(main)
            .filter(|&(&w, &m)| !same(f32::from_bits(w ^ KEY), m))
            .count();
        say!(
            "  positions (subgroup of {width}): {} values, 64 rotations: {scalar} scalar and \
             {vector} vec4-component results differ from the first scalar one; {from_main} first \
             scalar results differ from the main run's",
            values.len()
        );
    }
}
