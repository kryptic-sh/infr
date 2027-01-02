//! TEMPORARY diagnosis probe (never committed).
#![cfg(vulkan_backend)]
#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;
#[allow(dead_code, unused_imports)]
#[path = "support/saved.rs"]
mod saved;

use infr_cpu::emulation::{Emulation, SumOrder};
use infr_llama::seam::{ForcedLogits, ForcedOn};
use infr_llama::tolerance::gate::{self, Device as _, try_score_phases};
use infr_llama::tolerance::offsets::OffsetPhase;
use infr_llama::tolerance::oracle::{Emulated, Mode, Query, RefCache};
use infr_llama::tolerance::shadow::{ShadowBound, ShadowClass};
use infr_llama::tolerance::{RouteScore, scored_emulation};
use std::fmt::Write as _;
use std::sync::Arc;

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

fn row_info(row: &[f32]) -> (f64, usize, f64, f64) {
    // entropy (nats), argmax, top-2 margin, top prob
    let (mut a, mut b) = (0usize, usize::MAX);
    for (i, &x) in row.iter().enumerate().skip(1) {
        if x > row[a] {
            b = a;
            a = i;
        } else if b == usize::MAX || x > row[b] {
            b = i;
        }
    }
    let m = row[a] as f64;
    let z: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
    let h: f64 = row
        .iter()
        .map(|&x| {
            let d = x as f64 - m;
            let p = d.exp() / z;
            if p > 0.0 { -p * (d - z.ln()) } else { 0.0 }
        })
        .sum();
    (h, a, (row[a] - row[b]) as f64, 1.0 / z)
}

fn hash_of(path: &str) -> String {
    use sha2::Digest;
    let out = sha2::Sha256::digest(std::fs::read(path).unwrap());
    out.iter().map(|b| format!("{b:02x}")).collect()
}

fn phases(tag: &str, s: &gate::Scored) {
    for (name, r) in s.phases() {
        if r.positions == 0 {
            continue;
        }
        println!(
            "PAIR {tag} {name} n={} kl_max={:.4e}@{} kl_mean={:.4e} top1={}/{} misses={:?} widest={:.3}",
            r.positions, r.kl.worst.value, r.kl.worst.pos, r.kl.mean(),
            r.top1_scored - r.top1_misses.len(), r.top1_scored, r.top1_misses, r.widest_miss
        );
    }
}

fn routes(out: &mut String, tag: &str, a: &ForcedLogits, b: &ForcedLogits, near: f64, prompt: usize) {
    let mut s = RouteScore::new(near);
    s.add(a.routing.as_ref().unwrap(), b.routing.as_ref().unwrap()).unwrap();
    let mut m: Vec<_> = s.flips.clone();
    m.sort_by(|x, y| y.margin.total_cmp(&x.margin));
    println!(
        "ROUTE {tag} flips={}/{} misses={} near={near:.3e} widest: {}",
        s.flips.len(), s.calls, s.misses.len(),
        m.iter().take(12).map(|f| format!("{}{}/L{}:{:.3e}", if f.pos < prompt {"p"} else {"c"}, f.pos, f.layer, f.margin)).collect::<Vec<_>>().join(" ")
    );
    for f in &s.flips {
        let _ = writeln!(out, "{tag}\t{}\t{}\t{:.6e}", f.pos, f.layer, f.margin);
    }
}

#[test]
#[ignore]
fn dg_gate() {
    let key = env("DG_MODEL", "diffusion-gemma");
    let pi: usize = env("DG_PROMPT", "1").parse().unwrap();
    let configs = env("DG_CONFIGS", "gpu");
    let all = env("DG_ORDERS", "all") == "all";
    let label = env("DG_LABEL", "base");
    let out_dir = std::path::PathBuf::from(env("DG_OUT", "target/dg-tolerance"));
    let case = forced::open_case(&key).expect("model");
    let mut ref_case = forced::reference_case(&case);
    ref_case.prompts = vec![case.prompts[pi].clone()];
    let step = env("DG_STEP", "score");
    let root = infr_plat::paths::cache_dir().unwrap().join("tolerance-reference");
    let mode = if step == "run" { Mode::Stored } else { Mode::On };
    let cache = RefCache::open(&root, mode, |l| eprintln!("{l}")).unwrap();
    let sroot = infr_plat::paths::cache_dir().unwrap().join("probe-runs");
    let reference = gate::Reference::cached(&ref_case, &cache).unwrap();
    let r = &reference.runs[0];
    let plen = ref_case.prompts[0].len();
    println!("PROMPT {pi} len={plen} prefill_rows={} decode={} denoise={}", r.prefill_rows, r.decode_rows(), r.denoise_rows);
    for name in configs.split(',') {
        let t = std::time::Instant::now();
        let call = gate::ForcedCall {
            config: gate::gpu_config(name).unwrap(),
            head: ref_case.head(&ref_case.prompts[0]),
            along: r,
            denoise: &ref_case.denoise,
        };
        let store = saved::Store::new(&sroot, &label, &format!("{name}-p{pi}")).unwrap().capped(100 << 30);
        let id = || saved::Identity::of("dg", &ref_case, &[], std::collections::BTreeMap::new()).unwrap();
        if step == "run" {
            let held = store.discard().unwrap();
            let live = gate::Live { model: &case.model, on: ForcedOn::Vulkan, residency: None };
            let rec = store.record(held, &live).unwrap();
            let g = rec.forced(&call).unwrap();
            println!("SAVED {label} {name} p{pi} {:.1}s {:?}", t.elapsed().as_secs_f64(), g.kernels);
            println!("{}", g.precision.as_ref().unwrap());
            rec.finish(id(), saved::Card { name: "xtx".into(), dev: "Vulkan0".into(), driver: None, driver_version: 0, device_id: 0 }, "probe").unwrap();
            continue;
        }
        // `official`: the runs the gate's own `run` step saved (read only).
        let (store, want) = if label == "official" {
            let bin = std::env::var("DG_GATE_BIN").unwrap();
            let hash = hash_of(&bin);
            let sel = std::env::vars().filter(|(k, _)| k.starts_with("DG_NEVER")).collect();
            let runs = forced::runs_for_key(&key);
            (
                saved::Store::new(&infr_plat::paths::cache_dir().unwrap().join("tolerance-runs"), "dg", &format!("seam-{key}")).unwrap(),
                saved::Identity::of(&hash, &case, &runs, sel).unwrap(),
            )
        } else {
            (store, id())
        };
        let saved::Loaded::Ready(dev) = store.load(&want, None).unwrap() else { panic!("skipped") };
        let g = dev.forced(&call).unwrap();
        println!("RUN {label} {name} gpu {:.1}s arch={:?} kernels={:?}", t.elapsed().as_secs_f64(), g.device_arch, g.kernels);
        let report = g.precision.clone().unwrap();
        println!("PRECISION {label} {name}\n{report}");
        for p in [infr_core::precision::Phase::Prefill, infr_core::precision::Phase::Decode, infr_core::precision::Phase::Denoise] {
            println!("LINKERN {p:?} {:?}", report.phase(p).linear_kernels());
        }
        let zero = try_score_phases(r, &g, 0.0, 0.0, 0.0, 0.0).unwrap();
        if all {
            let (_, v) = reference
                .emulate_and_log(&format!("{key} {name} {label} prompt {pi}"), r, r, &g, None, &zero, Emulation::from_report, &mut |e| println!("{e}"))
                .unwrap();
            println!("VERDICT {label} {name} prompt {pi}: {}", if v.is_pass() { "PASS" } else { "FAIL" });
        }
        let emu = Emulation::from_report(&report).unwrap();
        let q = Query::along(r, ref_case.head(&ref_case.prompts[0]), r.routing.as_ref(), None)
            .with_denoise(&ref_case.denoise, r.denoise_logits());
        let run = |e: Emulation| reference.oracle().run_emulated(&q, &Emulated { emulation: Arc::new(e), shape: g.shape }).unwrap();
        println!("DECLARED_ORDERS {}", emu.computes_declared_orders());
        let e0 = run(scored_emulation(emu.clone()));
        let near = [OffsetPhase::First, OffsetPhase::Prefill, OffsetPhase::Decode, OffsetPhase::Denoise].map(|p| ShadowClass::near_tie_for_phase(&report, p));
        let sc = |a: &ForcedLogits, b: &ForcedLogits| try_score_phases(a, b, near[0], near[1], near[2], near[3]).unwrap();
        let (ge, ef, gf) = (sc(&e0, &g), sc(r, &e0), sc(r, &g));
        phases(&format!("{label} {name} p{pi} emu->gpu"), &ge);
        phases(&format!("{label} {name} p{pi} f32->emu"), &ef);
        phases(&format!("{label} {name} p{pi} f32->gpu"), &gf);
        for (p, s, o) in [(OffsetPhase::First, &ge.first, &ef.first), (OffsetPhase::Prefill, &ge.prefill, &ef.prefill), (OffsetPhase::Decode, &ge.decode, &ef.decode), (OffsetPhase::Denoise, &ge.denoise, &ef.denoise)] {
            let cls = ShadowClass::for_phase(&report, p);
            let b = ShadowBound::from_offset(cls, p, Some(o));
            println!("BOUND {label} {name} p{pi} {p} [{cls}] kl_max {:.4e}/{:.4e} kl_mean {:.4e}/{:.4e}", s.kl.worst.value, b.kl_max, s.kl.mean(), b.kl_mean);
        }
        let near_r = ShadowClass::route_near_tie_share(&report) / r.routing.as_ref().unwrap().n_expert as f64;
        let mut rt = String::from("pair\tpos\tlayer\tmargin\n");
        routes(&mut rt, "emu-gpu", &e0, &g, near_r, plen);
        routes(&mut rt, "f32-emu", r, &e0, near_r, plen);
        routes(&mut rt, "f32-gpu", r, &g, near_r, plen);
        // The spread of the valid emulated orders, row by row and for the routers.
        let mut floor: Vec<f64> = vec![0.0; g.positions.len()];
        if all {
            let plain = emu.clone().without_declared_orders();
            let v = r.vocab;
            let runs: Vec<ForcedLogits> = SumOrder::ALL.iter().map(|&o| run(plain.clone().with_sum_order(o))).collect();
            for i in 0..runs.len() {
                for j in i + 1..runs.len() {
                    let tag = format!("{:?}-{:?}", SumOrder::ALL[i], SumOrder::ALL[j]);
                    let s = sc(&runs[i], &runs[j]);
                    phases(&format!("{label} {name} p{pi} {tag}"), &s);
                    routes(&mut rt, &tag, &runs[i], &runs[j], near_r, plen);
                    for (k, f) in floor.iter_mut().enumerate() {
                        let kl = infr_llama::tolerance::score_row(&runs[i].logits[k * v..(k + 1) * v], &runs[j].logits[k * v..(k + 1) * v]).unwrap().kl;
                        *f = f.max(kl);
                    }
                }
            }
        }
        let v = r.vocab;
        let mut rows = String::from("row\tphase\tpos\tkl_emu_gpu\tkl_f32_emu\tkl_f32_gpu\tfloor\tent\tmargin\tptop\ttop_f32\ttop_emu\ttop_gpu\n");
        for k in 0..g.positions.len() {
            let at = |x: &ForcedLogits| x.logits[k * v..(k + 1) * v].to_vec();
            let (f, e, gg) = (at(r), at(&e0), at(&g));
            let kl = |a: &[f32], b: &[f32]| infr_llama::tolerance::score_row(a, b).unwrap().kl;
            let (h, te, mg, pt) = row_info(&e);
            let ph = if k < r.prefill_rows { "prefill" } else if k < g.positions.len() - g.denoise_rows { "decode" } else { "denoise" };
            let _ = writeln!(rows, "{k}\t{ph}\t{}\t{:.5e}\t{:.5e}\t{:.5e}\t{:.5e}\t{h:.3}\t{mg:.3}\t{pt:.4}\t{}\t{te}\t{}", g.positions[k], kl(&e, &gg), kl(&f, &e), kl(&f, &gg), floor[k], row_info(&f).1, row_info(&gg).1);
        }
        std::fs::write(out_dir.join(format!("rows-{label}-{name}-p{pi}.tsv")), rows).unwrap();
        std::fs::write(out_dir.join(format!("routes-{label}-{name}-p{pi}.tsv")), rt).unwrap();
    }
}
