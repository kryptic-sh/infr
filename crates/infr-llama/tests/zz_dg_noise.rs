//! TEMPORARY diagnosis probe (never committed): noise on the f32 CPU reference.
#![cfg(vulkan_backend)]
#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;

use infr_core::graph::{Graph, Op};
use infr_core::precision::{Phase, Round};
use infr_cpu::emulation::{Emulation, LinearEmu};
use infr_cpu::op_probe::{Probe, Site};
use infr_llama::tolerance::gate;
use infr_llama::tolerance::oracle::{Emulated, Mode, Oracle, Query, RefCache};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

const NE: usize = 2816;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f32 {
        ((-2.0 * (1.0 - self.next()).ln()).sqrt() * (std::f64::consts::TAU * self.next()).cos()) as f32
    }
}

/// One attention row's weights, head by head.
type Weights = Vec<Vec<f32>>;

#[derive(Default)]
struct P {
    lin: f32,
    moe: f32,
    seed: u64,
    layers: Option<(usize, usize)>,
    row: Option<usize>,
    trace: Vec<usize>,
    rows: usize,
    /// (layer, op, kind) -> the traced rows' output vectors.
    out: Vec<(usize, usize, &'static str, Vec<Vec<f32>>)>,
    keys: HashMap<u32, (Vec<f32>, usize)>,
    attn: Vec<(usize, Vec<Weights>)>,
    noised: usize,
}

impl P {
    fn layer(g: &Graph, op: usize) -> usize {
        g.ops[..op].iter().filter(|o| matches!(o, Op::MoeFfn { .. })).count()
    }
}

impl Probe for P {
    fn before(&mut self, s: Site, g: &Graph, v: &[Vec<f32>]) {
        if s.phase != Phase::Prefill || self.trace.is_empty() {
            return;
        }
        match g.ops[s.op] {
            Op::WriteKv { src, cache, rows, row_stride, .. } => {
                let n = rows as usize * row_stride as usize;
                self.keys.insert(cache.0, (v[src.0 as usize][..n].to_vec(), row_stride as usize));
            }
            Op::Attention { q, k_cache, n_head, n_kv, head_dim, scale, .. } => {
                let (nh, nkv, hd) = (n_head as usize, n_kv as usize, head_dim as usize);
                let (keys, stride) = &self.keys[&k_cache.0];
                let qv = &v[q.0 as usize];
                let w = self.trace.iter().map(|&r| {
                    (0..nh).map(|h| {
                        let qr = &qv[(r * nh + h) * hd..][..hd];
                        let kh = h * nkv / nh;
                        let sc: Vec<f32> = (0..=r).map(|k| {
                            let kr = &keys[k * stride + kh * hd..][..hd];
                            qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                        }).collect();
                        let m = sc.iter().copied().fold(f32::MIN, f32::max);
                        let e: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                        let z: f32 = e.iter().sum();
                        e.iter().map(|x| x / z).collect()
                    }).collect()
                }).collect();
                self.attn.push((Self::layer(g, s.op), w));
            }
            _ => {}
        }
    }

    fn after(&mut self, s: Site, g: &Graph, v: &mut [Vec<f32>]) {
        if s.phase != Phase::Prefill {
            return;
        }
        let op = &g.ops[s.op];
        let layer = Self::layer(g, s.op);
        let here = self.layers.is_none_or(|(a, b)| (a..=b).contains(&layer));
        let (amp, dst, rows, width) = match *op {
            Op::Linear { dst, m, out_f, .. } if out_f < 100_000 => (self.lin, dst, m as usize, out_f as usize),
            Op::MoeFfn { dst, .. } => (self.moe, dst, self.rows, NE),
            _ => (0.0, infr_core::TensorId(0), 0, 0),
        };
        if amp > 0.0 && here {
            let mut r = Rng(self.seed.wrapping_mul(0x1000_0001) ^ ((s.op as u64) << 20));
            for (i, row) in v[dst.0 as usize][..rows * width].chunks_mut(width).enumerate() {
                let rms = (row.iter().map(|x| x * x).sum::<f32>() / width as f32).sqrt();
                let on = self.row.is_none_or(|w| w == i);
                for x in row {
                    let n = r.gauss();
                    if on {
                        *x += amp * rms * n;
                    }
                }
            }
            self.noised += 1;
        }
        if !self.trace.is_empty() {
            for d in op.io().1 {
                let t = &v[d.0 as usize];
                if g.desc(d).numel() % NE == 0 && t.len() >= self.rows * NE && !matches!(op, Op::WriteKv { .. }) {
                    let rows = self.trace.iter().map(|&r| t[r * NE..][..NE].to_vec()).collect();
                    self.out.push((layer, s.op, op.kind(), rows));
                }
            }
        }
    }
}

fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

#[test]
#[ignore]
fn dg_noise() {
    let pi: usize = env("DG_PROMPT", "1").parse().unwrap();
    let trace: Vec<usize> = env("DG_TRACE", "").split(',').filter_map(|x| x.parse().ok()).collect();
    let case = forced::open_case("diffusion-gemma").expect("model");
    let mut ref_case = forced::reference_case(&case);
    ref_case.prompts = vec![case.prompts[pi].clone()];
    let root = infr_plat::paths::cache_dir().unwrap().join("tolerance-reference");
    let cache = RefCache::open(&root, Mode::Stored, |l| eprintln!("{l}")).unwrap();
    let reference = gate::Reference::cached(&ref_case, &cache).unwrap();
    let r = &reference.runs[0];
    let keep = r.prefill_rows + r.decode_rows();
    let mut routing = r.routing.clone().unwrap();
    routing.ids.truncate(keep * routing.layers.len() * routing.n_used);
    routing.scores.truncate(keep * routing.layers.len() * routing.n_expert);
    let head = ref_case.head(&ref_case.prompts[0]);
    let model = ref_case.model;
    let oracle = Oracle::new(&model, None).unwrap();
    let free = env("DG_FREE", "0") == "1";
    let rows = r.prefill_rows;
    println!("PROMPT {pi} prefill_rows {rows} chunks {:?}", r.chunk_starts);
    let run = |p: P| {
        let p = Rc::new(RefCell::new(p));
        infr_cpu::op_probe::start(p.clone());
        let q = Query::along(r, head, (!free).then_some(&routing), None);
        let emulation = Arc::new(Emulation::uniform(LinearEmu::F32, Round::None));
        let out = oracle.run_emulated(&q, &Emulated { emulation, shape: r.shape }).unwrap();
        infr_cpu::op_probe::stop();
        (out, Rc::try_unwrap(p).ok().unwrap().into_inner())
    };
    let t = std::time::Instant::now();
    let (base, bp) = run(P { trace: trace.clone(), rows, ..P::default() });
    let same = base.logits.iter().zip(&r.logits[..base.logits.len()]).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    println!("BASE equals the cached f32 reference in {same}/{} logits, {:.0}s", base.logits.len(), t.elapsed().as_secs_f64());
    let vocab = r.vocab;
    for spec in env("DG_NOISE", "").split(',').filter(|s| !s.is_empty()) {
        // name:lin:moe:seed[:layers a-b][:row]
        let f: Vec<&str> = spec.split(':').collect();
        let layers = f.get(4).filter(|x| !x.is_empty()).map(|x| { let (a, b) = x.split_once('-').unwrap(); (a.parse().unwrap(), b.parse().unwrap()) });
        let (n, np) = run(P {
            lin: f[1].parse().unwrap(), moe: f[2].parse().unwrap(), seed: f[3].parse().unwrap(),
            layers, row: f.get(5).map(|x| x.parse().unwrap()), trace: trace.clone(), rows, ..P::default()
        });
        let kl: Vec<f64> = (0..n.positions.len()).map(|k| {
            infr_llama::tolerance::score_row(&base.logits[k * vocab..(k + 1) * vocab], &n.logits[k * vocab..(k + 1) * vocab]).unwrap().kl
        }).collect();
        let mut s = kl.clone();
        s.sort_by(f64::total_cmp);
        println!("NOISE p{pi} {spec} noised_ops={} median={:.2e} max={:.2e}", np.noised, s[s.len() / 2], s[s.len() - 1]);
        println!("KLPOS p{pi} {spec} {}", kl.iter().enumerate().map(|(i, k)| format!("{i}:{k:.1e}")).collect::<Vec<_>>().join(" "));
        for (ti, tr) in trace.iter().enumerate() {
            let mut last = f64::NAN;
            for ((l, o, k, a), (_, o2, _, b)) in bp.out.iter().zip(&np.out) {
                assert_eq!(o, o2);
                let d: Vec<f32> = a[ti].iter().zip(&b[ti]).map(|(x, y)| x - y).collect();
                let rel = rms(&d) / rms(&a[ti]);
                println!("TRACE p{pi}@{tr} {spec} L{l} op{o} {k} rms={:.3e} rel={rel:.3e} step={:.2}", rms(&a[ti]), rel / last);
                last = rel;
            }
            for ((l, a), (_, b)) in bp.attn.iter().zip(&np.attn) {
                let heads: Vec<String> = a[ti].iter().zip(&b[ti]).map(|(x, y)| {
                    let (k, w) = x.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap();
                    let tv: f32 = x.iter().zip(y).map(|(p, q)| (p - q).abs()).sum::<f32>() / 2.0;
                    format!("{k}:{w:.2}/{tv:.0e}")
                }).collect();
                println!("ATTN p{pi}@{tr} {spec} L{l} {}", heads.join(" "));
            }
        }
    }
}
