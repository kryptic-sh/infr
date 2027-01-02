//! TEMPORARY diagnosis probe (never committed).
#![cfg(vulkan_backend)]
#[allow(dead_code, unused_imports)]
#[path = "support/forced.rs"]
mod forced;
#[allow(dead_code, unused_imports)]
#[path = "support/zz_op_tap.rs"]
mod op_tap;

use infr_core::graph::Op;
use infr_core::tensor::TensorDesc;
use infr_llama::seam::ForcedOn;
use infr_llama::tolerance::gate::{self, Device as _};
use infr_llama::tolerance::oracle::{Mode, RefCache};

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.to_string())
}

/// Runs the GPU forced along the stored reference with the ops of the layers asked for tapped, then
/// each op alone on the emulated CPU and on the plain f32 CPU, on the GPU's own inputs.
#[test]
#[ignore]
fn dg_tap() {
    let pi: usize = env("DG_PROMPT", "1").parse().unwrap();
    let name = env("DG_CONFIGS", "gpu");
    let layers: Vec<usize> = env("DG_LAYERS", "0").split(',').map(|x| x.parse().unwrap()).collect();
    let moe = env("DG_MOE", "1") == "1";
    let steps: usize = env("DG_DSTEPS", "1").parse().unwrap();
    let case = forced::open_case("diffusion-gemma").expect("model");
    let mut ref_case = forced::reference_case(&case);
    ref_case.prompts = vec![case.prompts[pi].clone()];
    let root = infr_plat::paths::cache_dir().unwrap().join("tolerance-reference");
    let cache = RefCache::open(&root, Mode::Stored, |l| eprintln!("{l}")).unwrap();
    let reference = gate::Reference::cached(&ref_case, &cache).unwrap();
    let mut r = reference.runs[0].clone();
    // Only the first `steps` canvas steps.
    let cut = (ref_case.denoise.len() - steps) * ref_case.denoise[0].canvas_tokens.len();
    r.denoise_rows -= cut;
    r.positions.truncate(r.positions.len() - cut);
    r.logits.truncate(r.positions.len() * r.vocab);
    if let Some(rt) = r.routing.as_mut() {
        let p = rt.positions() - cut;
        rt.ids.truncate(p * rt.layers.len() * rt.n_used);
        rt.scores.truncate(p * rt.layers.len() * rt.n_expert);
    }
    infr_vulkan::op_tap::start(move |g, i| {
        let op = &g.ops[i];
        // The vocabulary-wide ops are left out: their bytes alone pass the host's room.
        let wide = op.io().1.iter().any(|&t| g.desc(t).numel() > 8_000_000);
        layers.contains(&layer(g, i)) && !wide && (moe || !matches!(op, Op::MoeFfn { .. }))
    });
    let g = gate::Live { model: &case.model, on: ForcedOn::Vulkan, residency: None }
        .forced(&gate::ForcedCall {
            config: gate::gpu_config(&name).unwrap(),
            head: ref_case.head(&ref_case.prompts[0]),
            along: &r,
            denoise: &ref_case.denoise[..steps],
        })
        .unwrap();
    let tapped = infr_vulkan::op_tap::take();
    println!("units {} untapped {}", tapped.units.len(), tapped.untapped.len());
    let report = g.precision.as_ref().unwrap();
    let run = op_tap::Run::new(report);
    for u in &tapped.units {
        // A buffer pooled larger than its tensor: only the tensor's own bytes are its value.
        let mut u = u.clone();
        let g0 = u.graph.clone();
        for (id, b) in u.inputs.iter_mut().chain(u.outputs.iter_mut()) {
            let d = g0.desc(*id);
            if let Some(n) = d.dtype.dense_bytes(d.numel()) {
                let keep = b.len().min(n);
                *b = b[..keep].to_vec().into();
            }
        }
        let u = &u;
        let one = infr_vulkan::op_tap::Tapped { units: vec![u.clone()], untapped: vec![] };
        let line = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            op_tap::compare(&one, &run, g.shape).into_iter().map(|r| r.line).collect::<Vec<_>>()
        }));
        match line {
            Ok(l) => l.iter().for_each(|l| println!("TAP layer={} f{} {l}", layer(&u.graph, u.ops[0]), u.forward)),
            Err(e) => println!("TAPFAIL layer={} {:?} {:?}: {}", layer(&u.graph, u.ops[0]), u.phase, u.ops.iter().map(|&i| u.graph.ops[i].kind()).collect::<Vec<_>>(), e.downcast_ref::<String>().cloned().unwrap_or_default()),
        }
    }
    let _ = TensorDesc::new(vec![1], infr_core::DType::F32);
}

/// The layer of op `i`: the attentions ahead of it, less the ones before its own.
fn layer(g: &infr_core::graph::Graph, i: usize) -> usize {
    // A layer starts at its first WriteKv or Linear after the last layer's closing op; counted by attentions.
    let at: Vec<usize> = g.ops.iter().enumerate().filter(|(_, o)| matches!(o, Op::Attention { .. })).map(|(k, _)| k).collect();
    let before = at.iter().filter(|&&k| k < i).count();
    // The ops ahead of a layer's attention (norm, Q, K, V, RoPE, KV stores) belong to that layer: find
    // whether a MoeFfn stands between the last attention and op i.
    match before {
        0 => 0,
        n => {
            let passed = g.ops[at[n - 1]..i].iter().any(|o| matches!(o, Op::MoeFfn { .. }));
            if passed && n < at.len() && g.ops[i..at[n]].iter().all(|o| !matches!(o, Op::MoeFfn { .. })) { n } else { n - 1 }
        }
    }
}
