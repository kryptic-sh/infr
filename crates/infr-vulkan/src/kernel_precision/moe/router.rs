//! The router family: `moe_topk`'s reference, the selection check and its cases.

use super::*;

const SOFTMAX: u32 = 0;
pub(super) const SIGMOID: u32 = 1;
const SQRT_SOFTPLUS: u32 = 2;

/// One `moe_topk` configuration.
#[derive(Clone, Copy, Debug)]
pub(super) struct Router {
    pub(super) label: &'static str,
    pub(super) tokens: usize,
    pub(super) n_expert: usize,
    pub(super) n_used: usize,
    pub(super) gating: u32,
    pub(super) norm_w: bool,
    pub(super) bias: bool,
    /// `(n_expert_groups, n_expert_groups_used)`.
    pub(super) groups: (u32, u32),
    pub(super) scale: f32,
    /// The logits' range.
    pub(super) range: (f32, f32),
    /// The bias's range, where the case has one.
    pub(super) bias_range: (f32, f32),
    /// Plant a tie at token 0's selection boundary: an exact one where the scores are exact,
    /// one ulp apart otherwise.
    pub(super) tie: bool,
}

impl Router {
    fn grouped(&self) -> bool {
        self.groups.0 > 1 && self.groups.1 > 0
    }

    /// Whether softmax ranks probabilities rather than raw logits (`sel_by_prob` in the shader).
    fn by_prob(&self) -> bool {
        self.gating == SOFTMAX && (self.bias || self.grouped())
    }
}

/// `score_of` in `moe_topk.comp`: the weight score of logit `l` against the softmax shift `mx`.
fn gate(c: &Router, l: f32, mx: f32) -> Bounded {
    let x = Bounded::exact(l);
    match c.gating {
        SOFTMAX => x.sub(Bounded::exact(mx)).exp(),
        SIGMOID => sigmoid(x),
        _ => {
            let xx = if l > 20.0 {
                x
            } else {
                ln(Bounded::exact(1.0).add(x.exp()))
            };
            sqrt(xx)
        }
    }
}

/// Each expert's selection score (`sel_score` plus the bias, before the group mask).
pub(super) fn selection(c: &Router, l: &[f32], bias: &[f32]) -> Vec<Bounded> {
    let plus_bias = |s: Bounded, e: usize| {
        if c.bias {
            s.add(Bounded::exact(bias[e]))
        } else {
            s
        }
    };
    if c.gating == SOFTMAX && !c.by_prob() {
        return l.iter().map(|&x| Bounded::exact(x)).collect();
    }
    if c.gating == SOFTMAX {
        let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<Bounded> = l
            .iter()
            .map(|&x| Bounded::exact(x).sub(Bounded::exact(mx)).exp())
            .collect();
        let sum = Bounded::sum(exps.iter().copied());
        return exps
            .iter()
            .enumerate()
            .map(|(e, p)| plus_bias(p.div(sum), e))
            .collect();
    }
    l.iter()
        .enumerate()
        .map(|(e, &x)| plus_bias(gate(c, x, 0.0), e))
        .collect()
}

/// Whether two scores' intervals overlap, so the reference cannot order them.
fn overlap(a: Bounded, b: Bounded) -> bool {
    a.v - a.e <= b.v + b.e && b.v - b.e <= a.v + a.e
}

/// The experts group-limited routing keeps, or why the inputs leave its choice undetermined.
fn allowed(c: &Router, sel: &[Bounded]) -> Result<Vec<bool>, String> {
    let n = sel.len();
    if !c.grouped() {
        return Ok(vec![true; n]);
    }
    let (ng, keep) = (c.groups.0 as usize, c.groups.1 as usize);
    let per = n / ng;
    let mut gscore = Vec::with_capacity(ng);
    for g in 0..ng {
        let mut idx: Vec<usize> = (g * per..(g + 1) * per).collect();
        idx.sort_by(|&a, &b| sel[b].v.total_cmp(&sel[a].v));
        if overlap(sel[idx[1]], sel[idx[2]]) {
            return Err(format!("group {g}'s second and third scores overlap"));
        }
        gscore.push(sel[idx[0]].add(sel[idx[1]]));
    }
    let mut order: Vec<usize> = (0..ng).collect();
    order.sort_by(|&a, &b| gscore[b].v.total_cmp(&gscore[a].v).then(a.cmp(&b)));
    if overlap(gscore[order[keep - 1]], gscore[order[keep]]) {
        return Err("a kept and a dropped group's scores overlap".into());
    }
    let mut ok = vec![false; n];
    for &g in &order[..keep] {
        ok[g * per..(g + 1) * per].fill(true);
    }
    Ok(ok)
}

/// Whether score `o` of expert `u` must be taken ahead of score `s` of expert `id`: wholly above
/// it, or, both exact, equal with the lower id.
fn beats(o: Bounded, u: usize, s: Bounded, id: usize) -> bool {
    if s.e == 0.0 && o.e == 0.0 {
        o.v > s.v || (o.v == s.v && u < id)
    } else {
        o.v - o.e > s.v + s.e
    }
}

/// Hold the GPU's slots `ids` to the reference's selection (the MoE module doc says how near-ties
/// are handled): every slot's pick is a possible maximum of the experts still unpicked. Returns how
/// many slots took another expert than the reference's own choice, inside a near-tie.
pub(super) fn check_selection(
    sel: &[Bounded],
    allowed: &[bool],
    ids: &[u32],
) -> Result<usize, String> {
    let n = sel.len();
    let mut taken = vec![false; n];
    let mut exempt = 0;
    for (slot, &id) in ids.iter().enumerate() {
        let id = id as usize;
        if id >= n || !allowed[id] || taken[id] {
            return Err(format!(
                "slot {slot}: expert {id} is out of range, masked or taken twice ({ids:?})"
            ));
        }
        let open = || (0..n).filter(|&e| allowed[e] && !taken[e]);
        if let Some(u) = open().find(|&u| u != id && beats(sel[u], u, sel[id], id)) {
            return Err(format!(
                "slot {slot}: expert {id} (score {} ± {:.3e}) taken ahead of {u} ({} ± {:.3e})",
                sel[id].v, sel[id].e, sel[u].v, sel[u].e
            ));
        }
        let best = open()
            .max_by(|&a, &b| sel[a].v.total_cmp(&sel[b].v).then(b.cmp(&a)))
            .expect("an expert is left");
        exempt += usize::from(best != id);
        taken[id] = true;
    }
    Ok(exempt)
}

/// How many experts outside the reference's top `k` the `k`-th one cannot be told from: the
/// near-ties at the selection boundary (an exact tie counts where the scores are intervals).
pub(super) fn boundary_ties(sel: &[Bounded], allowed: &[bool], k: usize) -> usize {
    let mut order: Vec<usize> = (0..sel.len()).filter(|&e| allowed[e]).collect();
    order.sort_by(|&a, &b| sel[b].v.total_cmp(&sel[a].v).then(a.cmp(&b)));
    let edge = sel[order[k - 1]];
    order[k..]
        .iter()
        .filter(|&&u| (edge.e > 0.0 || sel[u].e > 0.0) && overlap(edge, sel[u]))
        .count()
}

/// The weights of the slots `ids` over the token's logits `l`, as `weights_of` computes them.
pub(super) fn weights(c: &Router, l: &[f32], ids: &[u32]) -> Vec<Bounded> {
    let picked: Vec<f32> = ids.iter().map(|&e| l[e as usize]).collect();
    let mx = picked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let scale = Bounded::exact(c.scale);
    if c.norm_w {
        let s: Vec<Bounded> = picked.iter().map(|&x| gate(c, x, mx)).collect();
        let sum = Bounded::sum(s.iter().copied());
        assert!(sum.v - sum.e > 1e-20, "the shader's 1e-20 floor would bind");
        s.iter().map(|w| w.div(sum).mul(scale)).collect()
    } else if c.gating == SOFTMAX {
        let mx_all = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e = |x: f32| Bounded::exact(x).sub(Bounded::exact(mx_all)).exp();
        let full = Bounded::sum(l.iter().map(|&x| e(x)));
        picked.iter().map(|&x| e(x).div(full).mul(scale)).collect()
    } else {
        picked.iter().map(|&x| gate(c, x, mx).mul(scale)).collect()
    }
}

/// A router case's inputs: the logits, `[tokens, n_expert]`, and the bias, redrawn per token
/// until group-limited routing's choice is determined, with token 0's tie planted.
pub(super) fn router_inputs(c: &Router, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Lcg::new(seed);
    let n = c.n_expert;
    let mut bias: Vec<f32> = (0..n)
        .map(|_| {
            if c.bias {
                uniform(&mut rng, c.bias_range.0, c.bias_range.1)
            } else {
                0.0
            }
        })
        .collect();
    let mut logits = Vec::with_capacity(c.tokens * n);
    for t in 0..c.tokens {
        let row = loop {
            let mut row: Vec<f32> = (0..n)
                .map(|_| uniform(&mut rng, c.range.0, c.range.1))
                .collect();
            if t == 0 && c.tie {
                let sel = selection(c, &row, &bias);
                let ok = allowed(c, &sel).unwrap_or_else(|_| vec![true; n]);
                let mut order: Vec<usize> = (0..n).filter(|&e| ok[e]).collect();
                order.sort_by(|&a, &b| sel[b].v.total_cmp(&sel[a].v));
                let (a, b) = (order[c.n_used - 1], order[c.n_used]);
                row[b] = if sel[a].e == 0.0 {
                    row[a]
                } else {
                    f32::from_bits(row[a].to_bits() + 1)
                };
                bias[b] = bias[a];
            }
            let sel = selection(c, &row, &bias);
            if allowed(c, &sel).is_ok() {
                break row;
            }
        };
        logits.extend(row);
    }
    (logits, bias)
}

/// Run `moe_topk` on `logits` and `bias`: the slots' ids and weights.
pub(super) fn run_topk(
    be: &VulkanBackend,
    c: &Router,
    gpu: &Router,
    logits: &[f32],
    bias: &[f32],
) -> Result<(Vec<u32>, Vec<f32>), String> {
    record_topk(be, c, gpu, logits, bias, None)
}

/// [`run_topk`] on `moe_topk_router_bias`.
fn run_topk_biased(
    be: &VulkanBackend,
    c: &Router,
    logits: &[f32],
    bias: &[f32],
    router_b: &[f32],
) -> Result<(Vec<u32>, Vec<f32>), String> {
    record_topk(be, c, c, logits, bias, Some(router_b))
}

fn record_topk(
    be: &VulkanBackend,
    c: &Router,
    gpu: &Router,
    logits: &[f32],
    bias: &[f32],
    router_b: Option<&[f32]>,
) -> Result<(Vec<u32>, Vec<f32>), String> {
    let slots = c.tokens * c.n_used;
    let bl = up_f32(be, logits, BufferUsage::Activations);
    let bb = up_f32(be, bias, BufferUsage::Activations);
    let br = router_b.map(|v| up_f32(be, v, BufferUsage::Activations));
    let hash = zeros(be, slots * 4);
    let ids = zeros(be, slots * 4);
    let wts = zeros(be, slots * 4);
    record(be, |rec| {
        rec.moe_topk_biased(
            br.as_deref(),
            bl.as_ref(),
            ids.as_ref(),
            wts.as_ref(),
            bb.as_ref(),
            c.tokens,
            c.n_expert,
            c.n_used,
            gpu.scale,
            gpu.gating,
            gpu.norm_w,
            gpu.bias,
            gpu.groups.0,
            gpu.groups.1,
            hash.as_ref(),
            false,
        )
        .map_err(|e| e.to_string())
    })?;
    Ok((
        down_u32(be, ids.as_ref(), slots),
        down_f32(be, wts.as_ref(), slots),
    ))
}

/// Hold a router run's ids and weights to the reference of `c` (the planted faults pass another
/// configuration than the GPU ran, or another selection rule).
pub(super) fn judge_router(
    c: &Router,
    logits: &[f32],
    bias: &[f32],
    ids: &[u32],
    wts: &[f32],
    sel_of: &dyn Fn(&[f32]) -> Vec<Bounded>,
) -> Judged {
    let n = c.n_expert;
    let (mut want, mut exempt, mut ties, mut fail) = (Vec::new(), 0, 0, None);
    for t in 0..c.tokens {
        let l = &logits[t * n..(t + 1) * n];
        let s = &ids[t * c.n_used..(t + 1) * c.n_used];
        let sel = sel_of(l);
        let ok = allowed(c, &selection(c, l, bias)).expect("the inputs were drawn determined");
        ties += boundary_ties(&sel, &ok, c.n_used);
        match check_selection(&sel, &ok, s) {
            Ok(x) => exempt += x,
            Err(why) => {
                fail.get_or_insert_with(|| format!("token {t}: {why}"));
            }
        }
        want.extend(weights(c, l, s));
    }
    let mag: Vec<f64> = want.iter().map(|b| b.v.abs()).collect();
    Judged {
        score: Some(bounded_score(wts, &want, &mag, &|_| 0.0, None)),
        rms: false,
        fail,
        note: format!(
            "selection held over {} tokens, {ties} boundary near-ties in the reference, {exempt} \
             slots decided the other way inside one",
            c.tokens
        ),
        order: Vec::new(),
    }
}

pub(super) fn router_case(c: Router) -> DirectCase {
    DirectCase {
        family: "moe_router",
        label: c.label.to_string(),
        stems: vec!["moe_topk"],
        judged: "moe_topk",
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let (logits, bias) = router_inputs(&c, c.n_expert as u64 * 7919 + c.gating as u64);
            let (ids, wts) = run_topk(be, &c, &c, &logits, &bias)?;
            let first = selection(&c, &logits[..c.n_expert], &bias);
            let ok = allowed(&c, &first)?;
            if c.tie && first.iter().any(|s| s.e > 0.0) && boundary_ties(&first, &ok, c.n_used) == 0
            {
                return Err("the planted near-tie is not one the reference cannot order".into());
            }
            let j = judge_router(&c, &logits, &bias, &ids, &wts, &|l| selection(&c, l, &bias));
            Ok(j)
        }),
    }
}

/// `moe_topk_router_bias` over `c`: the bias is added to every logit, so the reference is `c`'s
/// over the biased logits, each one correctly rounded f32 add as the shader's.
pub(super) fn router_b_case(c: Router) -> DirectCase {
    DirectCase {
        family: "moe_router",
        label: format!("{}, router bias", c.label),
        stems: vec!["moe_topk_router_bias"],
        judged: "moe_topk_router_bias",
        tune: &[],
        prec: None,
        run: Box::new(move |be| {
            let (logits, bias) = router_inputs(&c, 0xb1a5);
            let mut rng = Lcg::new(0xb1a5 ^ 1);
            let router_b: Vec<f32> = (0..c.n_expert)
                .map(|_| uniform(&mut rng, -2.0, 2.0))
                .collect();
            let biased: Vec<f32> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| l + router_b[i % c.n_expert])
                .collect();
            let (ids, wts) = run_topk_biased(be, &c, &logits, &bias, &router_b)?;
            Ok(judge_router(&c, &biased, &bias, &ids, &wts, &|l| {
                selection(&c, l, &bias)
            }))
        }),
    }
}

pub(super) const ROUTERS: [Router; 6] = [
    // Qwen3-30B-A3B: softmax over 128, eight used, renormalised; raw logits rank, exact tie.
    Router {
        label: "softmax E128 K8 norm, exact tie",
        tokens: 16,
        n_expert: 128,
        n_used: 8,
        gating: SOFTMAX,
        norm_w: true,
        bias: false,
        groups: (0, 0),
        scale: 1.0,
        range: (-6.0, 6.0),
        bias_range: (0.0, 0.0),
        tie: true,
    },
    // A softmax router whose weights are the full-row shares (no renormalisation).
    Router {
        label: "softmax E64 K6 full-row weights x2.5",
        tokens: 16,
        n_expert: 64,
        n_used: 6,
        gating: SOFTMAX,
        norm_w: false,
        bias: false,
        groups: (0, 0),
        scale: 2.5,
        range: (-6.0, 6.0),
        bias_range: (0.0, 0.0),
        tie: false,
    },
    // ERNIE 4.5: softmax with a bias on the probabilities, near-tie planted.
    Router {
        label: "softmax+bias E64 K6 norm, near-tie",
        tokens: 16,
        n_expert: 64,
        n_used: 6,
        gating: SOFTMAX,
        norm_w: true,
        bias: true,
        groups: (0, 0),
        scale: 1.0,
        range: (-4.0, 4.0),
        bias_range: (0.0, 0.03),
        tie: true,
    },
    // DeepSeek V3: sigmoid, bias, 8 groups keeping 4, scaled; near-tie planted.
    Router {
        label: "sigmoid+bias 8 groups keep 4 E256 K8 x2.5, near-tie",
        tokens: 16,
        n_expert: 256,
        n_used: 8,
        gating: SIGMOID,
        norm_w: true,
        bias: true,
        groups: (8, 4),
        scale: 2.5,
        range: (-4.0, 4.0),
        bias_range: (0.0, 0.1),
        tie: true,
    },
    // Llama 4: sigmoid, one used, not renormalised.
    Router {
        label: "sigmoid E16 K1 unnormalised",
        tokens: 32,
        n_expert: 16,
        n_used: 1,
        gating: SIGMOID,
        norm_w: false,
        bias: false,
        groups: (0, 0),
        scale: 1.0,
        range: (-6.0, 6.0),
        bias_range: (0.0, 0.0),
        tie: false,
    },
    // DeepSeek V4: sqrt(softplus), both branches (logits past 20 take the shortcut).
    Router {
        label: "sqrt-softplus E256 K6 norm x1.5, near-tie",
        tokens: 16,
        n_expert: 256,
        n_used: 6,
        gating: SQRT_SOFTPLUS,
        norm_w: true,
        bias: false,
        groups: (0, 0),
        scale: 1.5,
        range: (-8.0, 24.0),
        bias_range: (0.0, 0.0),
        tie: true,
    },
];
