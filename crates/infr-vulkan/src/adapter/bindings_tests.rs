//! [`check`] over buffers described by length and owner, and by what the pagers hold.

use super::*;
use infr_core::tensor::{DType, TensorDesc};

/// A graph of one `Linear` of `dtype` weight, `[32, 8]`, and a tensor no op touches. In tensor
/// order: the input, the weight, the output (of `dst_kind`) and the untouched input.
fn linear(dtype: DType, dst_kind: TensorKind) -> Graph {
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(32));
    let weight = g.weight(TensorDesc::new(vec![32 * 8], dtype));
    g.label(weight, "blk.0.ffn_down.weight");
    let dst = match dst_kind {
        TensorKind::Internal => g.internal(f32d(8)),
        TensorKind::Weight => g.weight(f32d(8)),
        _ => g.output(f32d(8)),
    };
    g.input(f32d(64));
    g.push(Op::Linear {
        x,
        weight,
        dst,
        m: 1,
        in_f: 32,
        out_f: 8,
        w_off: 0,
    });
    g
}

/// The refusal of `linear(dtype, kind)` over buffers of `lens` bytes, `None` for an unbound
/// tensor; all this backend's.
fn refusal(dtype: DType, kind: TensorKind, lens: [Option<usize>; 4]) -> Option<String> {
    check(
        &linear(dtype, kind),
        |id| lens[id.0 as usize].map(|len| Bound { len, ours: true }),
        |_, _| false,
    )
    .err()
    .map(|e| e.to_string())
}

/// `x` 128 bytes, an f32 weight 1024, the output 32, the untouched input nothing.
const FITS: [Option<usize>; 4] = [Some(128), Some(1024), Some(32), None];

fn with(at: usize, len: Option<usize>) -> [Option<usize>; 4] {
    let mut lens = FITS;
    lens[at] = len;
    lens
}

#[test]
fn an_unbound_tensor_is_refused() {
    for at in 0..3 {
        let why = refusal(DType::F32, TensorKind::Output, with(at, None)).expect("refused");
        assert!(why.contains(&format!("tensor {at} ")), "{why}");
        assert!(why.ends_with("is not bound"), "{why}");
    }
}

#[test]
fn a_buffer_of_another_backend_is_refused() {
    let why = check(
        &linear(DType::F32, TensorKind::Output),
        |_| {
            Some(Bound {
                len: 4096,
                ours: false,
            })
        },
        |_, _| true,
    )
    .expect_err("refused")
    .to_string();
    assert!(
        why.ends_with("is bound to another backend's buffer"),
        "{why}"
    );
}

#[test]
fn a_bound_buffer_shorter_than_its_tensor_is_refused() {
    assert_eq!(refusal(DType::F32, TensorKind::Output, FITS), None);
    for (at, need) in [(0, 128), (1, 1024), (2, 32)] {
        let why = refusal(DType::F32, TensorKind::Output, with(at, Some(need - 1)));
        let why = why.expect("refused");
        let tail = format!("holds {need} bytes, and its buffer {}", need - 1);
        assert!(why.ends_with(&tail), "{why}");
    }
    let why = refusal(DType::F32, TensorKind::Output, with(1, Some(0))).expect("refused");
    assert!(
        why.contains("Weight tensor 1 (blk.0.ffn_down.weight)"),
        "{why}"
    );
}

#[test]
fn a_quantized_tensor_is_held_to_its_block_bytes() {
    // Eight blocks of 32 Q8_0 values, 34 bytes each.
    let fits = with(1, Some(8 * 34));
    assert_eq!(refusal(DType::Q8_0, TensorKind::Output, fits), None);
    let short = with(1, Some(8 * 34 - 1));
    let why = refusal(DType::Q8_0, TensorKind::Output, short).expect("refused");
    assert!(why.contains("holds 272 bytes"), "{why}");
}

/// The one f32 scale after an i2_s tensor's codes is part of the tensor's bytes.
#[test]
fn an_i2s_tensor_is_held_to_its_codes_and_scale() {
    let fits = with(1, Some(64 + 4));
    assert_eq!(refusal(DType::I2S, TensorKind::Output, fits), None);
    let short = with(1, Some(64 + 3));
    let why = refusal(DType::I2S, TensorKind::Output, short).expect("refused");
    assert!(why.contains("holds 68 bytes"), "{why}");
}

/// Neither an element count nor a byte count past `usize` wraps into a length a buffer covers.
#[test]
fn a_tensor_whose_byte_length_overflows_is_refused() {
    for shape in [vec![usize::MAX / 2 + 1, 2], vec![usize::MAX / 4 + 1]] {
        let mut g = linear(DType::F32, TensorKind::Output);
        g.tensors[1].desc = TensorDesc::new(shape.clone(), DType::F32);
        let why = over_placeholders(&g, &[], &[])
            .expect_err("no buffer holds it")
            .to_string();
        assert!(
            why.contains("(blk.0.ffn_down.weight) has a byte length that overflows"),
            "{shape:?}: {why}"
        );
    }
}

#[test]
fn a_longer_buffer_is_taken() {
    for at in 0..3 {
        let lens = with(at, Some(1 << 20));
        assert_eq!(refusal(DType::F32, TensorKind::Output, lens), None);
    }
}

#[test]
fn internal_and_untouched_tensors_are_not_checked() {
    for len in [None, Some(1)] {
        let mut lens = with(2, len);
        lens[3] = len;
        assert_eq!(refusal(DType::F32, TensorKind::Internal, lens), None);
    }
}

/// `g` checked with the tensors of `short` bound to 4 bytes and every other to plenty, the
/// pagers holding what `holds` lists.
fn over_placeholders(g: &Graph, short: &[TensorId], holds: &[(TensorId, Held)]) -> Result<()> {
    check(
        g,
        |id| {
            Some(Bound {
                len: if short.contains(&id) { 4 } else { 1 << 20 },
                ours: true,
            })
        },
        |id, held| holds.contains(&(id, held)),
    )
}

#[test]
fn a_streamed_weight_is_taken_short_only_as_a_linears_weight() {
    let mut g = linear(DType::F32, TensorKind::Output);
    let (x, weight) = (TensorId(0), TensorId(1));
    let streamed = [(weight, Held::Streamed), (x, Held::Streamed)];
    over_placeholders(&g, &[weight], &streamed).expect("a streamed weight");
    over_placeholders(&g, &[weight], &[]).expect_err("a weight no pager streams");
    let aliased = [(weight, Held::Streamed), (weight, Held::Aliased)];
    over_placeholders(&g, &[weight], &aliased).expect_err("a weight with a resident stand-in");
    over_placeholders(&g, &[x], &streamed).expect_err("an input has no placeholder");
    // A `Linear` reads only its `weight` from the pager: not an `x` that is a weight, and not
    // the streamed weight it also takes as `x`.
    for both in [false, true] {
        let mut g = linear(DType::F32, TensorKind::Output);
        let other = g.weight(TensorDesc::new(vec![32], DType::F32));
        let Op::Linear { x: read, .. } = &mut g.ops[0] else {
            unreachable!("the graph's one op");
        };
        *read = if both { weight } else { other };
        let short = *read;
        over_placeholders(&g, &[short], &[(short, Held::Streamed)]).expect_err("read as x");
    }
    // Another op that reads the same weight takes it from its buffer.
    let dst = g.output(TensorDesc::new(vec![32], DType::F32));
    g.push(Op::QkNorm {
        x,
        weight: Some(weight),
        dst,
        rows: 1,
        n_head: 1,
        head_dim: 32,
        eps: 1e-6,
        x_stride: 0,
    });
    let why = over_placeholders(&g, &[weight], &streamed).expect_err("read unstreamed");
    assert!(why.to_string().contains("tensor 1 "), "{why}");
}

/// A placeholder stands for a weight: a `Linear`'s `weight` operand that the graph declares an
/// input is held to its length, though the pager knows its buffer.
#[test]
fn a_streamed_buffer_of_an_input_is_not_taken_short() {
    let mut g = linear(DType::F32, TensorKind::Output);
    let weight = TensorId(1);
    g.tensors[1].kind = TensorKind::Input;
    let why = over_placeholders(&g, &[weight], &[(weight, Held::Streamed)]).expect_err("an input");
    assert!(why.to_string().contains("Input tensor 1 "), "{why}");
}

/// A `MoeFfn` over three banks, or over a fused gate+up bank and a down bank, and the ids of its
/// gate, up and down operands.
fn moe(fused: bool) -> (Graph, [TensorId; 3]) {
    let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(8));
    let router = g.weight(f32d(32));
    let gate_exps = g.weight(f32d(512));
    let up_exps = if fused {
        gate_exps
    } else {
        g.weight(f32d(512))
    };
    let down_exps = g.weight(f32d(512));
    let dst = g.output(f32d(8));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: fused,
        dst,
        ne: 8,
        n_expert: 4,
        n_used: 1,
        n_ff_exp: 16,
        scale: 1.0,
        act: infr_core::graph::Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    (g, [gate_exps, up_exps, down_exps])
}

#[test]
fn an_expert_bank_is_taken_short_only_under_a_paged_gate() {
    use crate::pager::Role;
    for fused in [false, true] {
        let (g, [gate, up, down]) = moe(fused);
        let banks = [gate, up, down];
        let mut paged = vec![
            (gate, Held::Expert(Role::Gate)),
            (down, Held::Expert(Role::Down)),
        ];
        if !fused {
            paged.push((up, Held::Expert(Role::Up)));
        }
        over_placeholders(&g, &banks, &paged).expect("paged banks");
        // The gate decides: without it, or with a resident stand-in for it, no bank is read
        // from the pager.
        for bank in banks {
            over_placeholders(&g, &[bank], &paged[1..]).expect_err("an unpaged gate");
            let mut aliased = paged.clone();
            aliased.push((gate, Held::Aliased));
            over_placeholders(&g, &[bank], &aliased).expect_err("an aliased gate");
        }
        // And a bank the pager does not hold is not one it serves.
        for i in 1..paged.len() {
            let mut without = paged.clone();
            let (bank, _) = without.remove(i);
            over_placeholders(&g, &[bank], &without).expect_err("an unregistered bank");
        }
    }
}

#[test]
fn a_bank_its_moe_op_also_reads_otherwise_is_not_taken_short() {
    use crate::pager::Role;
    for operand in 0..10 {
        let (mut g, [gate, up, down]) = moe(false);
        let Op::MoeFfn {
            x,
            router_x,
            router,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            down_scale,
            exp_probs_b,
            expert_ids,
            ..
        } = &mut g.ops[0]
        else {
            unreachable!("the graph's one op");
        };
        match operand {
            0 => *x = down,
            1 => *router_x = down,
            2 => *router = down,
            3 => *down_scale = Some(down),
            4 => *exp_probs_b = Some(down),
            5 => *expert_ids = Some(down),
            6 => *router_b = Some(down),
            7 => *gate_exps_b = Some(down),
            8 => *up_exps_b = Some(down),
            _ => *down_exps_b = Some(down),
        }
        let paged = [
            (gate, Held::Expert(Role::Gate)),
            (up, Held::Expert(Role::Up)),
            (down, Held::Expert(Role::Down)),
        ];
        over_placeholders(&g, &[down], &paged)
            .expect_err(&format!("operand {operand}: read from its buffer too"));
    }
}

#[test]
fn a_bank_outside_its_moe_op_has_no_placeholder() {
    use crate::pager::Role;
    let g = linear(DType::F32, TensorKind::Output);
    let weight = TensorId(1);
    over_placeholders(&g, &[weight], &[(weight, Held::Expert(Role::Gate))])
        .expect_err("a Linear reads its buffer");
}

#[test]
fn an_exl3_weight_has_no_block_length() {
    let lens = with(1, Some(4));
    assert_eq!(refusal(DType::Exl3, TensorKind::Output, lens), None);
}

#[test]
fn a_written_weight_is_refused() {
    let why = refusal(DType::F32, TensorKind::Weight, FITS).expect("refused");
    assert!(why.ends_with("is written, and is a weight"), "{why}");
}
