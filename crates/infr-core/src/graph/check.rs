use super::{Activation, AttnMask, Graph, HADAMARD_MAX_BLOCK, Op, TensorKind};
use crate::tensor::{DType, TensorId};

/// Refuse a graph whose norm op reads a weight that is not f32, naming the op, the tensor and its
/// dtype. The GPU norm kernels (Vulkan's `rmsnorm*`/`layernorm`, Metal's `rmsnorm_*`) bind the
/// weight as plain floats, so an f16 or bf16 weight is read as twice as many floats: wrong values,
/// and reads past the end of the buffer. The loader widens every norm weight to f32, so this is
/// the backstop for a graph builder that does not; a GPU backend runs it when it compiles a graph.
/// The CPU backend reads a weight in any dtype and does not.
pub fn check_norm_weights_f32(g: &Graph) -> Result<(), String> {
    for (index, op) in g.ops.iter().enumerate() {
        let weights: [Option<TensorId>; 2] = match *op {
            Op::RmsNorm { weight, .. }
            | Op::RmsNormAdd { weight, .. }
            | Op::GatedRmsNorm { weight, .. }
            | Op::QkNormRope { weight, .. } => [Some(weight), None],
            Op::LayerNorm { weight, bias, .. } => [Some(weight), Some(bias)],
            Op::QkNorm { weight, .. } => [weight, None],
            Op::AttnRes { score_w, .. } => [Some(score_w), None],
            _ => continue,
        };
        for w in weights.into_iter().flatten() {
            let dtype = g.desc(w).dtype;
            if dtype != DType::F32 {
                let name = g.tensors[w.0 as usize]
                    .label
                    .as_deref()
                    .map_or_else(|| format!("tensor {}", w.0), |l| format!("{l:?}"));
                return Err(format!(
                    "Op::{} (op {index}) reads the weight {name} as {dtype:?}; the norm kernels \
                     read f32, so the loader must widen it",
                    op.kind()
                ));
            }
        }
    }
    Ok(())
}

/// Refuse a graph whose rope op takes a frequency table that does not hold an f32 divisor for
/// each of the `rope_dim / 2` pairs it rotates ([`Op::Rope`], [`Op::QkNormRope`] and
/// [`Op::Mla`]'s `freq_factors`), naming the op and both counts. The GPU kernels index the table
/// by pair and do not know its length; a GPU backend runs this when it compiles a graph.
pub fn check_freq_factors(g: &Graph) -> Result<(), String> {
    for (index, op) in g.ops.iter().enumerate() {
        let (table, rope_dim) = match *op {
            Op::Rope {
                freq_factors,
                rope_dim,
                ..
            }
            | Op::QkNormRope {
                freq_factors,
                rope_dim,
                ..
            } => (freq_factors, rope_dim),
            Op::Mla {
                freq_factors,
                qk_rope_dim,
                ..
            } => (freq_factors, qk_rope_dim),
            _ => continue,
        };
        let Some(table) = table else {
            continue;
        };
        let d = g.desc(table);
        let pairs = rope_dim as usize / 2;
        if d.dtype != DType::F32 || d.numel() < pairs {
            return Err(format!(
                "Op::{} (op {index}) rotates {pairs} pairs, and its frequency table holds {} \
                 {:?} values, not {pairs} or more F32",
                op.kind(),
                d.numel(),
                d.dtype
            ));
        }
    }
    Ok(())
}

/// What a gated op asks for of [`Activation::SwigluOai`] and the biases of [`Op::MoeFfn`] and
/// [`Op::MoeRoute`], which not every backend or route computes: the one list of them, so that no
/// check misses one.
#[derive(Clone, Copy, Debug)]
pub struct GatedFields {
    /// The op's activation; `None` for [`Op::MoeRoute`], which has none.
    pub act: Option<Activation>,
    pub router_b: Option<TensorId>,
    pub gate_exps_b: Option<TensorId>,
    pub up_exps_b: Option<TensorId>,
    pub down_exps_b: Option<TensorId>,
}

impl GatedFields {
    /// The fields of `op`; `None` for an op that has none of them.
    pub fn of(op: &Op) -> Option<Self> {
        let none = Self {
            act: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
        };
        match *op {
            Op::MoeFfn {
                act,
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
                ..
            } => Some(Self {
                act: Some(act),
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
            }),
            Op::MoeRoute { router_b, .. } => Some(Self { router_b, ..none }),
            Op::GatedAct { act, .. } | Op::GatedActFused { act, .. } => Some(Self {
                act: Some(act),
                ..none
            }),
            _ => None,
        }
    }

    /// The first of the fields that is set, by name.
    pub fn first(&self) -> Option<&'static str> {
        [
            (
                self.act == Some(Activation::SwigluOai),
                "Activation::SwigluOai",
            ),
            (
                matches!(self.act, Some(Activation::Situ { .. })),
                "Activation::Situ",
            ),
            (self.router_b.is_some(), "router_b"),
            (self.gate_exps_b.is_some(), "gate_exps_b"),
            (self.up_exps_b.is_some(), "up_exps_b"),
            (self.down_exps_b.is_some(), "down_exps_b"),
        ]
        .into_iter()
        .find_map(|(set, name)| set.then_some(name))
    }
}

/// Refuses every one of [`GatedFields`]. A backend, or a route of one, that implements none of
/// them runs this when it compiles a graph, so that none is ignored. `Err` names the op and what
/// it asks for.
pub fn check_unimplemented_gated_fields(g: &Graph) -> Result<(), String> {
    for (i, op) in g.ops.iter().enumerate() {
        if let Some(what) = GatedFields::of(op).and_then(|f| f.first()) {
            return Err(format!(
                "op {i} ({}) uses {what}, which this backend does not implement",
                op.kind()
            ));
        }
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::EbSample`]: f32 operands, at
/// least one row and one logit, `x` holding `rows × n` values, `draws` a graph input of `rows + 1`
/// and each output `rows` (the optional `dst_max`/`dst_z` included when present).
pub fn check_eb_sample(g: &Graph, op: &Op) -> Result<(), String> {
    let Op::EbSample {
        x,
        draws,
        dst_argmax,
        dst_entropy,
        dst_sampled,
        dst_max,
        dst_z,
        rows,
        n,
    } = *op
    else {
        return Err(format!("check_eb_sample: got {}", op.kind()));
    };
    if rows == 0 || n == 0 {
        return Err(format!("Op::EbSample: {rows} rows of {n} logits is empty"));
    }
    let total = u64::from(rows) * u64::from(n);
    let check = |what: &str, t: TensorId, want: u64| -> Result<(), String> {
        let d = g.desc(t);
        if d.dtype != DType::F32 {
            return Err(format!(
                "Op::EbSample: {what} must be F32, got {:?}",
                d.dtype
            ));
        }
        if (d.numel() as u64) < want {
            return Err(format!(
                "Op::EbSample: {what} holds {} values, short of {want}",
                d.numel()
            ));
        }
        Ok(())
    };
    for (what, t, want) in [
        ("x", x, total),
        ("draws", draws, u64::from(rows) + 1),
        ("dst_argmax", dst_argmax, u64::from(rows)),
        ("dst_entropy", dst_entropy, u64::from(rows)),
        ("dst_sampled", dst_sampled, u64::from(rows)),
    ] {
        check(what, t, want)?;
    }
    for (what, t) in [("dst_max", dst_max), ("dst_z", dst_z)] {
        if let Some(t) = t {
            check(what, t, u64::from(rows))?;
        }
    }
    if g.tensors[draws.0 as usize].kind != TensorKind::Input {
        return Err("Op::EbSample: draws must be a graph input, which the host writes".into());
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::SoftmaxLinear`]: f32 `x`
/// holding `rows × vocab` logits, an f16 `weight` of at least `vocab × ne` elements, f32 `max`,
/// `z` of at least `rows` values each, f32 `dst` holding `rows × ne`, and an optional f32
/// `scale_buf` of at least one value.
pub fn check_softmax_linear(g: &Graph, op: &Op) -> Result<(), String> {
    let Op::SoftmaxLinear {
        x,
        weight,
        max,
        z,
        dst,
        scale_buf,
        rows,
        vocab,
        ne,
        ..
    } = *op
    else {
        return Err(format!("check_softmax_linear: got {}", op.kind()));
    };
    if rows == 0 || vocab == 0 || ne == 0 {
        return Err(format!(
            "Op::SoftmaxLinear: {rows} rows of {vocab} logits into {ne} dims is empty"
        ));
    }
    let check = |what: &str, t: TensorId, dtype: DType, want: u64| -> Result<(), String> {
        let d = g.desc(t);
        if d.dtype != dtype {
            return Err(format!(
                "Op::SoftmaxLinear: {what} must be {dtype:?}, got {:?}",
                d.dtype
            ));
        }
        if (d.numel() as u64) < want {
            return Err(format!(
                "Op::SoftmaxLinear: {what} holds {} elements, short of {want}",
                d.numel()
            ));
        }
        Ok(())
    };
    for (what, t, dtype, want) in [
        ("x", x, DType::F32, u64::from(rows) * u64::from(vocab)),
        (
            "weight",
            weight,
            DType::F16,
            u64::from(vocab) * u64::from(ne),
        ),
        ("max", max, DType::F32, u64::from(rows)),
        ("z", z, DType::F32, u64::from(rows)),
        ("dst", dst, DType::F32, u64::from(rows) * u64::from(ne)),
    ] {
        check(what, t, dtype, want)?;
    }
    if let Some(t) = scale_buf {
        check("scale_buf", t, DType::F32, 1)?;
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::ExpSparseSoft`]: f32 `x`
/// holding `rows × vocab` logits, an f16 `table` of at least `vocab × ne` elements (and an even
/// count, so the f16 rows can be read as 32-bit words), f32 `dst` holding `rows × ne`, an optional
/// f32 `dst_dropped` of `rows`, an optional f32 `scale_buf` of at least one value, and `k` in
/// `1..=min(vocab, EXP_SPARSE_SC_K)`.
pub fn check_exp_sparse_soft(g: &Graph, op: &Op) -> Result<(), String> {
    let Op::ExpSparseSoft {
        x,
        table,
        dst,
        dst_dropped,
        scale_buf,
        rows,
        vocab,
        ne,
        k,
        ..
    } = *op
    else {
        return Err(format!("check_exp_sparse_soft: got {}", op.kind()));
    };
    if rows == 0 || vocab == 0 || ne == 0 {
        return Err(format!(
            "Op::ExpSparseSoft: {rows} rows of {vocab} logits into {ne} dims is empty"
        ));
    }
    let kmax = crate::sparse_sc::EXP_SPARSE_SC_K;
    if k == 0 || k > vocab || k > kmax {
        return Err(format!(
            "Op::ExpSparseSoft: k {k} is not in 1..=min({vocab}, {kmax})"
        ));
    }
    let table_elems = u64::from(vocab) * u64::from(ne);
    if table_elems % 2 != 0 {
        return Err(format!(
            "Op::ExpSparseSoft: f16 table of {vocab}×{ne} elements is odd; it is read as 32-bit words"
        ));
    }
    let check = |what: &str, t: TensorId, dtype: DType, want: u64| -> Result<(), String> {
        let d = g.desc(t);
        if d.dtype != dtype {
            return Err(format!(
                "Op::ExpSparseSoft: {what} must be {dtype:?}, got {:?}",
                d.dtype
            ));
        }
        if (d.numel() as u64) < want {
            return Err(format!(
                "Op::ExpSparseSoft: {what} holds {} elements, short of {want}",
                d.numel()
            ));
        }
        Ok(())
    };
    for (what, t, dtype, want) in [
        ("x", x, DType::F32, u64::from(rows) * u64::from(vocab)),
        ("table", table, DType::F16, table_elems),
        ("dst", dst, DType::F32, u64::from(rows) * u64::from(ne)),
    ] {
        check(what, t, dtype, want)?;
    }
    if let Some(t) = dst_dropped {
        check("dst_dropped", t, DType::F32, u64::from(rows))?;
    }
    if let Some(t) = scale_buf {
        check("scale_buf", t, DType::F32, 1)?;
    }
    Ok(())
}

/// The geometry check the backends' `Backend::build_sc_embt` runs before transposing an embedding
/// table into DiffusionGemma's f16 `sc_embT` weight: a `table` of `dtype` holding at least
/// `vocab × ne` elements, an `F16` `dst` holding at least `ne × vocab`, and an `ne` that is a
/// nonzero multiple of 32 — the kernel writes whole 32-element sub-blocks for every dtype, `F32`
/// included — and, for a quantized table, of the dtype's own block too.
pub fn check_embed_transpose(
    dtype: DType,
    table_numel: usize,
    dst_dtype: DType,
    dst_numel: usize,
    ne: usize,
    vocab: usize,
) -> Result<(), String> {
    if vocab == 0 || ne == 0 {
        return Err(format!(
            "embed_transpose: a {vocab}-row table of {ne} elements is empty"
        ));
    }
    if !ne.is_multiple_of(32) {
        return Err(format!(
            "embed_transpose: ne {ne} is not a nonzero multiple of 32; the kernel writes whole \
             32-element sub-blocks"
        ));
    }
    let (block_elems, _) = crate::decode_spec::block_layout(dtype);
    if block_elems == 0 {
        return Err(format!(
            "embed_transpose: {dtype:?} has no element block layout to decode"
        ));
    }
    if !ne.is_multiple_of(block_elems) {
        return Err(format!(
            "embed_transpose: ne {ne} is not a whole number of {dtype:?} blocks ({block_elems})"
        ));
    }
    let want = vocab
        .checked_mul(ne)
        .ok_or_else(|| format!("embed_transpose: {vocab}×{ne} overflows"))?;
    if table_numel < want {
        return Err(format!(
            "embed_transpose: table holds {table_numel} elements, short of {vocab}×{ne} = {want}"
        ));
    }
    if dst_dtype != DType::F16 {
        return Err(format!(
            "embed_transpose: dst must be F16, got {dst_dtype:?}"
        ));
    }
    if dst_numel < want {
        return Err(format!(
            "embed_transpose: dst holds {dst_numel} elements, short of {ne}×{vocab} = {want}"
        ));
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::Hadamard`] or
/// [`Op::HadamardPerm`]: f32 operands, a power-of-two `block` of at most [`HADAMARD_MAX_BLOCK`]
/// that divides `n`, `signs` holding `n` values, and `x` and `dst` holding `rows × n`. A permuted
/// input must cover `hd * nk * rep == n` and cannot alias `dst` (the permutation moves elements
/// between blocks).
pub fn check_hadamard(g: &Graph, op: &Op) -> Result<(), String> {
    let (x, signs, dst, rows, n, block, perm) = match *op {
        Op::Hadamard {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            ..
        } => (x, signs, dst, rows, n, block, None),
        Op::HadamardPerm {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            hd,
            nk,
            rep,
            ..
        } => (x, signs, dst, rows, n, block, Some((hd, nk, rep))),
        _ => return Err(format!("check_hadamard: got {}", op.kind())),
    };
    let op_name = if perm.is_some() {
        "Op::HadamardPerm"
    } else {
        "Op::Hadamard"
    };
    if !block.is_power_of_two() || block > HADAMARD_MAX_BLOCK {
        return Err(format!(
            "{op_name}: block {block} is not a power of two of at most {HADAMARD_MAX_BLOCK}"
        ));
    }
    if n == 0 || !n.is_multiple_of(block) {
        return Err(format!(
            "{op_name}: block {block} does not divide the row width {n}"
        ));
    }
    if let Some((hd, nk, rep)) = perm {
        if hd == 0 || nk == 0 || rep == 0 {
            return Err(format!(
                "{op_name}: hd, nk and rep must be nonzero (got hd={hd}, nk={nk}, rep={rep})"
            ));
        }
        let width = u128::from(hd) * u128::from(nk) * u128::from(rep);
        if width != u128::from(n) {
            return Err(format!(
                "{op_name}: hd*nk*rep = {width} does not match the row width {n}"
            ));
        }
        if x == dst {
            return Err(format!(
                "{op_name}: dst may not be x (the permutation moves across blocks)"
            ));
        }
    }
    let total = u64::from(rows) * u64::from(n);
    for (what, t, want) in [
        ("x", x, total),
        ("signs", signs, u64::from(n)),
        ("dst", dst, total),
    ] {
        let d = g.desc(t);
        if d.dtype != crate::DType::F32 {
            return Err(format!("{op_name}: {what} must be F32, got {:?}", d.dtype));
        }
        if (d.numel() as u64) < want {
            return Err(format!(
                "{op_name}: {what} holds {} values, short of {want}",
                d.numel()
            ));
        }
    }
    Ok(())
}

/// The host-side geometry check every backend runs before an [`Op::GatherRows`]: dtypes, the
/// column window inside a source row, groups that cannot overlap, and an `idx` and `dst` large
/// enough for every entry the op touches. Returns the source's row count, the bound past which an
/// index is out of range. Index VALUES are not checked here; see the op's doc.
pub fn check_gather_rows(g: &Graph, op: &Op) -> Result<usize, String> {
    let Op::GatherRows {
        src,
        idx,
        dst,
        rows,
        idx_off,
        src_stride,
        src_col,
        n,
        group,
        dst_group_stride,
        dst_row_off,
        ..
    } = *op
    else {
        return Err(format!("check_gather_rows: got {}", op.kind()));
    };
    for (what, t, want) in [
        ("src", src, crate::DType::F32),
        ("idx", idx, crate::DType::I32),
        ("dst", dst, crate::DType::F32),
    ] {
        let got = g.desc(t).dtype;
        if got != want {
            return Err(format!(
                "Op::GatherRows: {what} must be {want:?}, got {got:?}"
            ));
        }
    }
    if src == dst {
        return Err("Op::GatherRows: src and dst are the same tensor".into());
    }
    if n == 0 || group == 0 {
        return Err(format!(
            "Op::GatherRows: n {n} / group {group} — a gather copies at least one column of at \
             least one row per group"
        ));
    }
    if u64::from(src_col) + u64::from(n) > u64::from(src_stride) {
        return Err(format!(
            "Op::GatherRows: columns [{src_col}, {src_col} + {n}) leave a {src_stride}-wide \
             source row"
        ));
    }
    if u64::from(dst_row_off) + u64::from(group) > u64::from(dst_group_stride) {
        return Err(format!(
            "Op::GatherRows: a group of {group} rows at offset {dst_row_off} overruns its \
             {dst_group_stride}-row stride into the next group"
        ));
    }
    let idx_len = g.desc(idx).numel() as u64;
    if u64::from(idx_off) + u64::from(rows) > idx_len {
        return Err(format!(
            "Op::GatherRows: entries [{idx_off}, {idx_off} + {rows}) leave the {idx_len}-entry \
             index"
        ));
    }
    if rows > 0 {
        let last = u64::from(rows - 1);
        let (grp, g64) = (last / u64::from(group), u64::from(group));
        let dst_rows = grp
            .checked_mul(u64::from(dst_group_stride))
            .and_then(|v| v.checked_add(u64::from(dst_row_off)))
            .and_then(|v| v.checked_add(last % g64))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                format!(
                    "Op::GatherRows: destination row count overflows u64 (rows={rows}, \
                     group={group}, dst_group_stride={dst_group_stride}, \
                     dst_row_off={dst_row_off})"
                )
            })?;
        let dst_len = g.desc(dst).numel() as u64;
        let need = dst_rows.checked_mul(u64::from(n)).ok_or_else(|| {
            format!(
                "Op::GatherRows: writes {dst_rows} rows of {n} (overflows u64) into a \
                 {dst_len}-element dst"
            )
        })?;
        if need > dst_len {
            return Err(format!(
                "Op::GatherRows: writes {dst_rows} rows of {n} into a {dst_len}-element dst"
            ));
        }
    }
    Ok(g.desc(src).numel() / src_stride as usize)
}

/// The host-side check of an additive score bias read at row stride `cols`: [`Op::Attention`]'s
/// `key_bias` and its segment's [`CompSegment::bias`](super::CompSegment::bias), and [`Op::Mla`]'s `key_bias`. The kernels
/// index it as `bias[row * cols + col]`, so the shape must be EXACTLY `rows * cols` f32: a shorter
/// one is read past its end, and a longer one (an [`Op::TopkMask`] run at a wider `kv_len`) puts
/// every row after the first at the wrong offset, which no kernel can notice.
pub fn check_score_bias(
    g: &Graph,
    bias: TensorId,
    rows: u32,
    cols: u32,
    what: &str,
) -> Result<(), String> {
    let d = g.desc(bias);
    if d.dtype != crate::DType::F32 {
        return Err(format!("{what}: the bias must be F32, got {:?}", d.dtype));
    }
    let (have, want) = (d.numel() as u64, u64::from(rows) * u64::from(cols));
    if have != want {
        return Err(format!(
            "{what}: the bias holds {have} elements, not rows {rows} x {cols} — it is read at row \
             stride {cols}"
        ));
    }
    Ok(())
}

/// The host-side check every backend runs before an [`Op::Attention`]: the `key_bias` shape
/// ([`check_score_bias`]) and, when `comp` is set, the segment's contract on [`CompSegment`](super::CompSegment) and
/// the field's doc, which a kernel cannot enforce. A zero ratio would divide by zero; a cache whose
/// rows are not whole, or fewer than `len`, would be read past its end or at the wrong offset; a
/// cache in another dtype than the raw one is not the reference's layout (`llama_kv_cache_dsv4`
/// allocates every tier with the same `type_k`). Which dtypes a kernel reads is each backend's
/// business.
pub fn check_attention(g: &Graph, op: &Op) -> Result<(), String> {
    let Op::Attention {
        k_cache,
        rows,
        kv_len,
        n_kv,
        head_dim,
        mask,
        key_bias,
        comp,
        ..
    } = *op
    else {
        return Err(format!("check_attention: got {}", op.kind()));
    };
    if let Some(b) = key_bias {
        check_score_bias(g, b, rows, kv_len, "Op::Attention key_bias")?;
    }
    if let AttnMask::BidirectionalAlibi { max_bias_bits } = mask {
        let max_bias = f32::from_bits(max_bias_bits);
        if !max_bias.is_finite() || max_bias < 0.0 {
            return Err(format!(
                "Op::Attention BidirectionalAlibi: max_bias ({max_bias}) must be finite and >= 0"
            ));
        }
    }
    let Some(c) = comp else {
        return Ok(());
    };
    if c.ratio == 0 {
        return Err("Op::Attention comp: ratio 0 — a block holds at least one position".into());
    }
    if key_bias.is_some() {
        return Err(
            "Op::Attention comp: key_bias is set too — the compressed segment carries its own \
             bias and no backend combines a raw-side one with it"
                .into(),
        );
    }
    if matches!(
        mask,
        AttnMask::Canvas { .. }
            | AttnMask::BidirectionalSwa(_)
            | AttnMask::BidirectionalLeftWindow(_)
            | AttnMask::BidirectionalAlibi { .. }
    ) {
        return Err(format!(
            "Op::Attention comp: AttnMask::{mask:?} — compressed visibility is causal by definition"
        ));
    }
    let (cd, kd) = (g.desc(c.cache).dtype, g.desc(k_cache).dtype);
    if cd != kd {
        return Err(format!(
            "Op::Attention comp: the compressed cache is {cd:?} but the raw cache is {kd:?} — \
             every tier shares one cache dtype"
        ));
    }
    let row = u64::from(n_kv) * u64::from(head_dim);
    let numel = g.desc(c.cache).numel() as u64;
    if row == 0 || !numel.is_multiple_of(row) {
        return Err(format!(
            "Op::Attention comp: the compressed cache holds {numel} elements, not whole rows of \
             n_kv x head_dim = {row}"
        ));
    }
    if numel / row < u64::from(c.len) {
        return Err(format!(
            "Op::Attention comp: the compressed cache holds {} rows but len is {}",
            numel / row,
            c.len
        ));
    }
    if let Some(b) = c.bias {
        check_score_bias(g, b, rows, c.len, "Op::Attention comp")?;
    }
    Ok(())
}

/// Shared host-side validation for [`Op::MsaIndexer`] and [`Op::MsaAttention`] geometry.
/// Returns `(n_blk, cap_rows)` on success.
pub fn check_msa_indexer(g: &Graph, op: &Op) -> Result<(usize, usize), String> {
    let Op::MsaIndexer {
        k_cache,
        rows,
        kv_len,
        n_head,
        head_dim,
        block_size,
        top_k,
        ..
    } = *op
    else {
        return Err(format!("check_msa_indexer: got {}", op.kind()));
    };
    if rows == 0 || kv_len == 0 || n_head == 0 || head_dim == 0 || block_size == 0 || top_k == 0 {
        return Err(format!(
            "Op::MsaIndexer: rows ({rows}), kv_len ({kv_len}), n_head ({n_head}), \
             head_dim ({head_dim}), block_size ({block_size}), and top_k ({top_k}) must be >= 1"
        ));
    }
    let n_blk = kv_len.div_ceil(block_size) as usize;
    if (top_k as usize) > n_blk {
        return Err(format!(
            "Op::MsaIndexer: top_k {top_k} exceeds block count {n_blk} (kv_len {kv_len}, block_size {block_size})"
        ));
    }
    let hd = head_dim as usize;
    let numel = g.desc(k_cache).numel();
    let cap_rows = numel / hd;
    if cap_rows < kv_len as usize {
        return Err(format!(
            "Op::MsaIndexer: indexer cache holds {cap_rows} rows but kv_len is {kv_len}"
        ));
    }
    Ok((n_blk, cap_rows))
}

/// Shared host-side validation for [`Op::MsaAttention`]. Returns `(n_blk, cap_rows)` on success.
pub fn check_msa_attention(g: &Graph, op: &Op) -> Result<(usize, usize), String> {
    let Op::MsaAttention {
        k_cache,
        v_cache,
        block_idx,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        block_size,
        top_k,
        ..
    } = *op
    else {
        return Err(format!("check_msa_attention: got {}", op.kind()));
    };
    if rows == 0
        || kv_len == 0
        || n_head == 0
        || n_kv == 0
        || head_dim == 0
        || block_size == 0
        || top_k == 0
    {
        return Err(format!(
            "Op::MsaAttention: rows ({rows}), kv_len ({kv_len}), n_head ({n_head}), n_kv ({n_kv}), \
             head_dim ({head_dim}), block_size ({block_size}), and top_k ({top_k}) must be >= 1"
        ));
    }
    if !n_head.is_multiple_of(n_kv) {
        return Err(format!(
            "Op::MsaAttention: n_head ({n_head}) is not divisible by n_kv ({n_kv})"
        ));
    }
    let n_blk = kv_len.div_ceil(block_size) as usize;
    if (top_k as usize) > n_blk {
        return Err(format!(
            "Op::MsaAttention: top_k {top_k} exceeds block count {n_blk} (kv_len {kv_len}, block_size {block_size})"
        ));
    }
    let need_idx = rows as usize * n_kv as usize * top_k as usize;
    let have_idx = g.desc(block_idx).numel();
    if have_idx < need_idx {
        return Err(format!(
            "Op::MsaAttention: block_idx holds {have_idx} elements, need {need_idx}"
        ));
    }
    let row_elems = n_kv as usize * head_dim as usize;
    let cap_k = g.desc(k_cache).numel() / row_elems;
    let cap_v = g.desc(v_cache).numel() / row_elems;
    let cap_rows = cap_k.min(cap_v);
    if cap_rows < kv_len as usize {
        return Err(format!(
            "Op::MsaAttention: cache holds {cap_rows} rows (k={cap_k}, v={cap_v}) but kv_len is {kv_len}"
        ));
    }
    Ok((n_blk, cap_rows))
}
