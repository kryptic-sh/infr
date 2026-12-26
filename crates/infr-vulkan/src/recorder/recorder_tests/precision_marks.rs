//! What the precision log records for the outputs of each dispatch that writes several buffers:
//! the fused producers, which write a full-precision result and the int8 activation blocks of
//! it in one dispatch, and the quantizers, which write only rounded ones.

use super::*;
use crate::precision_spans::Span;
use ash::vk::Handle;
use infr_core::graph::{Graph, Op};
use infr_core::precision::Rounds;
use infr_core::{DType, TensorDesc};

/// Each buffer's size in bytes, past what any case binds.
const BUF_BYTES: usize = 64 * 1024;

/// One recording of a producer on the buffers it is handed.
type Record = Box<dyn Fn(&Recorder<'_>, &[&dyn Buffer])>;

/// A call of one producer on `bufs` buffers: the `full` ones it writes keep full precision and
/// the `rounded` ones are recorded as `rounds`.
struct Case {
    name: &'static str,
    bufs: usize,
    full: &'static [usize],
    rounded: &'static [usize],
    rounds: Rounds,
    /// Whether the kernel needs `shaderFloat8`.
    needs_f8: bool,
    /// Words one buffer holds in place of zeros: the buffer's index and its first words.
    holds: Option<(usize, &'static [u32])>,
    record: Record,
}

impl Case {
    fn rounding(mut self, rounds: Rounds) -> Self {
        self.rounds = rounds;
        self
    }

    fn holding(mut self, buf: usize, words: &'static [u32]) -> Self {
        self.holds = Some((buf, words));
        self
    }

    fn needing_f8(mut self) -> Self {
        self.needs_f8 = true;
        self
    }
}

/// A case that rounds as the plain int8 quantizer does.
fn case(
    name: &'static str,
    bufs: usize,
    full: &'static [usize],
    rounded: &'static [usize],
    record: impl Fn(&Recorder<'_>, &[&dyn Buffer]) + 'static,
) -> Case {
    Case {
        name,
        bufs,
        full,
        rounded,
        rounds: Rounds::ActInt8(om::Q8_PLAIN),
        needs_f8: false,
        holds: None,
        record: Box::new(record),
    }
}

/// Elements in a row. The cases use one, two or four rows; the Hadamard one row of three blocks.
const DIM: usize = 64;
/// The elements of the two-row elementwise cases.
const N: usize = 2 * DIM;

fn cases() -> Vec<Case> {
    vec![
        case("add_rmsnorm_q8", 8, &[3, 4], &[5, 6, 7], |r, b| {
            r.add_rmsnorm_q8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1, DIM, 1e-6)
        }),
        case("rmsnorm_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.rmsnorm_q8(b[0], b[1], b[2], b[3], b[4], b[5], 1, DIM, 1e-6)
        }),
        case("rmsnorm_gate_q8", 7, &[3], &[4, 5, 6], |r, b| {
            r.rmsnorm_gate_q8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], 1, DIM, 1e-6)
        }),
        case("silu_mul_fused_q8", 5, &[1], &[2, 3, 4], |r, b| {
            r.silu_mul_fused_q8(b[0], b[1], b[2], b[3], b[4], 2, DIM, None)
        }),
        case(
            "silu_mul_fused_q8_weight_before",
            6,
            &[2],
            &[3, 4, 5],
            |r, b| {
                r.silu_mul_fused_q8_weight_before(b[0], b[1], b[2], b[3], b[4], b[5], 2, DIM, None)
            },
        ),
        case("gelu_mul_fused_q8", 5, &[1], &[2, 3, 4], |r, b| {
            r.gelu_mul_fused_q8(b[0], b[1], b[2], b[3], b[4], 2, DIM, None)
        }),
        case("silu_mul_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.silu_mul_q8(b[0], b[1], b[2], b[3], b[4], b[5], N, None)
        }),
        case("silu_mul_q8_weight_before", 7, &[3], &[4, 5, 6], |r, b| {
            r.silu_mul_q8_weight_before(b[0], b[1], b[2], b[3], b[4], b[5], b[6], N, DIM, None)
        }),
        case("gelu_mul_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.gelu_mul_q8(b[0], b[1], 0, 0, N, 0, 0, 0, b[2], b[3], b[4], b[5], N)
        }),
        case("mul_sigmoid_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.mul_sigmoid_q8(b[0], b[1], b[2], b[3], b[4], b[5], N, 0, 0, 0)
        }),
        case("head_gate_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.head_gate_q8(b[0], b[1], b[2], b[3], b[4], b[5], N, DIM)
        }),
        case("hadamard_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.hadamard_q8(
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5],
                1,
                3 * DIM,
                DIM,
                false,
                None,
            )
            .unwrap()
        }),
        case("shortconv_q8", 7, &[2, 3], &[4, 5, 6], |r, b| {
            r.shortconv_q8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], 4, DIM, 3)
        }),
        // `shortconv_par_q8` writes the output; the history shift after it rounds nothing.
        case("shortconv_batch_q8", 7, &[2, 3], &[4, 5, 6], |r, b| {
            r.shortconv_batch_q8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], 4, DIM, 3)
        }),
        // Buffers: q, kc, vc, o, qa, dact, sact, pm, pl, pacc.
        case("attn_kv_split_q8", 10, &[3], &[4, 5, 6], |r, b| {
            r.attn_kv_split_q8(
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], 1, 63, 64, 1, 1, DIM,
                512, 1, 1.0, 0, None, false, false, 0, false,
            )
        }),
        // Buffers: q, kc, vc, o, qa, dact, sact, pm, pl, pacc, params, args. `params` holds
        // position 63 and 64 keys, one chunk.
        case("attn_split_live_q8", 12, &[3], &[4, 5, 6], |r, b| {
            let gqa = r.attn_split_replay_gqa_heads(64, 1, 1, DIM, 64, 0, false, false);
            r.attn_live_prologue(b[10], b[11], 1 / gqa, 64, 0);
            // SAFETY: the prologue above wrote `args` for this call, `kv_len` is within one
            // chunk, and `finish` waits while every buffer stays alive.
            unsafe {
                r.attn_kv_split_dynac_q8(
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], 64,
                    1, 1, DIM, 64, 1, 1.0, 0, false, 0,
                )
            }
        })
        .holding(10, &[63, 64]),
        case("quant_q8_with", 4, &[], &[1, 2, 3], |r, b| {
            r.quant_q8_with(b[0], b[1], b[2], b[3], None, 1, DIM)
        }),
        case("quant_q8_with hres", 5, &[], &[1, 2, 3, 4], |r, b| {
            r.quant_q8_with(b[0], b[1], b[2], b[3], Some(b[4]), 1, DIM)
        })
        .rounding(Rounds::ActInt8(om::Q8_OUTLIER)),
        case("quant_q8_gather_with", 5, &[], &[2, 3, 4], |r, b| {
            r.quant_q8_gather_with(b[0], b[1], b[2], b[3], b[4], None, 1, DIM)
        }),
        case(
            "quant_q8_gather_with hres",
            6,
            &[],
            &[2, 3, 4, 5],
            |r, b| r.quant_q8_gather_with(b[0], b[1], b[2], b[3], b[4], Some(b[5]), 1, DIM),
        )
        .rounding(Rounds::ActInt8(om::Q8_OUTLIER)),
        case("quant_q8_lo", 6, &[], &[1, 2, 3, 4, 5], |r, b| {
            r.quant_q8_lo(b[0], b[1], b[2], b[3], b[4], b[5], 1, DIM)
        })
        .rounding(Rounds::ActInt8(om::Q8_TWO_CODE)),
        case("quant_q8_row", 3, &[], &[1, 2], |r, b| {
            r.quant_q8_row(b[0], b[1], b[2], 1, DIM)
        })
        .rounding(Rounds::ActInt8(om::Q8_ROW)),
        case("quant_f8_row", 3, &[], &[1, 2], |r, b| {
            r.quant_f8_row(b[0], b[1], b[2], 1, DIM)
        })
        .rounding(Rounds::ActFp8)
        .needing_f8(),
    ]
}

/// Every full-precision output is recorded as such and every rounded one as its quantizer's: a
/// mark that named the wrong outputs would hold an int8 GEMM to codes that are not there, or an
/// f32 Linear to int8.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn multi_output_producers_round_only_what_they_quantize() {
    let opened = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config()));
    let Some(be) = infr_testkit::gpu_or_skip_noted(opened) else {
        return;
    };
    be.record_precision();
    let zeros = vec![0u8; BUF_BYTES];
    let mut wrong = Vec::new();
    for c in cases() {
        if c.needs_f8 && !be.caps().f8 {
            infr_testkit::note_skip(&format_args!("{} needs shaderFloat8", c.name));
            continue;
        }
        // Resident-BDA weights: the short convolutions read theirs by address.
        let bufs: Vec<_> = (0..c.bufs)
            .map(|_| be.bda_weight_alloc_for_test(BUF_BYTES).unwrap())
            .collect();
        let refs: Vec<&dyn Buffer> = bufs.iter().map(AsRef::as_ref).collect();
        // This allocation is not cleared, and a case reads lengths and row numbers from it.
        for b in &refs {
            be.upload(*b, &zeros).unwrap();
        }
        if let Some((buf, words)) = c.holds {
            be.upload(refs[buf], bytemuck::cast_slice(words)).unwrap();
        }
        let rec = be.recorder().unwrap();
        (c.record)(&rec, &refs);
        if let Err(e) = rec.finish() {
            panic!("{}: {e}", c.name);
        }
        let outputs = c.full.iter().map(|&i| (i, None));
        for (i, want) in outputs.chain(c.rounded.iter().map(|&i| (i, Some(c.rounds)))) {
            let b = Recorder::vkb(refs[i]);
            let got = be.precision_log().written(Span::from(&b));
            if got != want {
                wrong.push(format!("{} buffer {i}: {got:?}, not {want:?}", c.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// An arena sub-buffer shares its handle with its neighbours: a copy or a fill forgets the bytes
/// it writes and no other, dropping the sub-buffer forgets nothing, and dropping the arena forgets
/// all of it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_transfer_into_an_arena_sub_buffer_forgets_only_what_it_writes() {
    /// Each sub-buffer's bytes: an aligned offset apart.
    const SUB: usize = 2 * STORAGE_OFFSET_ALIGN;
    let opened = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config()));
    let Some(be) = infr_testkit::gpu_or_skip_noted(opened) else {
        return;
    };
    be.record_precision();
    let arena = std::sync::Arc::new(
        be.make_alloc(4 * SUB, BufferUsage::Activations)
            .expect("arena"),
    );
    let sub = |i| VkBuffer::act_sub(std::sync::Arc::clone(&arena), i * SUB, SUB);
    let (a, b, c, d) = (sub(0), sub(1), sub(2), sub(3));
    let span = |i: usize, offset: usize, bytes: usize| Span {
        handle: arena.buffer.as_raw(),
        start: (i * SUB + offset) as u64,
        len: bytes as u64,
    };
    let log = be.precision_log();
    let rounds = Rounds::ActInt8(om::Q8_PLAIN);
    for i in 0..4 {
        log.mark_next(om::Mark::Rounds(rounds));
        log.dispatched("quant_q8", &[span(i, 0, SUB)], 1);
    }
    let src = be.alloc(SUB, BufferUsage::Activations).expect("source");
    let rec = be.recorder().expect("recorder");
    // Half of `b` from its middle, and the first half of `c`.
    rec.copy(src.as_ref(), 0, &b, SUB / 2, SUB / 2);
    rec.zero(&c, SUB / 8);
    rec.finish().expect("finish");

    let kept = |i, offset, bytes| log.written(span(i, offset, bytes)) == Some(rounds);
    assert!(kept(0, 0, SUB), "the sub-buffer before the copy's");
    assert!(kept(1, 0, SUB / 2), "the bytes before the copy");
    assert!(!kept(1, SUB / 2, SUB / 2), "the bytes copied");
    assert!(!kept(2, 0, SUB / 2), "the bytes filled");
    assert!(kept(2, SUB / 2, SUB / 2), "the bytes after the fill");
    assert!(kept(3, 0, SUB), "the sub-buffer after the fill's");
    drop((a, b, c, d));
    assert!(kept(0, 0, SUB), "a dropped sub-buffer");
    let handle = arena.buffer.as_raw();
    drop(arena);
    assert_eq!(log.written(Span::whole(handle)), None, "the arena dropped");
}

/// A write inside the activations the chunks of the multi-row GEMV read is found by the bytes it
/// covers, although none of their bindings starts where it does.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_chunk_reads_what_was_written_inside_its_rows() {
    const CHUNK: usize = 16;
    const ROWS: usize = 2 * CHUNK;
    const IN_F: usize = 256;
    const OUT_F: usize = 16;
    let opened = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config()));
    let Some(be) = infr_testkit::gpu_or_skip_noted(opened) else {
        return;
    };
    if !be.caps().i8_dot {
        infr_testkit::note_skip(&"the int8 GEMV needs the packed int8 dot");
        return;
    }
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ROWS, IN_F], DType::F32));
    let weight = g.weight(TensorDesc::new(vec![OUT_F, IN_F], DType::Q4K));
    let dst = g.output(TensorDesc::new(vec![ROWS, OUT_F], DType::F32));
    g.push(Op::Linear {
        x,
        weight,
        dst,
        m: ROWS as u32,
        in_f: IN_F as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    be.record_precision();
    be.op_phase(infr_core::precision::Phase::Prefill);
    let log = be.precision_log();
    log.begin_op(&g, 0, &g.ops[0]);

    let alloc = || {
        let b = be
            .alloc(BUF_BYTES, BufferUsage::Activations)
            .expect("alloc");
        be.upload(b.as_ref(), &[0u8; BUF_BYTES]).expect("upload");
        b
    };
    let (input, qa, dact, sact, y) = (alloc(), alloc(), alloc(), alloc(), alloc());
    let w = be.bda_weight_alloc_for_test(BUF_BYTES).expect("weight");
    be.upload(w.as_ref(), &[0u8; BUF_BYTES]).expect("upload");
    let rec = be.recorder().expect("recorder");
    rec.quant_q8(
        input.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        ROWS,
        IN_F,
    );
    // Inside the second chunk's rows, where no chunk starts.
    let second = (CHUNK * IN_F) as u64;
    let inside = Span {
        start: second + STORAGE_OFFSET_ALIGN as u64,
        len: STORAGE_OFFSET_ALIGN as u64,
        ..Span::from(&Recorder::vkb(qa.as_ref()))
    };
    let two_code = Rounds::ActInt8(om::Q8_TWO_CODE);
    log.mark_next(om::Mark::Rounds(two_code));
    log.dispatched("quant_q8_lo", &[inside], 1);
    log.take_bound();
    rec.linear_mmv_mrow_chunked_at(
        DType::Q4K,
        w.device_addr().expect("address"),
        0,
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        y.as_ref(),
        ROWS,
        CHUNK,
        IN_F,
        OUT_F,
    );
    rec.finish().expect("finish");

    let starts: Vec<u64> = log
        .take_bound()
        .iter()
        .flat_map(|b| &b.reads)
        .filter(|r| r.handle == inside.handle)
        .map(|r| r.start)
        .collect();
    assert!(
        starts.contains(&second) && !starts.contains(&inside.start),
        "{starts:?}"
    );
    let report = be.precision();
    assert!(
        report
            .prefill
            .inconsistent
            .iter()
            .any(|i| i.read == Some(two_code)),
        "{report}"
    );
}
