//! What the precision log records for the outputs of each dispatch that writes several buffers:
//! the fused producers, which write a full-precision result and the int8 activation blocks of
//! it in one dispatch, and the quantizers, which write only rounded ones.

use super::*;
use ash::vk::Handle;
use infr_core::precision::Rounds;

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
            "silu_mul_fused_q8_post_clamp",
            5,
            &[1],
            &[2, 3, 4],
            |r, b| {
                r.silu_mul_fused_q8(
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    b[4],
                    2,
                    DIM,
                    Some(infr_core::graph::SwigluClamp::PostAct(1.5)),
                )
            },
        ),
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
        case("situ_mul_fused_q8", 5, &[1], &[2, 3, 4], |r, b| {
            r.situ_mul_fused_q8(b[0], b[1], b[2], b[3], b[4], 2, DIM, 2.0, 1.5)
        }),
        case("situ_mul_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.situ_mul_q8(b[0], b[1], b[2], b[3], b[4], b[5], N, 2.0, 1.5)
        }),
        case("silu_mul_q8", 6, &[2], &[3, 4, 5], |r, b| {
            r.silu_mul_q8(b[0], b[1], b[2], b[3], b[4], b[5], N, None)
        }),
        case("silu_mul_q8_post_clamp", 6, &[2], &[3, 4, 5], |r, b| {
            r.silu_mul_q8(
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5],
                N,
                Some(infr_core::graph::SwigluClamp::PostAct(1.5)),
            )
        }),
        case("silu_mul_q8_weight_before", 7, &[3], &[4, 5, 6], |r, b| {
            r.silu_mul_q8_weight_before(b[0], b[1], b[2], b[3], b[4], b[5], b[6], N, DIM, None)
        }),
        case("swiglu_oai_mul_q8", 9, &[5], &[6, 7, 8], |r, b| {
            let gate_up = GateUp::Split(b[0], b[1]);
            let bias = ActBias {
                gate: Some(b[2]),
                up: Some(b[3]),
                row_expert: Some(b[4]),
            };
            let q8 = Q8Out {
                qa: b[6],
                dact: b[7],
                sact: b[8],
            };
            r.swiglu_oai_mul(gate_up, bias, b[5], Some(q8), 2, DIM)
                .expect("record");
        }),
        case("swiglu_oai_mul_fused_q8", 8, &[4], &[5, 6, 7], |r, b| {
            let bias = ActBias {
                gate: Some(b[1]),
                up: Some(b[2]),
                row_expert: Some(b[3]),
            };
            let q8 = Q8Out {
                qa: b[5],
                dact: b[6],
                sact: b[7],
            };
            r.swiglu_oai_mul(GateUp::Fused(b[0]), bias, b[4], Some(q8), 2, DIM)
                .expect("record");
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
        case("xielu_q8", 5, &[1], &[2, 3, 4], |r, b| {
            r.xielu_q8(
                b[0], b[1], b[2], b[3], b[4], N as u32, 0.3, -0.1, 0.5, -1e-6,
            )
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
            let got = be.precision_log().written((b.buffer.as_raw(), b.offset));
            if got != want {
                wrong.push(format!("{} buffer {i}: {got:?}, not {want:?}", c.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
