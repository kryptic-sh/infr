//! The CPU backend's `Op::EmbedGather` against the host embed, for every table dtype the runner
//! admits to the on-device gather (`infr_core::tensor::EMBED_GATHER_DTYPES`).
//!
//! The tolerance gate's reference runs the plain CPU backend, which reports `embed_gather`, so
//! whether the reference takes the gather or the host embed depends on that table's dtype test.
//! Its cache is keyed on a fingerprint of the code that computes the reference, and the table
//! lives in `infr-core`, which the fingerprint hashes. That is only sound while the two paths
//! agree to the last bit, which is what this checks: the host embed dequantizes the whole table
//! with `dequant_block` and multiplies each row by the embedding scale
//! (`seam/runner/decode.rs`'s `embed_scale`).

use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{embed_gather_supported, DType, TensorDesc, EMBED_GATHER_DTYPES};
use infr_cpu::CpuBackend;

/// Elements per table row: a whole number of blocks of every dtype in the set.
const NE: usize = 256;
const VOCAB: usize = 12;
/// Repeats, out of order and the first and last rows, so row addressing is exercised.
const IDS: [i32; 6] = [5, 0, 11, 5, 3, 7];

/// A `[VOCAB, NE]` table in `dt`: an LCG payload for a quant format, finite floats for the
/// float ones.
fn table_bytes(dt: DType) -> Vec<u8> {
    let n = VOCAB * NE;
    let floats: Vec<f32> = (0..n)
        .map(|i| ((i * 2654435761usize) % 2048) as f32 / 512.0 - 2.0)
        .collect();
    match dt {
        DType::F16 => infr_testkit::f16_bytes(&floats),
        DType::Bf16 => floats
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        _ => infr_testkit::synth_weight(dt, n, 0x5eed),
    }
}

/// `Op::EmbedGather` of `IDS` out of `table` on the CPU backend.
fn gather(dt: DType, table: &[u8], scale: f32) -> Vec<f32> {
    let be = CpuBackend::new_with(Arc::new(Config::default()));
    let mut g = Graph::new();
    let ids = g.input(TensorDesc::new(vec![IDS.len()], DType::I32));
    let w = g.weight(TensorDesc::new(vec![VOCAB, NE], dt));
    let dst = g.output(TensorDesc::new(vec![IDS.len(), NE], DType::F32));
    g.push(Op::EmbedGather {
        ids,
        table: w,
        dst,
        rows: IDS.len() as u32,
        ne: NE as u32,
        scale,
    });
    let plan = be.compile(&g).expect("compile");
    let ids_bytes: Vec<u8> = IDS.iter().flat_map(|i| i.to_le_bytes()).collect();
    let ids_buf = be.alloc(ids_bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(ids_buf.as_ref(), &ids_bytes).unwrap();
    let table_buf = be.alloc(table.len(), BufferUsage::Weights).unwrap();
    be.upload(table_buf.as_ref(), table).unwrap();
    let out_buf = be.alloc(IDS.len() * NE * 4, BufferUsage::Readback).unwrap();
    let mut binds = Bindings::new();
    binds.bind(ids, ids_buf.as_ref());
    binds.bind(w, table_buf.as_ref());
    binds.bind(dst, out_buf.as_ref());
    be.execute(plan.as_ref(), &binds).expect("execute");
    let mut out = vec![0u8; IDS.len() * NE * 4];
    be.download(out_buf.as_ref(), &mut out).unwrap();
    out.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// The host embed: dequantize the whole table once, then scale each wanted row.
fn host_embed(dt: DType, table: &[u8], scale: f32) -> Vec<f32> {
    let all = infr_gguf::dequant::dequant_block(dt, table).expect("host dequant");
    IDS.iter()
        .flat_map(|&id| all[id as usize * NE..(id as usize + 1) * NE].iter())
        .map(|&x| x * scale)
        .collect()
}

#[test]
fn the_gather_and_the_host_embed_agree_bit_for_bit_on_every_admitted_dtype() {
    assert!(!EMBED_GATHER_DTYPES.is_empty());
    // 1.0 is the scale of every model without the gemma embedding scale; the other is not a power
    // of two, so a rounding difference in the multiply shows.
    for scale in [1.0f32, (NE as f32 - 1.0).sqrt()] {
        for &dt in EMBED_GATHER_DTYPES {
            assert!(embed_gather_supported(dt));
            let table = table_bytes(dt);
            let (got, want) = (gather(dt, &table, scale), host_embed(dt, &table, scale));
            assert_eq!(got.len(), want.len(), "{dt:?}");
            assert!(
                got.iter().any(|&x| x != 0.0),
                "{dt:?}: every gathered value is zero, so nothing was compared"
            );
            let differing: Vec<usize> = (0..got.len())
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .collect();
            assert!(
                differing.is_empty(),
                "{dt:?} scale {scale}: the gather and the host embed differ at {} of {} \
                 elements, the first at {}: {} vs {}",
                differing.len(),
                got.len(),
                differing[0],
                got[differing[0]],
                want[differing[0]]
            );
        }
    }
}
