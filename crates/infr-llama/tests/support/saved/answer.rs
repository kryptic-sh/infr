//! What one call to a device is named by, and what its answer is as bytes.

use super::sha256;
use anyhow::{Result, bail, ensure};
use infr_core::precision::{PrecisionReport, intern};
use infr_llama::seam::{ForcedLogits, GreedyTail};
use infr_llama::tolerance::gate::{CtxCall, DriverCall, ForcedCall, TailCall};
use infr_llama::tolerance::oracle::{decode_run, encode_run};
use serde::{Deserialize, Serialize};

/// What one answer holds beside its numbers: a run's logits and positions in the reference
/// cache's encoding, a generation's row as its bits.
#[derive(Serialize, Deserialize)]
pub(super) enum Answer {
    Ctx(usize),
    Run {
        kernels: Vec<String>,
        i8_dot: bool,
        f16_coopmat: bool,
        float_coopmat: bool,
        quant_coopmat: bool,
        coopmat_fresh_acc: bool,
        device_arch: Option<String>,
        device_driver: Option<String>,
        device_integrated: Option<bool>,
        device_id: Option<u32>,
        precision: Option<PrecisionReport>,
    },
    Tail {
        ids: Vec<u32>,
        chained: usize,
        chain_declined: u64,
        chain_allowed: Option<usize>,
        submit_cap: usize,
        recordings: u64,
        decode_refusal: Option<String>,
        paged_layers: usize,
        natural_stop: bool,
        resumed_at_boundary: bool,
        precision: PrecisionReport,
    },
}

// The destructurings and literals below name every field, so that a field added to a run does not
// compile until it is saved.
pub(super) fn split_run(run: &ForcedLogits) -> Result<(Answer, Vec<u8>)> {
    let ForcedLogits {
        positions,
        logits,
        vocab,
        prefill_rows,
        denoise_rows,
        seq,
        kernels,
        i8_dot,
        f16_coopmat,
        float_coopmat,
        quant_coopmat,
        coopmat_fresh_acc,
        device_arch,
        device_driver,
        device_integrated,
        device_id,
        routing,
        chunk_starts,
        precision,
        shape,
    } = run.clone();
    let numbers = encode_run(&ForcedLogits {
        positions,
        logits,
        vocab,
        prefill_rows,
        denoise_rows,
        seq,
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing,
        chunk_starts,
        precision: None,
        shape,
    })?;
    let answer = Answer::Run {
        kernels: kernels.iter().map(|k| k.to_string()).collect(),
        i8_dot,
        f16_coopmat,
        float_coopmat,
        quant_coopmat,
        coopmat_fresh_acc,
        device_arch: device_arch.map(str::to_string),
        device_driver,
        device_integrated,
        device_id,
        precision,
    };
    Ok((answer, numbers))
}

pub(super) fn split_tail(tail: &GreedyTail) -> (Answer, Vec<u8>) {
    let GreedyTail {
        ids,
        chained,
        chain_declined,
        chain_allowed,
        submit_cap,
        recordings,
        decode_refusal,
        paged_layers,
        natural_stop,
        row,
        resumed_at_boundary,
        precision,
    } = tail.clone();
    let answer = Answer::Tail {
        ids,
        chained,
        chain_declined,
        chain_allowed,
        submit_cap,
        recordings,
        decode_refusal: decode_refusal.map(str::to_string),
        paged_layers,
        natural_stop,
        resumed_at_boundary,
        precision,
    };
    let numbers = row.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    (answer, numbers)
}

pub(super) fn join_run(answer: Answer, numbers: &[u8]) -> Result<ForcedLogits> {
    let Answer::Run {
        kernels,
        i8_dot,
        f16_coopmat,
        float_coopmat,
        quant_coopmat,
        coopmat_fresh_acc,
        device_arch,
        device_driver,
        device_integrated,
        device_id,
        precision,
    } = answer
    else {
        bail!("the saved answer is not a run");
    };
    let mut run = decode_run(numbers)?;
    run.kernels = kernels.iter().map(|k| intern(k)).collect();
    run.i8_dot = i8_dot;
    run.f16_coopmat = f16_coopmat;
    run.float_coopmat = float_coopmat;
    run.quant_coopmat = quant_coopmat;
    run.coopmat_fresh_acc = coopmat_fresh_acc;
    run.device_arch = device_arch.as_deref().map(intern);
    run.device_driver = device_driver;
    run.device_integrated = device_integrated;
    run.device_id = device_id;
    run.precision = precision;
    Ok(run)
}

pub(super) fn join_tail(answer: Answer, numbers: &[u8]) -> Result<GreedyTail> {
    let Answer::Tail {
        ids,
        chained,
        chain_declined,
        chain_allowed,
        submit_cap,
        recordings,
        decode_refusal,
        paged_layers,
        natural_stop,
        resumed_at_boundary,
        precision,
    } = answer
    else {
        bail!("the saved answer is not a generation");
    };
    let (words, rest) = numbers.as_chunks::<4>();
    ensure!(rest.is_empty(), "the saved row ends inside a value");
    Ok(GreedyTail {
        ids,
        chained,
        chain_declined,
        chain_allowed,
        submit_cap,
        recordings,
        decode_refusal: decode_refusal.as_deref().map(intern),
        paged_layers,
        natural_stop,
        row: words
            .iter()
            .map(|w| f32::from_bits(u32::from_le_bytes(*w)))
            .collect(),
        resumed_at_boundary,
        precision,
    })
}

// What names a call: everything the device is given.

fn tokens(ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    format!("{}:{}", ids.len(), sha256(&bytes))
}

pub(super) fn ctx_call(c: &CtxCall) -> String {
    format!("ctx {} first {} want {}", c.config.name, c.first, c.want)
}

/// A forced run follows its reference's tokens and, on a routed-expert model, its selections.
pub(super) fn forced_call(c: &ForcedCall) -> String {
    let routing = c.along.routing.as_ref().map_or_else(String::new, |r| {
        let layers: Vec<u32> = r.layers.iter().map(|&l| l as u32).collect();
        format!(" route {} {} {}", tokens(&layers), r.n_used, tokens(&r.ids))
    });
    let denoise = if c.denoise.is_empty() {
        String::new()
    } else {
        format!(" denoise {:?}", c.denoise)
    };
    format!(
        "forced {} head {:?} rows {} of {} along {}{routing}{denoise}",
        c.config.name,
        c.head,
        c.along.prefill_rows,
        c.along.positions.len(),
        tokens(&c.along.seq),
    )
}

pub(super) fn driver_call(c: &DriverCall) -> String {
    format!(
        "driver {} steps {} prompt {}",
        c.config.name,
        c.steps,
        tokens(c.prompt)
    )
}

pub(super) fn tail_call(c: &TailCall) -> String {
    format!(
        "tail {} steps {} chain {:?} ignore_eos {} prompt {}",
        c.config.name,
        c.steps,
        c.chain,
        c.ignore_eos,
        tokens(c.prompt)
    )
}
