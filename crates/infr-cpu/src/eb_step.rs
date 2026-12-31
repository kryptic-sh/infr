//! The CPU backend's entropy-bound canvas step: the reference arithmetic of
//! [`infr_core::eb_step`] over the session's buffers, so the CPU can run the device step loop's
//! buffers and answer as a device would ([`infr_core::backend::Backend::canvas_step`]).

use crate::buffer::cpu_buf;
use crate::copy_error;
use infr_core::backend::{Backend, Buffer};
use infr_core::eb_step::{
    self, CanvasStepBufs, StepInput, StepParams, StepState, STATE_ACCEPTED, STATE_CONFIDENT,
    STATE_HAVE_PREV, STATE_HELD, STATE_MEAN_ENTROPY, STATE_STABLE, STATE_STOP, STATE_WORDS,
};

/// Bytes per element of every buffer a canvas step reads or writes.
const WORD: usize = 4;

/// A buffer's leading `n` four-byte words, as bytes.
fn words(buf: &dyn Buffer, what: &str, n: usize) -> infr_core::Result<Vec<[u8; WORD]>> {
    let b = cpu_buf(buf);
    let bytes = b
        .try_read()
        .ok_or_else(|| copy_error(&format!("canvas_step: {what} is paged, not resident")))?;
    let chunks = bytes.as_chunks::<WORD>().0;
    if chunks.len() < n {
        return Err(copy_error(&format!(
            "canvas_step: {what} holds {} words, {n} needed",
            chunks.len()
        )));
    }
    Ok(chunks[..n].to_vec())
}

/// `n` f32 values of a buffer.
fn floats(buf: &dyn Buffer, what: &str, n: usize) -> infr_core::Result<Vec<f32>> {
    Ok(words(buf, what, n)?
        .iter()
        .map(|&w| f32::from_le_bytes(w))
        .collect())
}

/// `n` u32 values of a buffer (the ids the sampler writes into its f32-slot outputs, and the
/// `renoise` ids).
fn ids(buf: &dyn Buffer, what: &str, n: usize) -> infr_core::Result<Vec<u32>> {
    Ok(words(buf, what, n)?
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect())
}

/// One entropy-bound canvas step over `bufs`, the reference over the buffers a device's
/// `canvas_step` kernel reads and writes: the acceptance, the canvas update and the stop test go
/// into `canvas_out`, `accepted` and `state_out`, and nothing else is touched.
pub(crate) fn canvas_step(
    be: &dyn Backend,
    bufs: &CanvasStepBufs<'_>,
    params: &StepParams,
) -> infr_core::Result<()> {
    let rows = params.rows;
    let state_words = floats(bufs.state_in, "state_in", STATE_WORDS)?;
    let state = StepState {
        held: state_words[STATE_HELD] as usize,
        have_prev: state_words[STATE_HAVE_PREV] != 0.0,
    };
    let entropy = floats(bufs.entropy, "entropy", rows)?;
    let argmax = ids(bufs.argmax, "argmax", rows)?;
    let sampled = ids(bufs.sampled, "sampled", rows)?;
    let renoise = ids(bufs.renoise, "renoise", rows)?;
    let prev = ids(bufs.prev_argmax, "prev_argmax", rows)?;
    let out = eb_step::canvas_step(
        &StepInput {
            entropy: &entropy,
            argmax: &argmax,
            sampled: &sampled,
            renoise: &renoise,
            prev_argmax: state.have_prev.then_some(prev.as_slice()),
            params: *params,
        },
        state,
    );

    let mut canvas_bytes = Vec::with_capacity(rows * WORD);
    for &t in &out.canvas {
        canvas_bytes.extend_from_slice(&(t as i32).to_le_bytes());
    }
    be.upload(bufs.canvas_out, &canvas_bytes)?;

    let mut accepted_bytes = Vec::with_capacity(rows * WORD);
    for &a in &out.accepted {
        accepted_bytes.extend_from_slice(&f32::from(u8::from(a)).to_le_bytes());
    }
    be.upload(bufs.accepted, &accepted_bytes)?;

    let mut words = [0f32; STATE_WORDS];
    words[STATE_HELD] = out.state.held as f32;
    words[STATE_HAVE_PREV] = f32::from(u8::from(out.state.have_prev));
    words[STATE_MEAN_ENTROPY] = out.mean_entropy;
    words[STATE_STOP] = f32::from(u8::from(out.stop));
    words[STATE_STABLE] = f32::from(u8::from(out.stable));
    words[STATE_CONFIDENT] = f32::from(u8::from(out.confident));
    words[STATE_ACCEPTED] = out.n_accepted as f32;
    let mut state_bytes = Vec::with_capacity(STATE_WORDS * WORD);
    for w in words {
        state_bytes.extend_from_slice(&w.to_le_bytes());
    }
    be.upload(bufs.state_out, &state_bytes)?;
    Ok(())
}
