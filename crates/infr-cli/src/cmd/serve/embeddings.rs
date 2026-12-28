//! Preparation and execution for `POST /v1/embeddings` on a [`GenBackend`].

use super::generator::GenBackend;
use super::reply;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub(super) struct PreparedEmbeddings {
    pub(super) sequences: Vec<Vec<u32>>,
}

fn validate_embedding_support_and_dims(
    be: &dyn GenBackend,
    dimensions: Option<usize>,
) -> anyhow::Result<()> {
    if !be.supports_embeddings() {
        return Err(infr_server::ParamError {
            param: "model",
            message: "this model does not support embeddings".into(),
        }
        .into());
    }
    if let Some(dim) = dimensions {
        let too_big = be.embedding_dim().is_some_and(|max| dim > max);
        if dim == 0 || too_big {
            let max = be.embedding_dim().unwrap_or(0);
            return Err(infr_server::ParamError {
                param: "dimensions",
                message: format!("dimensions must be between 1 and {max}, got {dim}"),
            }
            .into());
        }
    }
    Ok(())
}

fn tokenize_embedding_inputs(
    be: &dyn GenBackend,
    inputs: &[infr_server::EmbeddingInput],
) -> anyhow::Result<Vec<Vec<u32>>> {
    if inputs.is_empty() {
        return Err(infr_server::ParamError {
            param: "input",
            message: "input must not be empty".into(),
        }
        .into());
    }
    let renderer = be.renderer();
    let vocab = be.vocab_size();
    let mut sequences = Vec::with_capacity(inputs.len());
    for item in inputs {
        let ids = match item {
            infr_server::EmbeddingInput::Text(text) => {
                let ids = renderer.encode_for_embedding(text)?;
                if ids.is_empty() {
                    return Err(infr_server::ParamError {
                        param: "input",
                        message: "input produced no tokens".into(),
                    }
                    .into());
                }
                ids
            }
            infr_server::EmbeddingInput::Tokens(ids) => {
                if ids.is_empty() {
                    return Err(infr_server::ParamError {
                        param: "input",
                        message: "input token array must not be empty".into(),
                    }
                    .into());
                }
                if vocab > 0
                    && let Some(&bad) = ids.iter().find(|&&id| (id as usize) >= vocab)
                {
                    return Err(infr_server::ParamError {
                        param: "input",
                        message: format!("token id {bad} is out of vocabulary range (0..{vocab})"),
                    }
                    .into());
                }
                ids.clone()
            }
        };
        sequences.push(ids);
    }
    Ok(sequences)
}

fn check_embedding_sequences_fit(
    be: &dyn GenBackend,
    sequences: &[Vec<u32>],
) -> anyhow::Result<()> {
    let Some(max) = be.max_prompt_tokens() else {
        return Ok(());
    };
    for seq in sequences {
        if seq.len() > max {
            return Err(infr_server::ContextLengthExceeded::prompt_too_long(
                "input",
                max,
                seq.len(),
            )
            .into());
        }
    }
    Ok(())
}

pub(super) fn prepare_embeddings_for_server(
    be: &dyn GenBackend,
    inputs: &[infr_server::EmbeddingInput],
    dimensions: Option<usize>,
) -> anyhow::Result<infr_server::PreparedRequest> {
    validate_embedding_support_and_dims(be, dimensions)?;
    let sequences = tokenize_embedding_inputs(be, inputs)?;
    check_embedding_sequences_fit(be, &sequences)?;
    let total_tokens: usize = sequences.iter().map(Vec::len).sum();
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    // Keep `context_length` as `None` because per-sequence limits were just checked above;
    // setting `Some(max)` here would cause `admit` to reject multi-input batches whose combined
    // token sum exceeds a single sequence's window even when every sequence fits.
    Ok(infr_server::PreparedRequest::new(
        saturate(total_tokens),
        None,
        PreparedEmbeddings { sequences },
    ))
}

fn map_embed_error(e: anyhow::Error) -> anyhow::Error {
    if let Some(mapped) = reply::context_length_exceeded(&e, "input", false) {
        return mapped;
    }
    if let Some(u) = e.downcast_ref::<infr_llama::EmbeddingsUnsupported>() {
        return infr_server::ParamError {
            param: "model",
            message: u.to_string(),
        }
        .into();
    }
    e
}

pub(super) fn run_embeddings(
    be: &dyn GenBackend,
    prepared: Option<PreparedEmbeddings>,
    inputs: &[infr_server::EmbeddingInput],
    dimensions: Option<usize>,
    params: &infr_server::GenParams,
    cancel: &Arc<AtomicBool>,
) -> anyhow::Result<infr_server::EmbeddingOutcome> {
    be.weights().check()?;
    validate_embedding_support_and_dims(be, dimensions)?;
    let sequences = match prepared {
        Some(p) => p.sequences,
        None => {
            let sequences = tokenize_embedding_inputs(be, inputs)?;
            check_embedding_sequences_fit(be, &sequences)?;
            sequences
        }
    };
    let req = be
        .request_ctx(Default::default())
        .with_tenant(params.tenant)
        .with_session(params.session)
        .with_cancel(cancel.clone());
    let mut vectors = Vec::with_capacity(sequences.len());
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    for (index, tokens) in sequences.iter().enumerate() {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(infr_core::error::RequestCancelled.into());
        }
        let (mut vector, cached) = be
            .embed_ids_with_stats(tokens, &req)
            .map_err(map_embed_error)?;
        if let Some(dim) = dimensions {
            infr_llama::truncate_and_l2_normalize(&mut vector, dim).map_err(|err| {
                infr_server::ParamError {
                    param: "dimensions",
                    message: err.to_string(),
                }
            })?;
        }
        prompt_tokens += tokens.len();
        cached_tokens += cached;
        vectors.push(infr_server::EmbeddingVector { index, vector });
    }
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    Ok(infr_server::EmbeddingOutcome {
        vectors,
        prompt_tokens: saturate(prompt_tokens),
        cached_tokens: saturate(cached_tokens),
    })
}
