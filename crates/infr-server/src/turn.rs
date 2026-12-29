//! One chat turn gathered whole, for the chat-shaped routes' replies that are not streamed: the
//! generation under its deadline, what it produced in order, why it ended, and its count.

use infr_chat::TokenLogprob;

use crate::{chat::ChatPrompt, *};

/// One stretch of a reply.
pub enum Part {
    Reasoning(String),
    Text(String),
    ToolCall { name: String, arguments: String },
    CustomToolCall { name: String, input: String },
}

/// A whole reply.
pub struct Turn {
    /// The reply in the order it was generated, with neighbouring text of one kind joined.
    pub parts: Vec<Part>,
    pub logprobs: Vec<TokenLogprob>,
    pub outcome: ChatOutcome,
    /// What the client is told, which is not always the generator's own reason.
    pub finish: Finish,
}

/// Generate the reply to `prompt` once a slot is free. A failure is already counted and logged,
/// and is the caller's to word; a reply is counted and logged here. `input` names the request
/// field the prompt came from, which an over-long prompt's error names.
pub async fn run_turn(
    entry: &ModelEntry,
    prepared: Option<PreparedRequest>,
    prompt: ChatPrompt,
    params: GenParams,
    ctx: &ReqCtx,
    input: &'static str,
) -> Result<Turn, Failure> {
    let count_blk = ctx.count.clone();
    let ran = run_unary(entry, ctx, input, move |engine, cancel| {
        let mut parts: Vec<Part> = Vec::new();
        let mut logprobs: Vec<TokenLogprob> = Vec::new();
        // Per-request tally: plain locals, folded into the shared counters once at the end.
        let mut tally = ReqTally::new();

        let outcome = generate(
            engine,
            prepared,
            &prompt.messages,
            prompt.tools.as_ref(),
            prompt.tool_choice.as_ref(),
            &params,
            cancel,
            &mut |delta| {
                tally.mark_first_delta();
                match delta {
                    Delta::Reasoning(t) => {
                        tally.on_text_delta_for(&count_blk);
                        match parts.last_mut() {
                            Some(Part::Reasoning(open)) => open.push_str(&t),
                            _ => parts.push(Part::Reasoning(t)),
                        }
                    }
                    Delta::Content(t) => {
                        tally.on_text_delta_for(&count_blk);
                        match parts.last_mut() {
                            Some(Part::Text(open)) => open.push_str(&t),
                            _ => parts.push(Part::Text(t)),
                        }
                    }
                    Delta::ToolCall { name, arguments } => {
                        parts.push(Part::ToolCall { name, arguments });
                    }
                    Delta::CustomToolCall { name, input } => {
                        parts.push(Part::CustomToolCall { name, input });
                    }
                    Delta::Logprob(t) => logprobs.push(t),
                }
            },
        )?;

        Ok((parts, logprobs, outcome, tally))
    })
    .await;
    let ((mut parts, logprobs, outcome, tally), deadline_hit) = ran?;
    parts.retain(|p| !matches!(p, Part::Reasoning(t) | Part::Text(t) if t.is_empty()));
    // A deadline hit is a TRUNCATION, not a failure: the client keeps the partial reply (a 500
    // would throw away work it can use) and the reply says it ran out of budget.
    //
    // It has to be decided here because the generator cannot know. From inside the decode loop,
    // the latch we set is indistinguishable from any other abort, so it reports a clean
    // `Finish::Stop` — and "stop" tells the client the model finished its thought, which would be
    // a lie. Only the handler that armed the deadline knows it fired.
    //
    // A tool call still wins, as it does for every other reason: the call was emitted whole, and a
    // client that gets it can act on it.
    let finish = if parts
        .iter()
        .any(|p| matches!(p, Part::ToolCall { .. } | Part::CustomToolCall { .. }))
    {
        Finish::ToolCalls
    } else if deadline_hit {
        outcome.finish.after_deadline()
    } else {
        outcome.finish
    };
    // Fold the request's tallies in ONCE, here, and log its completion line.
    ctx.settle(&tally, outcome, finish);
    Ok(Turn {
        parts,
        logprobs,
        outcome,
        finish,
    })
}
