//! `POST /v1/messages` streamed: a reply as this API's events. It opens with `message_start`
//! before the request has its slot. Each content block is then opened, filled and closed before
//! the next, and `message_delta` and `message_stop` end it, or an `error` event where it failed.
//! A client that joins the events holds the message the unstreamed reply would be.

use axum::response::{Response, sse::Event};
use infr_chat::Delta;
use serde_json::{Map, Value, json};

use super::{
    error,
    reply::{Block, MessageReply, Usage, input_of, stop_reason},
};
use crate::{
    Finish, GenParams, ModelEntry, PreparedRequest, ReqCtx, ReqTally, StreamJob, Wire,
    chat::ChatPrompt,
    generate,
    oai::{CHAT_INPUT, tool_call_id},
    run_streamed_early,
};

/// The stream ends with `message_stop` or `error`, so nothing follows either.
const WIRE: Wire = Wire::with_ping(error::event, || event("ping", json!({})));

/// The event `kind`, whose data is `fields` under that `type`.
fn event(kind: &'static str, fields: Value) -> Event {
    let mut data = Map::from_iter([("type".to_owned(), Value::from(kind))]);
    if let Value::Object(fields) = fields {
        data.extend(fields);
    }
    Event::default()
        .event(kind)
        .json_data(data)
        .expect("a JSON value always serializes")
}

/// The reply of an admitted request as a stream of events.
pub(super) fn reply(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    prompt_tokens: Option<u32>,
    prompt: ChatPrompt,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    // As Anthropic does: the input count comes first, and `message_delta`'s counts replace it.
    // How much of the prompt the cache holds is not known before the end, so it is all input here.
    let message = MessageReply {
        id: ctx.cid.clone(),
        kind: "message",
        role: "assistant",
        model: ctx.model_id.clone(),
        content: Vec::new(),
        stop_reason: None,
        stop_sequence: None,
        usage: Usage {
            input_tokens: prompt_tokens.unwrap_or(0),
            ..Usage::default()
        },
    };
    let start = event("message_start", json!({ "message": message }));
    // The job's own copy: it runs on the blocking thread, past this borrow of `ctx`.
    let own = ctx.clone();
    run_streamed_early(entry, &ctx, WIRE, start, move |job| {
        run(job, &own, prepared, &prompt, &params);
    })
}

/// Generate into `job`'s stream, from the first block to the event that ends it.
fn run(
    mut job: StreamJob,
    ctx: &ReqCtx,
    prepared: Option<PreparedRequest>,
    prompt: &ChatPrompt,
    params: &GenParams,
) {
    let Some(engine) = job.engine.clone() else {
        job.done.fail("no engine loaded");
        return;
    };
    let mut blocks = Blocks::new(&ctx.cid);
    // Per-request tally: plain locals inside the generation, folded in once below.
    let mut tally = ReqTally::new();
    let res = generate(
        &*engine,
        prepared,
        &prompt.messages,
        prompt.tools.as_ref(),
        prompt.tool_choice.as_ref(),
        params,
        &job.cancel,
        &mut |delta| {
            tally.mark_first_delta();
            if matches!(delta, Delta::Reasoning(_) | Delta::Content(_)) {
                tally.on_text_delta(&ctx.count.stats);
            }
            blocks.push(delta, &mut |ev| job.send(ev));
        },
    );
    let outcome = match res {
        Ok(outcome) => outcome,
        Err(e) => return job.fail(&e, CHAT_INPUT),
    };
    blocks.close(&mut |ev| job.send(ev));
    // As on the chat route: a deadline is a truncation, and a tool call still wins.
    let claimed = job.finish(outcome.finish);
    let finish = if blocks.calls > 0 {
        Finish::ToolCalls
    } else {
        claimed
    };
    job.settle(ctx, &tally, outcome, finish);
    let (reason, sequence) = stop_reason(finish, &params.stop);
    job.send(event(
        "message_delta",
        json!({
            "delta": {"stop_reason": reason, "stop_sequence": sequence},
            "usage": Usage::from_outcome(&outcome),
        }),
    ));
    job.send(event("message_stop", json!({})));
    job.done.settled();
}

/// The kinds of block that grow a piece at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Thinking,
    Text,
}

impl Kind {
    fn empty_block(self) -> Block {
        match self {
            Self::Thinking => Block::Thinking {
                thinking: String::new(),
                signature: "",
            },
            Self::Text => Block::Text {
                text: String::new(),
            },
        }
    }

    fn delta(self, piece: String) -> Value {
        match self {
            Self::Thinking => json!({"type": "thinking_delta", "thinking": piece}),
            Self::Text => json!({"type": "text_delta", "text": piece}),
        }
    }
}

/// The content of a reply as it is sent, divided into blocks as [`crate::turn`] divides it.
struct Blocks<'a> {
    /// The reply's id, which its tool calls' ids come from.
    cid: &'a str,
    /// The block that is open.
    open: Option<Kind>,
    /// The place in `content` of the open block, or of the next one.
    index: usize,
    /// How many tool calls have been sent.
    calls: usize,
}

impl<'a> Blocks<'a> {
    fn new(cid: &'a str) -> Self {
        Self {
            cid,
            open: None,
            index: 0,
            calls: 0,
        }
    }

    fn push(&mut self, delta: Delta, send: &mut dyn FnMut(Event)) {
        match delta {
            Delta::Reasoning(piece) => self.piece(Kind::Thinking, piece, send),
            Delta::Content(piece) => self.piece(Kind::Text, piece, send),
            Delta::ToolCall { name, arguments } => {
                self.emit_tool_use(name, input_of(arguments), send);
            }
            Delta::CustomToolCall { name, input } => {
                self.emit_tool_use(name, serde_json::json!({ "input": input }), send);
            }
            // No request of this API asks for them.
            Delta::Logprob(_) => {}
        }
    }

    fn emit_tool_use(&mut self, name: String, input: Value, send: &mut dyn FnMut(Event)) {
        self.close(send);
        let block = Block::ToolUse {
            id: tool_call_id(self.cid, self.calls),
            name,
            input: Value::Object(Map::new()),
        };
        self.calls += 1;
        self.start(&block, send);
        self.send_delta(
            json!({"type": "input_json_delta", "partial_json": input.to_string()}),
            send,
        );
        self.stop(send);
    }

    /// A piece of the block of `kind`. One without text makes no block, though one of the other
    /// kind still ends the open block.
    fn piece(&mut self, kind: Kind, piece: String, send: &mut dyn FnMut(Event)) {
        if self.open != Some(kind) {
            self.close(send);
        }
        if piece.is_empty() {
            return;
        }
        if self.open.is_none() {
            self.start(&kind.empty_block(), send);
            self.open = Some(kind);
        }
        self.send_delta(kind.delta(piece), send);
    }

    /// Close the block that is open, if one is.
    fn close(&mut self, send: &mut dyn FnMut(Event)) {
        let Some(kind) = self.open.take() else {
            return;
        };
        if kind == Kind::Thinking {
            // Empty, as in the unstreamed reply.
            self.send_delta(json!({"type": "signature_delta", "signature": ""}), send);
        }
        self.stop(send);
    }

    fn start(&self, block: &Block, send: &mut dyn FnMut(Event)) {
        send(event(
            "content_block_start",
            json!({"index": self.index, "content_block": block}),
        ));
    }

    fn send_delta(&self, delta: Value, send: &mut dyn FnMut(Event)) {
        send(event(
            "content_block_delta",
            json!({"index": self.index, "delta": delta}),
        ));
    }

    fn stop(&mut self, send: &mut dyn FnMut(Event)) {
        send(event("content_block_stop", json!({"index": self.index})));
        self.index += 1;
    }
}
