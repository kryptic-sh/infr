//! `POST /v1/responses` streamed: a reply as OpenAI Responses SSE events. It opens with
//! `response.created` and `response.in_progress` before the request has its slot, repeating
//! `response.in_progress` on keep-alive intervals while waiting or quiet (required by Codex).
//! Every event carries a strictly monotonic `sequence_number`.

use std::{
    collections::HashSet,
    convert::Infallible,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::response::{Response, sse::Event};
use infr_chat::Delta;
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc::UnboundedSender, watch};

use super::{
    INPUT_FIELD, reasoning,
    reply::{
        OutputContent, OutputItem, ResponseReply, ResponseUsage, custom_input_from_arguments,
        finish_status,
    },
};
use crate::{
    Failure, FailureKind, Finish, GenParams, ModelEntry, PreparedRequest, ReqCtx, ReqTally,
    StreamJob, Wire, chat::ChatPrompt, error, generate, oai::tool_call_id,
    run_streamed_early_channel,
};

/// Build an SSE [`Event`] for `kind` with `sequence_number` and `fields` merged into `data`.
fn event(kind: &'static str, seq: u64, fields: Value) -> Event {
    let mut data = Map::from_iter([
        ("type".to_owned(), Value::from(kind)),
        ("sequence_number".to_owned(), Value::from(seq)),
    ]);
    if let Value::Object(fields) = fields {
        data.extend(fields);
    }
    Event::default()
        .event(kind)
        .json_data(data)
        .expect("a JSON value always serializes")
}

/// Map a [`FailureKind`] to a Responses API `ResponseError.code`.
fn failed_code(kind: &FailureKind) -> &'static str {
    match kind {
        FailureKind::ContextLength(_) => "context_length_exceeded",
        FailureKind::InvalidParam(_)
        | FailureKind::InvalidBody(_)
        | FailureKind::BodyTooLarge(_)
        | FailureKind::UnsupportedMediaType(_)
        | FailureKind::HostRefused(_) => "invalid_request_error",
        FailureKind::Unauthorized => "invalid_api_key",
        FailureKind::ModelNotFound(_) => "model_not_found",
        FailureKind::Timeout(_)
        | FailureKind::ModelLoadFailed(_)
        | FailureKind::ShuttingDown
        | FailureKind::Internal(_) => "server_error",
    }
}

struct SeqInner {
    seq: u64,
    last_sent: tokio::time::Instant,
    tx: Option<UnboundedSender<Result<Event, Infallible>>>,
    closed: bool,
}

/// Serialises event emission and `sequence_number` assignment across opening frames, keep-alives,
/// generation deltas, and terminal events so wire order always matches `sequence_number`.
struct SeqTx {
    inner: Mutex<SeqInner>,
    stop: watch::Sender<bool>,
    skeleton: ResponseReply,
}

impl SeqTx {
    fn new(
        tx: UnboundedSender<Result<Event, Infallible>>,
        stop: watch::Sender<bool>,
        skeleton: ResponseReply,
    ) -> Self {
        Self {
            inner: Mutex::new(SeqInner {
                seq: 0,
                last_sent: tokio::time::Instant::now(),
                tx: Some(tx),
                closed: false,
            }),
            stop,
            skeleton,
        }
    }

    fn emit(&self, kind: &'static str, fields: Value, cancel: Option<&AtomicBool>) {
        let mut inner = self.inner.lock().expect("seq lock poisoned");
        if inner.closed {
            return;
        }
        let seq = inner.seq;
        inner.seq += 1;
        inner.last_sent = tokio::time::Instant::now();
        let ev = event(kind, seq, fields);
        if let Some(tx) = &inner.tx
            && tx.send(Ok(ev)).is_err()
            && let Some(cancel) = cancel
        {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    fn emit_in_progress(&self, kind: &'static str) {
        self.emit(kind, json!({ "response": self.skeleton }), None);
    }

    fn emit_if_due(&self, interval: Duration) {
        let mut inner = self.inner.lock().expect("seq lock poisoned");
        if inner.closed || inner.last_sent.elapsed() < interval {
            return;
        }
        let seq = inner.seq;
        inner.seq += 1;
        inner.last_sent = tokio::time::Instant::now();
        let ev = event(
            "response.in_progress",
            seq,
            json!({ "response": self.skeleton }),
        );
        if let Some(tx) = &inner.tx {
            let _ = tx.send(Ok(ev));
        }
    }

    fn finish(&self, kind: &'static str, reply: &ResponseReply) {
        let mut inner = self.inner.lock().expect("seq lock poisoned");
        if inner.closed {
            return;
        }
        inner.closed = true;
        let seq = inner.seq;
        inner.seq += 1;
        let tx = inner.tx.take();
        drop(inner);
        let _ = self.stop.send(true);
        if let Some(tx) = tx {
            let _ = tx.send(Ok(event(kind, seq, json!({ "response": reply }))));
        }
    }

    fn fail_event(&self, failure: &Failure) -> Event {
        let mut inner = self.inner.lock().expect("seq lock poisoned");
        let seq = inner.seq;
        inner.seq += 1;
        inner.closed = true;
        inner.tx = None;
        drop(inner);
        let _ = self.stop.send(true);
        let mut reply = self.skeleton.clone();
        reply.status = "failed";
        reply.error = Some(json!({
            "code": failed_code(&failure.kind),
            "message": error::message(&failure.kind),
        }));
        event("response.failed", seq, json!({ "response": reply }))
    }

    fn close(&self) {
        let mut inner = self.inner.lock().expect("seq lock poisoned");
        inner.closed = true;
        inner.tx = None;
        drop(inner);
        let _ = self.stop.send(true);
    }
}

/// Ensures the keep-alive loop stops even if the blocking job exits early or unwinds.
struct CloseOnDrop(Arc<SeqTx>);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Periodically sends `response.in_progress` while the stream is quiet (queued or prefilling).
async fn keepalive_loop(
    seq: Arc<SeqTx>,
    client: UnboundedSender<Result<Event, Infallible>>,
    mut stop: watch::Receiver<bool>,
    interval: Duration,
) {
    loop {
        let wait = {
            let inner = seq.inner.lock().expect("seq lock poisoned");
            if inner.closed {
                return;
            }
            let elapsed = inner.last_sent.elapsed();
            if elapsed >= interval {
                drop(inner);
                seq.emit_if_due(interval);
                interval
            } else {
                interval - elapsed
            }
        };
        tokio::select! {
            biased;
            () = client.closed() => return,
            _ = stop.wait_for(|&stopped| stopped) => return,
            () = tokio::time::sleep(wait) => {}
        }
    }
}

/// Reply of an admitted `/v1/responses` request as an SSE stream.
pub(super) fn reply(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    prompt: ChatPrompt,
    params: GenParams,
    ctx: ReqCtx,
    parallel_tool_calls: bool,
) -> Response {
    let skeleton = ResponseReply {
        id: ctx.cid.clone(),
        object: "response",
        created_at: ctx.created,
        status: "in_progress",
        error: None,
        incomplete_details: None,
        model: ctx.model_id.clone(),
        output: Vec::new(),
        parallel_tool_calls,
        store: false,
        usage: None,
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let (stop_tx, stop_rx) = watch::channel(false);
    let seq = Arc::new(SeqTx::new(tx.clone(), stop_tx, skeleton));
    seq.emit_in_progress("response.created");
    seq.emit_in_progress("response.in_progress");

    if let Some(interval) = ctx.keep_alive {
        tokio::spawn(keepalive_loop(seq.clone(), tx.clone(), stop_rx, interval));
    }

    let seq_fail = seq.clone();
    let wire = Wire::caller_keepalive(Arc::new(move |failure| seq_fail.fail_event(failure)));
    let own = ctx.clone();
    run_streamed_early_channel(entry, &ctx, wire, tx, rx, move |job| {
        let _close = CloseOnDrop(seq.clone());
        run(job, &own, &seq, prepared, &prompt, &params);
    })
}

/// Generate into `seq`, emitting Responses item/part/delta/done events and a terminal response.
fn run(
    mut job: StreamJob,
    ctx: &ReqCtx,
    seq: &SeqTx,
    prepared: Option<PreparedRequest>,
    prompt: &ChatPrompt,
    params: &GenParams,
) {
    let Some(engine) = job.engine.clone() else {
        job.done.fail("no engine loaded");
        return;
    };
    let mut items = Items::new(
        &ctx.cid,
        params.custom_tools.iter().map(|t| t.name.clone()).collect(),
    );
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
                tally.on_text_delta_for(&ctx.count);
            }
            items.push(delta, &mut |kind, fields| {
                seq.emit(kind, fields, Some(&job.cancel));
            });
        },
    );
    let outcome = match res {
        Ok(outcome) => outcome,
        Err(e) => return job.fail(&e, INPUT_FIELD),
    };
    let claimed = job.finish(outcome.finish);
    let finish = if items.calls > 0 {
        Finish::ToolCalls
    } else {
        claimed
    };
    let (status, incomplete_details) = finish_status(finish);
    items.close(status, &mut |kind, fields| {
        seq.emit(kind, fields, Some(&job.cancel));
    });
    job.settle(ctx, &tally, outcome, finish);

    let mut final_reply = seq.skeleton.clone();
    final_reply.status = status;
    final_reply.incomplete_details = incomplete_details;
    final_reply.output = items.output;
    final_reply.usage = Some(ResponseUsage::from_outcome(&outcome));

    let terminal = if status == "incomplete" {
        "response.incomplete"
    } else {
        "response.completed"
    };
    seq.finish(terminal, &final_reply);
    job.done.settled();
}

enum OpenItem {
    Reasoning { id: String, text: String },
    Message { id: String, text: String },
}

/// Tracks open and completed `output` items during a streamed Responses turn.
struct Items<'a> {
    cid: &'a str,
    tail: &'a str,
    custom_tools: HashSet<String>,
    open: Option<OpenItem>,
    output: Vec<OutputItem>,
    calls: usize,
}

impl<'a> Items<'a> {
    fn new(cid: &'a str, custom_tools: HashSet<String>) -> Self {
        Self {
            cid,
            tail: cid.strip_prefix("resp_").unwrap_or(cid),
            custom_tools,
            open: None,
            output: Vec::new(),
            calls: 0,
        }
    }

    fn push(&mut self, delta: Delta, emit: &mut dyn FnMut(&'static str, Value)) {
        match delta {
            Delta::Reasoning(piece) => self.push_reasoning(piece, emit),
            Delta::Content(piece) => self.push_content(piece, emit),
            Delta::ToolCall { name, arguments } => {
                if self.custom_tools.contains(&name) {
                    let input = custom_input_from_arguments(&arguments);
                    self.push_custom_call(name, input, emit);
                } else {
                    self.push_call(name, arguments, emit);
                }
            }
            Delta::CustomToolCall { name, input } => self.push_custom_call(name, input, emit),
            Delta::Logprob(_) => {}
        }
    }

    fn push_reasoning(&mut self, piece: String, emit: &mut dyn FnMut(&'static str, Value)) {
        if !matches!(self.open, Some(OpenItem::Reasoning { .. })) {
            self.close("completed", emit);
        }
        if piece.is_empty() {
            return;
        }
        let output_index = self.output.len();
        let id = match &mut self.open {
            Some(OpenItem::Reasoning { id, .. }) => id.clone(),
            _ => {
                let id = format!("rs_{}_{output_index}", self.tail);
                let item = OutputItem::Reasoning {
                    id: id.clone(),
                    status: "in_progress",
                    summary: Vec::new(),
                    encrypted_content: None,
                };
                emit(
                    "response.output_item.added",
                    json!({ "output_index": output_index, "item": item }),
                );
                self.open = Some(OpenItem::Reasoning {
                    id: id.clone(),
                    text: String::new(),
                });
                id
            }
        };
        if let Some(OpenItem::Reasoning { text, .. }) = &mut self.open {
            text.push_str(&piece);
        }
        emit(
            "response.reasoning_text.delta",
            json!({
                "item_id": id,
                "output_index": output_index,
                "content_index": 0,
                "delta": piece,
            }),
        );
    }

    fn push_content(&mut self, piece: String, emit: &mut dyn FnMut(&'static str, Value)) {
        if !matches!(self.open, Some(OpenItem::Message { .. })) {
            self.close("completed", emit);
        }
        if piece.is_empty() {
            return;
        }
        let output_index = self.output.len();
        let id = match &mut self.open {
            Some(OpenItem::Message { id, .. }) => id.clone(),
            _ => {
                let id = format!("msg_{}_{output_index}", self.tail);
                let item = OutputItem::Message {
                    id: id.clone(),
                    status: "in_progress",
                    role: "assistant",
                    content: Vec::new(),
                };
                emit(
                    "response.output_item.added",
                    json!({ "output_index": output_index, "item": item }),
                );
                emit(
                    "response.content_part.added",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": OutputContent::OutputText {
                            text: String::new(),
                            annotations: Vec::new(),
                        },
                    }),
                );
                self.open = Some(OpenItem::Message {
                    id: id.clone(),
                    text: String::new(),
                });
                id
            }
        };
        if let Some(OpenItem::Message { text, .. }) = &mut self.open {
            text.push_str(&piece);
        }
        emit(
            "response.output_text.delta",
            json!({
                "item_id": id,
                "output_index": output_index,
                "content_index": 0,
                "delta": piece,
            }),
        );
    }

    fn push_call(
        &mut self,
        name: String,
        arguments: String,
        emit: &mut dyn FnMut(&'static str, Value),
    ) {
        self.emit_call(
            "fc",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "arguments",
            arguments,
            emit,
            |id, status, call_id, payload| OutputItem::FunctionCall {
                id: id.to_owned(),
                status,
                call_id,
                name: name.clone(),
                arguments: payload,
            },
        );
    }

    fn push_custom_call(
        &mut self,
        name: String,
        input: String,
        emit: &mut dyn FnMut(&'static str, Value),
    ) {
        self.emit_call(
            "ctc",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "input",
            input,
            emit,
            |id, status, call_id, payload| OutputItem::CustomToolCall {
                id: id.to_owned(),
                status,
                call_id,
                name: name.clone(),
                input: payload,
            },
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing the 4-event lifecycle for function and custom tool calls"
    )]
    fn emit_call(
        &mut self,
        id_prefix: &str,
        delta_event: &'static str,
        done_event: &'static str,
        done_key: &'static str,
        payload: String,
        emit: &mut dyn FnMut(&'static str, Value),
        build: impl Fn(&str, &'static str, String, String) -> OutputItem,
    ) {
        self.close("completed", emit);
        let output_index = self.output.len();
        let id = format!("{id_prefix}_{}_{output_index}", self.tail);
        let call_id = tool_call_id(self.cid, self.calls);
        self.calls += 1;

        let added = build(&id, "in_progress", call_id.clone(), String::new());
        emit(
            "response.output_item.added",
            json!({ "output_index": output_index, "item": added }),
        );
        emit(
            delta_event,
            json!({
                "item_id": id,
                "output_index": output_index,
                "delta": payload,
            }),
        );
        emit(
            done_event,
            json!({
                "item_id": id,
                "output_index": output_index,
                done_key: payload,
            }),
        );
        let done = build(&id, "completed", call_id, payload);
        emit(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": done }),
        );
        self.output.push(done);
    }

    fn close(&mut self, status: &'static str, emit: &mut dyn FnMut(&'static str, Value)) {
        let Some(open) = self.open.take() else {
            return;
        };
        let output_index = self.output.len();
        match open {
            OpenItem::Reasoning { id, text } => {
                emit(
                    "response.reasoning_text.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let item = OutputItem::Reasoning {
                    id,
                    status,
                    summary: Vec::new(),
                    encrypted_content: Some(reasoning::encode(&text)),
                };
                emit(
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": item }),
                );
                self.output.push(item);
            }
            OpenItem::Message { id, text } => {
                emit(
                    "response.output_text.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let part = OutputContent::OutputText {
                    text,
                    annotations: Vec::new(),
                };
                emit(
                    "response.content_part.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                );
                let item = OutputItem::Message {
                    id,
                    status,
                    role: "assistant",
                    content: vec![part],
                };
                emit(
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": item }),
                );
                self.output.push(item);
            }
        }
    }
}
