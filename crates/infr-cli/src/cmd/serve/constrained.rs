//! The reply to a `response_format` request, as it goes out: content or calls.

/// Routes a `response_format` reply: content as it arrives, or — when the grammar let the model
/// call tools and it did — calls, parsed once the reply ends. The grammar admits exactly those two
/// shapes, so the first non-blank text decides which one this is.
///
/// A reply whose markers are its protocol goes through its [`infr_chat::ChatStream`] and no marker
/// reaches content: harmony's and Cohere2MoE's, when the request offered callable tools (with none,
/// either one's `response_format` reply is bare JSON, its block opener primed in the prompt, and
/// is read here as content like any other). Every other reply is plain text, or plain JSON beside a
/// marked call block: that is read here, deliberately not through `ChatStream`, whose reasoning
/// markers and bare-JSON call detection would misread a JSON answer that contains the text
/// `<think>`, or happens to be shaped like a call.
pub(super) struct ConstrainedReply {
    /// Reads a reply whose markers are its protocol, with whether it has made a call yet.
    marked: Option<(infr_chat::ChatStream, bool)>,
    /// `None` until the reply's first non-blank text decides; then whether it is calls. Decided
    /// from the start when the grammar has no call branch.
    calls: Option<bool>,
    /// Text not yet sent: everything so far while undecided, the whole reply for calls.
    held: String,
    /// The declared tools the call block is parsed against (empty when the grammar has no call
    /// branch, and then never consulted).
    tools: infr_chat::ToolSchemas,
    /// How the model writes the calls.
    format: infr_chat::OutputFormat,
    /// Send one call at most.
    single_call: bool,
}

impl ConstrainedReply {
    pub(super) fn new(
        tools: Option<infr_chat::ToolSchemas>,
        format: infr_chat::OutputFormat,
    ) -> Self {
        let marked = tools.clone().filter(|_| {
            matches!(
                format,
                infr_chat::OutputFormat::Harmony | infr_chat::OutputFormat::Cohere2Moe
            )
        });
        Self {
            marked: marked.map(|tools| {
                let mut stream = infr_chat::ChatStream::new(Some(tools.clone()), false, format)
                    .header_names(&tools);
                // A grammar writes a call whole: none written is a reply cut short.
                stream.cut_short();
                (stream, false)
            }),
            format,
            calls: tools.is_none().then_some(false),
            held: String::new(),
            tools: tools.unwrap_or_default(),
            single_call: false,
        }
    }

    /// Send one call at most. Enforced here for the replies this reads itself; the marked path
    /// takes what its grammar allowed, which the request already limited to one call.
    pub(super) fn single_call(mut self, single: bool) -> Self {
        self.single_call = single;
        self
    }

    pub(super) fn push(&mut self, text: &str, on_delta: &mut dyn FnMut(infr_chat::Delta)) {
        if text.is_empty() {
            return;
        }
        if let Some((stream, called)) = &mut self.marked {
            stream.push(text, &mut |d| {
                *called |= matches!(d, infr_chat::Delta::ToolCall { .. });
                on_delta(d);
            });
            return;
        }
        if self.calls == Some(false) {
            on_delta(infr_chat::Delta::Content(text.to_string()));
            return;
        }
        self.held.push_str(text);
        if self.calls.is_some() {
            return;
        }
        let head = self.held.trim_start();
        let open = self.format.call_opener();
        if head.starts_with(open) {
            self.calls = Some(true);
        } else if !open.starts_with(head) {
            self.calls = Some(false);
            on_delta(infr_chat::Delta::Content(std::mem::take(&mut self.held)));
        }
    }

    /// Send what is held. Returns whether tool calls were sent. A call block that does not parse
    /// (cut off by `max_tokens`) is sent as content, as an unforced reply's would be.
    pub(super) fn finish(mut self, on_delta: &mut dyn FnMut(infr_chat::Delta)) -> bool {
        if let Some((stream, called)) = &mut self.marked {
            stream.finish(&mut |d| {
                *called |= matches!(d, infr_chat::Delta::ToolCall { .. });
                on_delta(d);
            });
            return *called;
        }
        if self.held.is_empty() {
            return false;
        }
        if self.calls == Some(true) {
            let (rest, calls) = if self.single_call {
                self.format.parse_first_call(&self.held, &self.tools)
            } else {
                self.format.parse_calls(&self.held, &self.tools)
            };
            if !calls.is_empty() {
                if !rest.trim().is_empty() {
                    on_delta(infr_chat::Delta::Content(rest));
                }
                for call in calls {
                    on_delta(infr_chat::Delta::ToolCall {
                        name: call.name,
                        arguments: serde_json::to_string(&call.arguments)
                            .expect("serde_json::Value always serializes"),
                    });
                }
                return true;
            }
        }
        let held = infr_chat::strip_markers(&self.held).into_owned();
        on_delta(infr_chat::Delta::Content(held));
        false
    }
}
