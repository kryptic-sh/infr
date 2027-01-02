# `/v1/embeddings` refuses an input that just fills the context

2027-01-02.

An embedding generates nothing, and an encoder's forward takes a prompt as long
as its context, which `infr bench -p` does. Two limits still keep a token back
for a reply. `check_embedding_sequences_fit` holds every input to
`ChatModel::max_prompt_tokens`, the generation limit, so a 512-token input on a
512-token encoder answers `400`. A generative model that serves embeddings
(Qwen3-Embedding) is not `is_embedding_only()`, so the runner's `reply_room`
refuses a full context for it too.

**Open:** give the embeddings route a limit of its own (the context), on every
backend, with the warm-up's cap and its test to match, and let an embedding of a
generative model fill the context. It changes what the route accepts and what
its error says, so it needs a changelog entry.
