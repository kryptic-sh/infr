# `/v1/embeddings` refuses an input that just fills the context

2027-01-02.

An embedding generates nothing, and the model's own embedding forward takes a
prompt as long as the context, which `infr bench -p` does.
`check_embedding_sequences_fit` still holds an input to
`ChatModel::max_prompt_tokens`, the generation limit, which keeps one token back
for the reply: a 512-token input on a 512-token encoder answers `400`.

**Open:** give the embeddings route a limit of its own (the context), on every
backend, with the warm-up's cap and its test to match. It changes what the route
accepts and what its error says, so it needs a changelog entry.
