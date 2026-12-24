# Text parts of a message are joined with nothing between them

2026-12-21.

Waiting on the owner.

`flatten_content` joins them directly
(`chat_request_array_content_deserializes_and_flattens` pins it). llama.cpp
joins with a newline; Hugging Face hands the parts to the template.

- **Join with a newline.**
- **Keep it** and state the rule in `docs/server.md`.

Recommendation (not an answer): the newline; words from two parts no longer run
together.
