# Join a message's text parts with a newline

2026-12-21, decided by the owner 2027-01-02.

`flatten_content` joins them directly
(`chat_request_array_content_deserializes_and_flattens` pins it), so the words
of two parts run together. llama.cpp joins with a newline; Hugging Face hands
the parts to the template.

**Decided:** join with a newline, and state the rule in `docs/server.md`.
