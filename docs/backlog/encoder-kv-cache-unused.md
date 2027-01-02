# Every encoder slot holds a KV cache it never reads

2027-01-02.

**Tag:** memory · embeddings · serve

A bidirectional encoder runs each input in one pass (`embed_non_causal`) and
reuses nothing, yet `init_session` allocates it a KV cache of the session's
context like any decoder's, and `ParallelSeam` forks one more per `--parallel`
slot. The memory is taken from what weights and other models could use, and it
can clamp the context or refuse a start for a cache nothing reads.

What it would take: size the KV buffers of a `non_causal` model to nothing (or a
placeholder, as `kv_row_elems` does for recurrent layers), price them so in the
context fit and the fork check, and keep the context limit on the input length.
Causal `llama-embed` does use its cache and stays as it is.
