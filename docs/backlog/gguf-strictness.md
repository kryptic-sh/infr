# How strict the GGUF reader should be

2026-12-09.

Waiting on the owner.

1. **Invalid UTF-8 in a metadata string** refuses the file
   (`Reader::read_gguf_str`); `gguf.cpp` accepts it. Keep refusing, or decode
   lossily outside the architecture and tensor names.
2. **Arrays of arrays, empty keys, keys with a NUL** are accepted; `gguf.cpp`
   refuses them. Refuse, or keep.
3. **A `split.count` that is not an integer** sends `Gguf::open` down the
   single-file path; llama.cpp throws. Refuse, or keep.

Recommendation (not an answer): follow `gguf.cpp` on 2 and 3; keep refusing on 1
until a real file fails.
