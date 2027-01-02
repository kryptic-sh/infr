# Refuse the malformed GGUF metadata that llama.cpp refuses

2026-12-09, decided by the owner 2027-01-02.

To build, each with a test:

- **Arrays of arrays, empty keys, and keys with a NUL** are accepted today;
  `gguf.cpp` refuses them. Refuse them.
- **A `split.count` that is not an integer** sends `Gguf::open` down the
  single-file path; llama.cpp throws. Refuse it.

Kept: invalid UTF-8 in a metadata string refuses the file
(`Reader::read_gguf_str`), though `gguf.cpp` accepts it, until a real file fails
because of it.
