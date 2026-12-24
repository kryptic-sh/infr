# Tolerance rows are keyed by file name

2026-11-23.

Waiting on the owner.

`tolerance::table::TABLE` finds a model's rows by GGUF file name, so another
quantizer's file of the same name is scored against rows measured on a different
file. `gate::check_file` only compares float against quantized weights.

Which identity:

- **The hub's LFS sha256:** exact. Free for a cached blob; a plain path costs a
  hash of the whole file.
- **A digest of the tensor directory** (names, formats, shapes, sizes): cheap,
  tells quantizers apart, misses a file with the same layout and other values.

On a mismatch: **refuse**, or **score and mark** the verdict "of another file".

Needed either way: the identities of the files the existing rows were measured
on, which were not recorded.

Recommendation (not an answer): sha256, score and mark; a user's own file still
gets a figure, and the report says what it is worth.
