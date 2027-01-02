# Know a tolerance row's model by its sha256

2026-11-23, decided by the owner 2027-01-02.

`tolerance::table::TABLE` finds a model's rows by GGUF file name, so another
quantizer's file of the same name is scored against rows measured on a different
file. `gate::check_file` only compares float against quantized weights.

**Decided:** the identity is the file's sha256. Another file of the same name
still gets its score, and the verdict is marked "of another file".

To do:

- Record the identities of the files the existing rows were measured on; they
  were not recorded, so each has to be read from the file in use and checked
  against the hub's LFS sha256.
- For a cached blob the sha256 is its name, which is free; a plain path costs a
  hash of the whole file, to be kept with the file's size and time.
