# Model files that change while in use: what the detection leaves open

2026-08-03.

**Tag:** gguf · hub

`infr_gguf::watch::WeightWatch` notices a model file that changes while it is
loaded. It stats the held descriptor, not the path, so `infr pull`'s rename into
place is not taken for a change (`a_rename_into_place_is_not_a_change`). On
Windows the handle behind each mapping leaves out write sharing, so no program
can open the file for writing while it lives. Checked on a local NTFS volume
2026-12-24: two infr processes run one model side by side, through a hard link
and through a symbolic link, and a writer is refused until the last of them
ends. Open:

- Not checked: a model on a network share, and any filesystem but NTFS.
- Replacing a model in use takes the fallback of `commit_file`
  (`crates/infr-plat/src/persist.rs`): the plain move is refused, so it renames
  and then reopens the new file for writing to flush it. A process that maps the
  new file between the two, as a second infr loading it does, makes that reopen
  fail, and `infr pull` then reports a failure although the new file is in
  place. A load that meets the writing handle is refused.
