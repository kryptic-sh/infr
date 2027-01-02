# Two reference cache tests leave a folder in `/tmp` on every run

2027-01-02.

`an_entry_whose_rows_do_not_fit_is_a_miss` and its verify-mode twin in
`crates/infr-llama/src/tolerance/oracle/tests.rs` make
`infr-refcache-unfit-entry-<pid>` and `infr-refcache-unfit-verify-<pid>` through
`tmp_root` and never remove them. The name holds the process id, so nothing
reuses them: 174 had piled up on one machine in three days. Small (a few KiB
each), but they use up inodes where `/tmp` is in memory.

Have `tmp_root` return a guard that removes the folder when dropped, so that a
failing test cleans up too, and drop the by-hand removals in the other tests.
