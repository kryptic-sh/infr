# A ranged partial of the wrong length fails every rerun

2026-12-24.

Found by reading `infr-hub`, not run. `ranged::run` ends by comparing the
partial's length with the size in its plan and returns `RangedError::Fatal` on a
mismatch, and `download::fetch_ranged` keeps both files on `Fatal`. A partial
longer than its plan, or shorter with every cell marked done, therefore loads
again on the next run, passes `reconcile` (the object did not change), has no
cell to fetch for the bytes in question and fails the same way until the user
deletes `.dlr-*` and its `.plan`. Only something outside infr should leave one.
A fix discards the partial for this mismatch only: it must keep the length check
(a file with no sha256 has no later gate, so truncating to fit is not safe) and
must keep partials on a transport error or a Ctrl-C.

Also: `scope.spawn` in `fetch::fetch_all` and `ranged::spawn_worker` panics when
the OS refuses a thread; `std::thread::Builder::spawn_scoped` returns the error.
