# Loader and host pager: ARM I2_S files, and a poisoned lock

2026-11-11.

- **Suspected:** bitnet.cpp may write I2_S in groups of 64 on ARM. infr assumes
  128 (`I2S_GROUP_ELEMS`) and refuses a count that is not a multiple of it, so
  an ARM file whose count is one would decode wrongly. Check bitnet.cpp's
  source, then refuse or support such a file.
- `HostPager` takes its mutex with `unwrap`, so one panic while it is held fails
  every later caller. `Claim`'s drop already tolerates poison. A panic in the
  slot arithmetic has no test, because `Arena` has no fault injection.
