# Never run: the cache tripwire on NFS, cgroup headroom in a container

2026-11-11.

- `KernelCache`'s marker lock has not run on a real NFS mount, where `flock` is
  emulated per process. The in-process registry is there for that case.
- `cgroup_level_headroom` (`infr-plat`) has not run in a real container. It
  subtracts `inactive_file` and not `active_file`, so it may report too little
  room when the model's pages are active.
