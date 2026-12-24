# Cross-process Vulkan sharing does not exist on Windows

2026-09-02.

`p2p.rs` and `tp_sem.rs` in `infr-vulkan` share device memory and semaphores
through POSIX file descriptors. On Windows each declares `type RawFd = c_int`,
only so that the types compile. There is no `HANDLE` and no
`VK_KHR_external_memory_win32` in the tree.

Either implement the Win32 extensions, or replace the alias with a refusal that
says so. `infr-vulkan` is allowed to depend on `libc` only because of this
(`infr-plat/tests/platform_seam.rs`).
