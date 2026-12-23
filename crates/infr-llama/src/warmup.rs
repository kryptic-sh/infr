//! Running a warmup without it showing in the per-op GPU profile.

/// Run `f` with per-op GPU profiling suppressed for its duration, restoring the prior state
/// afterward. Every backend's `warmup()` / startup path (`chat::vulkan`, `chat::diffusion`,
/// `parallel::init_slots`, `bench_vulkan`) needs this: the per-op profiling recorders read
/// `INFR_PROF_OPS` at CONSTRUCTION, and a throwaway warmup submit would otherwise pollute a later
/// bench's per-op aggregate. Extracted so the call sites can't drift (the Metal path deliberately
/// does NOT use it — the Metal backend reads its profile env at construction inside the warmup
/// generate itself; see `chat::metal`).
///
/// Toggles the process-global [`infr_prof_rt::set_profiling_suppressed`] flag (which the Vulkan
/// recorder ANDs into its `INFR_PROF_OPS` check) rather than mutating the `INFR_PROF_OPS` env var —
/// mutating the env table around a rayon-parallel forward is a data race, and `set_var` is
/// `unsafe` under edition 2024.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn with_profiling_suppressed<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            infr_prof_rt::set_profiling_suppressed(self.0);
        }
    }
    let _guard = Restore(infr_prof_rt::set_profiling_suppressed(true));
    f()
}

#[cfg(test)]
mod tests {
    #[test]
    fn with_profiling_suppressed_restores_state_on_panic_unwind() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let before = infr_prof_rt::set_profiling_suppressed(false);
        struct RestoreAfterTest(bool);
        impl Drop for RestoreAfterTest {
            fn drop(&mut self) {
                infr_prof_rt::set_profiling_suppressed(self.0);
            }
        }
        let _restore = RestoreAfterTest(before);

        assert!(!infr_prof_rt::profiling_suppressed());
        let res = catch_unwind(AssertUnwindSafe(|| {
            crate::with_profiling_suppressed(|| {
                assert!(infr_prof_rt::profiling_suppressed());
                panic!("simulated warmup panic");
            });
        }));
        assert!(res.is_err(), "panic must propagate");
        assert!(
            !infr_prof_rt::profiling_suppressed(),
            "profiling suppression must be restored to false after unwind"
        );

        // Nested suppression: inner panic must restore outer `true`, outer exit restores `false`.
        crate::with_profiling_suppressed(|| {
            assert!(infr_prof_rt::profiling_suppressed());
            let inner = catch_unwind(AssertUnwindSafe(|| {
                crate::with_profiling_suppressed(|| {
                    assert!(infr_prof_rt::profiling_suppressed());
                    panic!("nested panic");
                });
            }));
            assert!(inner.is_err());
            assert!(
                infr_prof_rt::profiling_suppressed(),
                "nested unwind must restore the outer suppressed=true state"
            );
        });
        assert!(
            !infr_prof_rt::profiling_suppressed(),
            "outer exit must restore false"
        );
    }
}
