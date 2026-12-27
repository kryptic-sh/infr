//! The answers [`KernelLimits::admits`] has given a backend.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use crate::caps::KernelLimits;
use crate::spec::Shape;

/// What [`Admissions`] keys an answer by: all that decides it.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Question {
    limits: KernelLimits,
    /// The module's address and length. It is `'static`, so it is never freed and no other module
    /// can come to lie there.
    spv: (usize, usize),
    shape: Shape,
    wave64: bool,
}

/// The answers [`KernelLimits::admits`] has given a backend. The question reads a whole SPIR-V
/// module and is asked many times a forward, so each is worked out once.
#[derive(Debug, Default)]
pub struct Admissions {
    answers: Mutex<HashMap<Question, bool>>,
    #[cfg(test)]
    pub worked_out: std::sync::atomic::AtomicUsize,
}

impl Admissions {
    /// [`KernelLimits::admits`], from memory when it has been asked before.
    pub fn admits(
        &self,
        limits: KernelLimits,
        spv: &'static [u32],
        shape: Shape,
        wave64: bool,
    ) -> bool {
        let question = Question {
            limits,
            spv: (spv.as_ptr().addr(), spv.len()),
            shape,
            wave64,
        };
        // A panic while the lock is held leaves every stored answer whole.
        let mut answers = self.answers.lock().unwrap_or_else(PoisonError::into_inner);
        *answers.entry(question).or_insert_with(|| {
            #[cfg(test)]
            self.worked_out
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            limits.admits(spv, shape, wave64)
        })
    }
}
