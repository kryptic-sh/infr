//! The thinking probe once a shutdown is asked for. The latch is the process's and cannot be
//! taken back, so this is a test binary of its own.

use infr_chat::thinking_support;

#[test]
fn no_template_is_probed_after_a_shutdown_is_asked_for() {
    assert!(thinking_support("before {{ messages[0].content }}").is_some());
    infr_core::shutdown::request_shutdown(15);
    assert!(thinking_support("after {{ messages[0].content }}").is_none());
}
