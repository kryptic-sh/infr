//! Unit tests for `infr multi` replica registration and banner formatting.

use super::{format_multi_banner, register_multi_replica};

#[test]
fn multi_replica_registration_allows_distinct_devices_and_rejects_same_device() {
    let mut seen = std::collections::HashSet::new();
    register_multi_replica(&mut seen, "qwen3", 0).unwrap();
    register_multi_replica(&mut seen, "qwen3", 1).unwrap();
    register_multi_replica(&mut seen, "gemma", 0).unwrap();

    let err = register_multi_replica(&mut seen, "qwen3", 0)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("duplicate replica `qwen3` on Vulkan0"),
        "{err}"
    );
    assert!(err.contains("--parallel"), "{err}");
}

#[test]
fn multi_banner_groups_replicas_under_one_model_id() {
    let addr: std::net::SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let on = format!("http://{addr}");

    let single = format_multi_banner(
        &on,
        &[
            ("qwen3".into(), 0, "RTX 4090".into()),
            ("gemma".into(), 1, "Radeon".into()),
        ],
    );
    assert!(single.contains("infr multi: 2 model(s) on http://127.0.0.1:8080"));
    assert!(single.contains("    qwen3  ->  Vulkan0 (RTX 4090)"));
    assert!(single.contains("    gemma  ->  Vulkan1 (Radeon)"));

    let replicated = format_multi_banner(
        &on,
        &[
            ("qwen3".into(), 0, "RTX 4090".into()),
            ("qwen3".into(), 1, "RTX 4090".into()),
        ],
    );
    assert!(
        replicated.contains("infr multi: 1 model(s), 2 replicas on http://127.0.0.1:8080"),
        "{replicated}"
    );
    assert!(
        replicated.contains("    qwen3 (2 replicas, least-loaded):"),
        "{replicated}"
    );
    assert!(
        replicated.contains("      ->  Vulkan0 (RTX 4090)"),
        "{replicated}"
    );
    assert!(
        replicated.contains("      ->  Vulkan1 (RTX 4090)"),
        "{replicated}"
    );
}
