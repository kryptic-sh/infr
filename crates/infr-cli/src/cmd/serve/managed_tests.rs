//! Unit tests for multi-model `infr serve` planning, policy mapping, CLI parsing, and banner.

use std::{net::SocketAddr, time::Duration};

use clap::Parser;
use infr_core::{
    SizeSpec,
    config::{Config, ServeModelCfg},
};

use super::managed::{
    ManagedBannerRow, build_managed_specs, format_managed_banner, model_config, model_policy,
};
use crate::cli::{Cli, Cmd};

#[test]
fn cli_serve_accepts_zero_one_or_multiple_models() {
    let zero = Cli::try_parse_from(["infr", "serve"]).expect("zero models allowed with config");
    assert!(matches!(
        zero.cmd,
        Some(Cmd::Serve { models, .. }) if models.is_empty()
    ));

    let one = Cli::try_parse_from(["infr", "serve", "a.gguf"]).expect("one model");
    assert!(matches!(
        one.cmd,
        Some(Cmd::Serve { models, .. }) if models == ["a.gguf"]
    ));

    let many = Cli::try_parse_from(["infr", "serve", "a.gguf", "b.gguf", "c.gguf"])
        .expect("multiple positional models");
    assert!(matches!(
        many.cmd,
        Some(Cmd::Serve { models, .. }) if models == ["a.gguf", "b.gguf", "c.gguf"]
    ));
}

#[test]
fn empty_cli_and_empty_config_models_are_refused() {
    let err = build_managed_specs(&[], None, &Config::default()).unwrap_err();
    assert!(err.to_string().contains("no models specified"), "{err}");
}

#[test]
fn multi_model_cli_specs_default_unpinned_and_parse_device_suffix() {
    let specs = build_managed_specs(
        &["model-a.gguf@Vulkan0".into(), "model-b.gguf".into()],
        Some(2),
        &Config::default(),
    )
    .expect("two positional models");
    assert_eq!(specs.len(), 2);

    assert_eq!(specs[0].id, None);
    assert_eq!(specs[0].path, "model-a.gguf");
    assert_eq!(specs[0].dev.as_deref(), Some("Vulkan0"));
    assert_eq!(specs[0].parallel, 2);
    assert!(!specs[0].pin);

    assert_eq!(specs[1].id, None);
    assert_eq!(specs[1].path, "model-b.gguf");
    assert_eq!(specs[1].dev, None);
    assert_eq!(specs[1].parallel, 2);
    assert!(!specs[1].pin);
}

#[test]
fn single_declared_model_defaults_to_pinned_unless_explicitly_unpinned() {
    let mut cfg = Config::default();
    cfg.serve.models.insert(
        "qwen3",
        ServeModelCfg {
            path: "Qwen/Qwen3-0.6B-GGUF:Q4_K_M".into(),
            ..Default::default()
        },
    );
    let specs = build_managed_specs(&[], None, &cfg).expect("single declared model");
    assert_eq!(specs.len(), 1);
    assert!(specs[0].pin, "single model server defaults to pin=true");

    cfg.serve.models.insert(
        "qwen3",
        ServeModelCfg {
            path: "Qwen/Qwen3-0.6B-GGUF:Q4_K_M".into(),
            pin: Some(false),
            idle_secs: 60,
            ..Default::default()
        },
    );
    let specs = build_managed_specs(&[], None, &cfg).expect("explicitly unpinned single model");
    assert!(!specs[0].pin);
    assert_eq!(specs[0].idle_secs, 60);
}

#[test]
fn declared_models_refuse_multi_gpu_splits_by_model_id() {
    let mut cfg = Config::default();
    cfg.serve.models.insert(
        "coder",
        ServeModelCfg {
            path: "coder.gguf".into(),
            ..Default::default()
        },
    );
    cfg.multi.pipeline = Some(vec![0, 1]);

    let err = build_managed_specs(&[], None, &cfg).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("coder"), "{msg}");
    assert!(msg.contains("[multi]"), "{msg}");
}

#[test]
fn model_config_and_policy_apply_per_model_overrides() {
    let mut base = Config::default();
    base.device.dev = Some("Vulkan0".into());
    base.device.ctx = Some(SizeSpec::Bytes(8192));
    base.serve.models.insert(
        "fast",
        ServeModelCfg {
            path: "fast.gguf".into(),
            dev: Some("Vulkan1".into()),
            ctx: Some(SizeSpec::Bytes(32_768)),
            parallel: Some(4),
            vram: Some(SizeSpec::Bytes(8 << 30)),
            min_vram: Some(SizeSpec::Bytes(4 << 30)),
            pin: Some(false),
            priority: 10,
            idle_secs: 300,
        },
    );
    base.serve.models.insert(
        "pinned",
        ServeModelCfg {
            path: "pinned.gguf".into(),
            pin: Some(true),
            vram: Some(SizeSpec::Percent(0.5)),
            ..Default::default()
        },
    );

    let specs = build_managed_specs(&[], Some(2), &base).expect("two declared models");
    assert_eq!(specs.len(), 2);

    let fast = &specs[0];
    assert_eq!(fast.id.as_deref(), Some("fast"));
    assert_eq!(fast.parallel, 4);
    let fast_cfg = model_config(&base, fast);
    assert_eq!(fast_cfg.device.dev.as_deref(), Some("Vulkan1"));
    assert_eq!(fast_cfg.device.ctx, Some(SizeSpec::Bytes(32_768)));
    assert_eq!(fast_cfg.kernels.vulkan.max_vram, None);
    let fast_policy = model_policy(fast);
    assert!(!fast_policy.pin);
    assert_eq!(fast_policy.idle_timeout, Some(Duration::from_secs(300)));
    assert_eq!(fast_policy.share_bytes, Some(8 << 30));

    let pinned = &specs[1];
    assert_eq!(pinned.id.as_deref(), Some("pinned"));
    assert_eq!(pinned.parallel, 2);
    let pinned_cfg = model_config(&base, pinned);
    assert_eq!(pinned_cfg.device.dev.as_deref(), Some("Vulkan0"));
    assert_eq!(pinned_cfg.device.ctx, Some(SizeSpec::Bytes(8192)));
    assert_eq!(pinned_cfg.kernels.vulkan.max_vram, None);
    let pinned_policy = model_policy(pinned);
    assert!(pinned_policy.pin);
    assert_eq!(pinned_policy.idle_timeout, None);
    assert_eq!(pinned_policy.share_bytes, None);
}

#[test]
fn managed_banner_lists_resident_and_declared_models() {
    let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let banner = format_managed_banner(
        &format!("http://{addr}"),
        &[
            ManagedBannerRow {
                id: "hot".into(),
                pinned: true,
                slots: 2,
                max_ctx: Some(16_384),
                dev: Some("Vulkan0".into()),
                idle_secs: 0,
            },
            ManagedBannerRow {
                id: "cold".into(),
                pinned: false,
                slots: 1,
                max_ctx: None,
                dev: None,
                idle_secs: 180,
            },
        ],
    );
    assert!(banner.contains("infr serve: 2 model(s) on http://127.0.0.1:8080"));
    assert!(banner.contains("hot  (resident, pinned, 2 slots x 16384 ctx, dev=Vulkan0)"));
    assert!(banner.contains("cold  (declared, on-demand, 1 slot, idle=180s)"));
}
