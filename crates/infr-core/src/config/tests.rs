//! Acceptance criteria for the config layer.
//!
//! Every test here is PURE: the env layer is driven through an injected `HashMap` reader and the
//! file layer through a string literal, so nothing touches the process environment or the
//! filesystem. That is the property the whole campaign exists to buy — these tests run in
//! parallel with each other and with everything else in the binary, with no lock and no restore
//! guard.

use std::collections::HashMap;
use std::path::Path;

use super::manifest::{BadValue, Grammar, KEYS, NOT_KNOBS, NOT_MIGRATED};
use super::{
    cli, env, file, Config, ConfigError, ConfigOverrides, MetalDeviceTime, PartialConfig,
    SetPathError,
};

/// Drive the env layer with a synthetic environment. `recorder.rs`'s
/// `gemv_knobs_resolve_matches_env_reads` is the working precedent for this shape.
fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
    try_env_layer(pairs).expect("env layer rejected a valid synthetic environment")
}

fn try_env_layer(pairs: &[(&str, &str)]) -> Result<PartialConfig, ConfigError> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    env::parse(&|k| map.get(k).cloned())
}

fn file_layer(text: &str) -> PartialConfig {
    file::parse_str(text, Path::new("infr.toml"))
        .expect("file layer rejected a valid document")
        .0
}

fn cli_layer(sets: &[&str]) -> PartialConfig {
    cli::parse_reporting(&ConfigOverrides {
        sets: sets.iter().map(|s| (*s).to_string()).collect(),
        ..Default::default()
    })
    .expect("cli layer rejected a valid --set")
    .0
}

// ── Defaults ─────────────────────────────────────────────────────────────────

/// Every default is the shipped behaviour, and an empty stack of layers changes nothing.
///
/// The manifest records grammar and destination, not defaults (a default lives in exactly one
/// place — `impl Default` — precisely so it cannot disagree with a second copy). What is
/// checkable, and what this pins, is that (a) folding nothing is `Config::default()`, (b) folding
/// three EMPTY layers is `Config::default()`, and (c) the defaults called out by name below are
/// what they say.
#[test]
fn default_config_matches_documented_defaults() {
    assert_eq!(Config::default(), Config::load_from_layers(&[]));
    assert_eq!(
        Config::default(),
        Config::load_from_layers(&[file_layer(""), env_layer(&[]), cli_layer(&[])]),
        "an empty file + empty environment + no flags must resolve to the shipped defaults"
    );

    let d = Config::default();
    // `Sampler::from_cfg`'s doc contract — unset ⇒ greedy, so goldens stay deterministic.
    assert_eq!(d.sampling.temp, 0.0);
    assert_eq!(d.sampling.top_k, 20);
    assert_eq!(d.sampling.top_p, 0.95);
    assert_eq!(d.sampling.seed, None);
    assert_eq!(d.sampling.max_new, 2048);
    // `Option` means "the user pinned it"; the 1024 / iGPU-adaptive chain stays at its site.
    assert_eq!(d.device.ubatch, None);
    assert_eq!(d.device.ubatch_parallel, 256);
    assert_eq!(d.device.submit_dispatches, None);
    // kv.
    assert_eq!(d.kv.slots, 4);
    assert!(d.kv.ring);

    // The mmv tier is ON by default.
    assert!(d.kernels.vulkan.mmv);
    assert!(!d.kernels.vulkan.mmv_decode);
    // cpu, serve.
    assert_eq!(d.kernels.cpu.max_spins, 1 << 15);
    assert!(d.kernels.cpu.spinpool);
    assert_eq!(d.kernels.cpu.repack_mib, 4096);
    assert!(!d.kernels.cpu.reference);
    // RM: the Metal `MTLBinaryArchive` pipeline cache is ON by default, for the same reason — a
    // launch should not re-run the driver's AIR → ISA back end for every kernel. Env-key-less too.
    assert!(d.kernels.metal.pipeline_cache);
    assert_eq!(d.serve.max_reply_tokens, 131_072);
    assert_eq!(d.serve.api_keys, None);
    // The prefix cache is shared by every request unless the operator partitions it per key.
    assert!(!d.serve.prefix_cache_per_key);
    // A per-request wall-clock deadline is OFF unless the operator asks for one: it truncates a
    // legitimate slow reply, so it cannot be a shipped default.
    assert_eq!(d.serve.request_timeout_secs, 0);
    // The periodic throughput line is ON by default (it is a log line, not a policy) and reports
    // every 5 s — but only for intervals in which something happened.
    assert_eq!(d.serve.stats_interval_secs, 5);
    // MTP is off unless asked for, and the three MTP hatches default on.
    assert!(!d.spec.mtp);
    assert!(d.spec.mtp_ckpt && d.spec.mtp_reprime && d.spec.mtp_draft_chain);
    assert_eq!(d.spec.k, 6);
    assert_eq!(d.spec.decode_chain, 8);
}

// ── Precedence ───────────────────────────────────────────────────────────────

/// The environment beats the config file.
#[test]
fn env_overrides_file() {
    let cfg = Config::load_from_layers(&[
        file_layer("[device]\nsubmit_dispatches = 2\n"),
        env_layer(&[("INFR_SUBMIT_DISPATCHES", "4")]),
    ]);
    assert_eq!(cfg.device.submit_dispatches, Some(4));
}

/// A CLI flag beats the environment.
#[test]
fn cli_overrides_env() {
    let cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_SUBMIT_DISPATCHES", "4")]),
        cli_layer(&["device.submit_dispatches=8"]),
    ]);
    assert_eq!(cfg.device.submit_dispatches, Some(8));
}

/// A layer only overrides what it actually specifies — a `None` never clobbers a `Some`.
#[test]
fn absent_layer_does_not_clobber() {
    let cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_SUBMIT_DISPATCHES", "4"), ("INFR_GEMM_WARP", "0")]),
        // The file mentions ONLY [kv]; it must not reset the Vulkan section.
        file_layer("[kv]\nslots = 9\n"),
    ]);
    assert_eq!(cfg.kv.slots, 9);
    assert_eq!(cfg.device.submit_dispatches, Some(4));
    assert!(!cfg.kernels.vulkan.gemm_warp);
    // …and everything neither layer mentioned is still the default.
    assert_eq!(cfg.device.ubatch_parallel, 256);
    assert!(cfg.kernels.vulkan.mmv);
}

/// Within the CLI layer, a bespoke flag WINS over a `--set` for the same field, and says so.
#[test]
fn bespoke_flag_wins_over_set_and_warns() {
    let mut flags = PartialConfig::default();
    flags.device.ctx = Some(Some(crate::SizeSpec::Bytes(32768)));
    let (layer, warnings) = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["device.ctx=8192".to_string()],
        flags,
        ..Default::default()
    })
    .unwrap();
    let cfg = Config::load_from_layers(&[layer]);
    assert_eq!(cfg.device.ctx, Some(crate::SizeSpec::Bytes(32768)));
    assert_eq!(warnings.len(), 1, "the shadowed --set must be named");
    assert!(warnings[0].contains("device.ctx"), "{}", warnings[0]);
}

/// Two `--set`s for the same path are an error, not a silent last-wins.
#[test]
fn duplicate_set_is_an_error() {
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kv.slots=2".to_string(), "kv.slots=3".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(err, ConfigError::DuplicateSet { .. }), "{err:?}");
}

// ── Unknown keys ─────────────────────────────────────────────────────────────

/// An unknown TOML key WARNS and is ignored: an older binary must be able to
/// read a file written for a newer one, and deleting a knob must not break anyone's config.
#[test]
fn unknown_toml_key_warns_and_is_ignored() {
    let (partial, warnings) = file::parse_str(
        "[kernels.vulkan]\nbda_chunk_elem = 2\nbda_chunk_elems = 3\n",
        Path::new("infr.toml"),
    )
    .expect("an unknown key must NOT fail the load");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("unknown key"), "{}", warnings[0]);
    assert!(
        warnings[0].contains("kernels.vulkan.bda_chunk_elem"),
        "{}",
        warnings[0]
    );
    assert!(
        warnings[0].contains("bda_chunk_elems"),
        "the warning is the typo protection, so it must suggest: {}",
        warnings[0]
    );
    // The rest of the document still applies.
    let cfg = Config::load_from_layers(&[partial]);
    assert_eq!(cfg.kernels.vulkan.bda_chunk_elems, Some(3));
}

/// A whole unknown SECTION warns once, not once per key inside it.
#[test]
fn unknown_toml_section_warns_once() {
    let (_, warnings) =
        file::parse_str("[kernels.opencl]\na = 1\nb = 2\n", Path::new("infr.toml")).unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("kernels.opencl"), "{}", warnings[0]);
}

/// Invalid TOML syntax is still a hard error.
#[test]
fn malformed_toml_is_an_error() {
    let err = file::parse_str("[kv\nslots = 1\n", Path::new("infr.toml")).unwrap_err();
    assert!(matches!(err, ConfigError::Toml { .. }), "{err:?}");
}

// ── Bad values ───────────────────────────────────────────────────────────────

/// A malformed value is a hard error from the env layer, and the error names the variable.
///
/// Every key the manifest ([`KEYS`]) marks [`BadValue::Error`] rejects `banana`; the keys marked
/// [`BadValue::Ignored`] carry no numeric grammar, so none of the value-carrying grammars may be
/// among them. The FILE layer is strict for everyone, which the `ctx = "banana"` case at the end
/// pins.
#[test]
fn bad_value_is_an_error_not_a_silent_default() {
    let mut checked = 0;
    for key in KEYS {
        // Only the value-carrying grammars can HAVE a bad value; any other knob accepts anything.
        if !matches!(
            key.grammar,
            Grammar::Int | Grammar::Float | Grammar::Size | Grammar::Mib | Grammar::DeviceList
        ) {
            continue;
        }
        assert_eq!(
            key.bad_value,
            BadValue::Error,
            "{} carries a value grammar",
            key.env
        );
        let err = try_env_layer(&[(key.env, "banana")])
            .expect_err(&format!("{} must reject a bad value", key.env));
        assert!(
            err.to_string().contains(key.env),
            "the error for {} must name it, got: {err}",
            key.env
        );
        checked += 1;
    }
    assert!(checked > 0, "the sweep must have visited some keys");

    // A zero limit is refused like garbage: "0" is not "off" for `INFR_MAX_VRAM`.
    assert!(try_env_layer(&[("INFR_MAX_VRAM", "0")]).is_err());
    assert!(try_env_layer(&[("INFR_MAX_VRAM", "0g")]).is_err());
    assert!(try_env_layer(&[("INFR_MAX_VRAM", "1536m")]).is_ok());

    // The device lists enforce their (DIFFERENT) minimum device counts.
    assert!(try_env_layer(&[("INFR_PIPELINE", "0")]).is_err(), "min 2");
    assert!(
        try_env_layer(&[("INFR_TENSOR_PARALLEL", "0")]).is_err(),
        "min 2"
    );
    assert!(
        try_env_layer(&[("INFR_EXPERT_PARALLEL", "0")]).is_ok(),
        "min 1"
    );

    // The file layer: a value that does not parse into a KNOWN key's type is a hard error.
    let err = file::parse_str("[device]\nctx = \"banana\"\n", Path::new("infr.toml")).unwrap_err();
    match err {
        ConfigError::Value { path, .. } => assert_eq!(path, "device.ctx"),
        other => panic!("expected a value error, got {other:?}"),
    }
}

/// The `Mib` and `Size` STRING spellings, at the layer that owns them.
///
/// `banana` is not repeated here: [`bad_value_is_an_error_not_a_silent_default`] already sweeps it
/// across every value-carrying knob. What is here is the spellings that fail for a DIFFERENT reason
/// than "not a number at all" — a float and a negative for a `u64` MiB count, the empty value, and
/// a size suffix (`GiB`) that reads like the grammar but is not it. Each is an error naming the
/// variable and the value, never a half-parse or a silent default.
#[test]
fn mib_and_size_string_spellings() {
    // Mib: trimmed, then `u64` — so a float, a negative and an empty value are all refused.
    for raw in ["", "1.5", "-1"] {
        let err = try_env_layer(&[("INFR_KV_OVERFLOW_VRAM_MIB", raw)])
            .expect_err("a non-integer MiB count must be refused");
        let text = err.to_string();
        assert!(text.contains("INFR_KV_OVERFLOW_VRAM_MIB"), "{text}");
        assert!(text.contains(&format!("{raw:?}")), "{text}");
    }
    // …and the accepted spelling, whitespace and all, reaches the field in MiB.
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_OVERFLOW_VRAM_MIB", "  512  ")])]);
    assert_eq!(cfg.kv.overflow_vram_mib, Some(512));

    // Size: `1GiB` is NOT the shared grammar's spelling (`1g` is) — it is refused, not read as a
    // `1`-byte ring.
    for raw in ["", "1GiB"] {
        let err = try_env_layer(&[("INFR_PAGER_RING", raw)])
            .expect_err("a malformed size must be refused");
        let text = err.to_string();
        assert!(text.contains("INFR_PAGER_RING"), "{text}");
        assert!(text.contains(&format!("{raw:?}")), "{text}");
    }
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PAGER_RING", "1g")])]);
    assert_eq!(cfg.paging.ring, Some(super::SizeSpec::Bytes(1 << 30)));
}

/// `num_pos`-style knobs refuse `0` too, and a unit suffix on a plain number is refused; the error
/// names the variable and the value. `INFR_UBATCH=0` is the exception: it stays "pinned, unusable"
/// because `--ubatch 0` is a shipped spelling of the same field.
#[test]
fn zero_and_suffixed_numbers_are_refused_where_they_mean_nothing() {
    for key in [
        "INFR_UBATCH_PARALLEL",
        "INFR_KV_SLOTS",
        "INFR_SERVE_MAX_REPLY_TOKENS",
        "INFR_SERVE_MAX_BODY_BYTES",
    ] {
        let err = try_env_layer(&[(key, "0")]).expect_err(key);
        assert!(err.to_string().contains(key), "{err}");
        assert!(try_env_layer(&[(key, "4")]).is_ok(), "{key}");
    }
    for key in ["INFR_BDA_CHUNK_ELEMS", "INFR_BDA_CHUNK_BYTES"] {
        let err = try_env_layer(&[(key, "abc")]).expect_err(key);
        assert!(err.to_string().contains("whole number"), "{err}");
        for raw in ["0", "1"] {
            let err = try_env_layer(&[(key, raw)]).expect_err(key);
            let text = err.to_string();
            assert!(text.contains(key), "{text}");
            assert!(text.contains("at least"), "{text}");
        }
        assert!(try_env_layer(&[(key, " 1024 ")]).is_ok(), "{key}");
    }
    let err = try_env_layer(&[("INFR_REQUEST_TIMEOUT_SECS", "30s")]).unwrap_err();
    let text = err.to_string();
    assert!(text.contains("INFR_REQUEST_TIMEOUT_SECS"), "{text}");
    assert!(text.contains("\"30s\""), "{text}");

    let layer = env_layer(&[("INFR_UBATCH", "0")]);
    let cfg = Config::load_from_layers(&[layer]);
    assert_eq!(cfg.device.ubatch, None);
    assert!(cfg.device.ubatch_specified);
    assert!(try_env_layer(&[("INFR_UBATCH", "abc")]).is_err());
}

/// `INFR_ACT_RECYCLE_MIB` is a MiB count where `0` is a real value (the cache off); anything that
/// is not a whole number is refused, naming the variable and the value.
#[test]
fn the_activation_recycle_budget_reads_zero_as_off_and_refuses_garbage() {
    let default = Config::default().kernels.vulkan.act_recycle_mib;
    assert_eq!(default, 64);
    for (raw, want) in [("0", 0), (" 16 ", 16)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_ACT_RECYCLE_MIB", raw)])]);
        assert_eq!(
            cfg.kernels.vulkan.act_recycle_mib, want,
            "INFR_ACT_RECYCLE_MIB={raw:?}"
        );
    }
    for raw in ["", "1.5", "-1", "banana"] {
        let err = try_env_layer(&[("INFR_ACT_RECYCLE_MIB", raw)])
            .expect_err("a malformed MiB count must be refused");
        let text = err.to_string();
        assert!(text.contains("INFR_ACT_RECYCLE_MIB"), "{text}");
        assert!(text.contains(&format!("{raw:?}")), "{text}");
    }
}

/// The device-list grammar, inherited from `infr_llama::seam::parse_device_spec` after that
/// duplicate was deleted — these are its `seam_helper_tests` cases, moved to the surviving copy.
#[test]
fn device_spec_accepts_vulkan_and_bare_indices() {
    assert_eq!(
        super::parse_device_spec("Vulkan0,Vulkan1", 2).unwrap(),
        vec![0, 1]
    );
    // Bare indices and whitespace/empty segments are tolerated.
    assert_eq!(
        super::parse_device_spec(" 0 , 1 ,2, ", 1).unwrap(),
        vec![0, 1, 2]
    );
    // `min: 0` (the `--set`/TOML path) accepts an empty list — the count bound is the consumer's.
    assert_eq!(
        super::parse_device_spec("", 0).unwrap(),
        Vec::<usize>::new()
    );
}

#[test]
fn device_spec_rejects_garbage_and_too_few() {
    // Non-numeric / non-VulkanN part.
    assert!(super::parse_device_spec("Vulkan0,foo", 2).is_err());
    // Fewer than `min` devices.
    assert!(super::parse_device_spec("Vulkan0", 2).is_err());
    assert!(super::parse_device_spec("", 1).is_err());
    // Exactly `min` passes.
    assert!(super::parse_device_spec("Vulkan3", 1).is_ok());
}

/// The three device lists land on their fields, with the minimums the manifest records.
#[test]
fn device_lists_reach_their_fields() {
    let cfg = Config::load_from_layers(&[env_layer(&[
        ("INFR_PIPELINE", "Vulkan0,Vulkan1"),
        ("INFR_TENSOR_PARALLEL", "0,1"),
        ("INFR_EXPERT_PARALLEL", "2"),
    ])]);
    assert_eq!(cfg.multi.pipeline.as_deref(), Some(&[0usize, 1][..]));
    assert_eq!(cfg.multi.tensor_parallel.as_deref(), Some(&[0usize, 1][..]));
    assert_eq!(cfg.multi.expert_parallel.as_deref(), Some(&[2usize][..]));
    // Absent ⇒ single-device, exactly what the deleted `parse_device_list` returned as `None`.
    let none = Config::default();
    assert_eq!(none.multi.pipeline, None);
    assert!(none.multi.pipeline_p2p && none.multi.tp_p2p && none.multi.ep_p2p);
}

// ── Polarity ─────────────────────────────────────────────────────────────────

/// Every boolean variable reads one grammar. A key is boolean when `--set` takes `true` and
/// `false` for it and no other word, so a new one cannot read a grammar of its own.
#[test]
fn every_boolean_variable_reads_one_grammar() {
    let sets = |path: &str, value: &str| {
        cli::parse_reporting(&ConfigOverrides {
            sets: vec![format!("{path}={value}")],
            ..Default::default()
        })
        .is_ok()
    };
    let off = ["", "0", "false", "off", "no", "FALSE", "Off", "No"];
    let on = ["1", "true", "on", "yes", "TRUE", "On", "Yes"];
    // The boolean keys that are off unless something turns them on. `paging.layer_major` is
    // unset (the placement decides); every other boolean key is on.
    const OFF_BY_DEFAULT: &[&str] = &[
        "sampling.ignore_eos",
        "kv.inline_decode",
        "paging.dram_bypass",
        "paging.stats",
        "kernels.vulkan.f8_prepack",
        "kernels.vulkan.i8_row_scale",
        "kernels.vulkan.force_wave64",
        "kernels.vulkan.mmv_decode",
        "kernels.vulkan.delta_strided",
        "kernels.metal.lmhead_mrv",
        "spec.mtp",
        "spec.debug",
        "prof.ops",
        "prof.op_shapes",
        "prof.stages",
        "prof.vram",
        "prof.diffusion_trace",
        "prof.metal_debug",
        "debug.bda_chunk",
        "debug.coopmat",
        "debug.wide_dispatch",
        "debug.chat",
        "debug.moe_counts",
        "debug.moe_counts_dump",
        "debug.poison_uninit",
        "debug.full_barrier",
        "serve.prefix_cache_per_key",
    ];
    let mut off_seen = 0;
    let mut switches = 0;
    for key in KEYS {
        let boolean = sets(key.path, "true") && sets(key.path, "false") && !sets(key.path, "maybe");
        assert_eq!(key.grammar == Grammar::Switch, boolean, "{}", key.env);
        if !boolean {
            continue;
        }
        switches += 1;
        let shipped = Config::default();
        if key.path == "paging.layer_major" {
            assert_eq!(shipped.paging.layer_major, None, "{}", key.path);
        } else {
            let default_off = OFF_BY_DEFAULT.contains(&key.path);
            off_seen += usize::from(default_off);
            let want = (!default_off).to_string();
            assert_eq!(shipped.path_value(key.path), Some(want), "{}", key.path);
        }
        for (want, words) in [("false", &off[..]), ("true", &on[..])] {
            // The file says the opposite, so a word that sets nothing shows.
            let opposite = if want == "true" { "false" } else { "true" };
            let file = format!("{} = {opposite}\n", key.path);
            let under = Config::load_from_layers(&[file_layer(&file)]);
            assert_eq!(
                under.path_value(key.path).as_deref(),
                Some(opposite),
                "{file}"
            );
            for word in words {
                let cfg =
                    Config::load_from_layers(&[file_layer(&file), env_layer(&[(key.env, word)])]);
                let got = cfg.path_value(key.path);
                assert_eq!(got.as_deref(), Some(want), "{}={word:?}", key.env);
                let set = format!("{}={word}", key.path);
                let cfg = Config::load_from_layers(&[file_layer(&file), cli_layer(&[&set])]);
                // An empty `--set` unsets the one optional boolean instead.
                if word.is_empty() && key.path == "paging.layer_major" {
                    assert_eq!(cfg.paging.layer_major, None, "--set {set}");
                } else {
                    assert_eq!(
                        cfg.path_value(key.path).as_deref(),
                        Some(want),
                        "--set {set}"
                    );
                }
            }
        }
        for word in ["2", "00", "nope", " 1", "enabled"] {
            let err = try_env_layer(&[(key.env, word)])
                .expect_err("an unknown word must be refused")
                .to_string();
            assert!(
                err.contains(key.env) && err.contains(crate::budget::SWITCH_WORDS),
                "{}={word:?}: {err}",
                key.env
            );
        }
    }
    assert_eq!(
        off_seen,
        OFF_BY_DEFAULT.len(),
        "a listed key is not a boolean key"
    );
    let flagged = KEYS.iter().filter(|k| k.grammar == Grammar::Switch).count();
    assert!(
        switches > 0 && switches == flagged,
        "{switches} of {flagged}"
    );
}

/// The grammars of keys that are not boolean, spelled out because getting any of them wrong
/// is invisible to the goldens.
#[test]
fn non_boolean_grammars_are_preserved() {
    // `INFR_API_KEYS=` (empty) means NO auth, and an
    // empty entry among keys is dropped, not a key that matches an empty token.
    let keys = |layer: PartialConfig| Config::load_from_layers(&[layer]).serve.api_keys;
    assert_eq!(keys(env_layer(&[("INFR_API_KEYS", "")])), None);
    assert_eq!(keys(env_layer(&[("INFR_API_KEYS", " , ")])), None);
    assert_eq!(
        keys(env_layer(&[("INFR_API_KEYS", "k")])),
        Some(vec!["k".to_string()])
    );
    assert_eq!(
        keys(env_layer(&[("INFR_API_KEYS", "a, b,,c")])),
        Some(vec!["a".to_string(), "b".to_string(), "c".to_string()])
    );
    assert_eq!(
        keys(file_layer("[serve]\napi_keys = [\"a\", \"b\"]\n")),
        Some(vec!["a".to_string(), "b".to_string()])
    );
    // The partition switch is off unless set, and `0` is off.
    let per_key = |layer: PartialConfig| {
        Config::load_from_layers(&[layer])
            .serve
            .prefix_cache_per_key
    };
    assert!(per_key(env_layer(&[(
        "INFR_SERVE_PREFIX_CACHE_PER_KEY",
        "1"
    )])));
    assert!(!per_key(env_layer(&[(
        "INFR_SERVE_PREFIX_CACHE_PER_KEY",
        "0"
    )])));
    assert!(!per_key(env_layer(&[(
        "INFR_SERVE_PREFIX_CACHE_PER_KEY",
        ""
    )])));
    assert!(per_key(cli_layer(&["serve.prefix_cache_per_key=true"])));
    // `INFR_REQUEST_TIMEOUT_SECS=0` is a VALUE ("no deadline"), not a bad one: it must survive the
    // layer so it can turn a file-configured deadline back off. Its sibling
    // `INFR_SERVE_MAX_REPLY_TOKENS=0` is the opposite — zero there is nonsense and is refused.
    for (value, want) in [("0", 0u64), ("300", 300)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_REQUEST_TIMEOUT_SECS", value)])]);
        assert_eq!(
            cfg.serve.request_timeout_secs, want,
            "INFR_REQUEST_TIMEOUT_SECS={value:?}"
        );
    }
    assert_eq!(
        Config::load_from_layers(&[
            file_layer("[serve]\nrequest_timeout_secs = 120\n"),
            env_layer(&[("INFR_REQUEST_TIMEOUT_SECS", "0")]),
        ])
        .serve
        .request_timeout_secs,
        0,
        "an explicit 0 in the environment must disarm a deadline set by the file"
    );
    assert!(try_env_layer(&[("INFR_SERVE_MAX_REPLY_TOKENS", "0")]).is_err());
    // `INFR_SERVE_STATS_SECS=0` is the same shape: `0` DISABLES the periodic throughput line, so it
    // has to survive the layer and beat a file that turned it on.
    for (value, want) in [("0", 0u64), ("30", 30)] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_SERVE_STATS_SECS", value)])]);
        assert_eq!(
            cfg.serve.stats_interval_secs, want,
            "INFR_SERVE_STATS_SECS={value:?}"
        );
    }
    assert_eq!(
        Config::load_from_layers(&[
            file_layer("[serve]\nstats_interval_secs = 20\n"),
            env_layer(&[("INFR_SERVE_STATS_SECS", "0")]),
        ])
        .serve
        .stats_interval_secs,
        0,
        "an explicit 0 in the environment must switch off a stats line the file turned on"
    );
}

/// The serve keys for Host validation, SSE keep-alive and the body limit (B137, B82). The host
/// list reads the same from every layer — comma-separated in the environment and `--set`, a TOML
/// array in a file — and an empty value is "unset" (the default policy), not an empty list. A
/// keep-alive of `0` is a value (off) that beats a file; a body limit of `0` is junk and is
/// refused.
#[test]
fn serve_host_list_keepalive_and_body_limit_grammars() {
    let d = Config::default();
    assert_eq!(d.serve.allowed_hosts, None);
    assert_eq!(d.serve.sse_keepalive_secs, 15);
    assert_eq!(d.serve.max_body_bytes, 2 << 20);

    let hosts = |layer: PartialConfig| Config::load_from_layers(&[layer]).serve.allowed_hosts;
    let two = Some(vec!["a.example".to_string(), "b.example".to_string()]);
    assert_eq!(
        hosts(env_layer(&[(
            "INFR_SERVE_ALLOWED_HOSTS",
            " a.example, b.example,"
        )])),
        two
    );
    for blank in ["", " ", ",", " , ", "none"] {
        assert_eq!(
            hosts(env_layer(&[("INFR_SERVE_ALLOWED_HOSTS", blank)])),
            None,
            "{blank:?}"
        );
    }
    assert_eq!(
        hosts(file_layer(
            "[serve]\nallowed_hosts = [\"a.example\", \"b.example\"]\n"
        )),
        two
    );
    assert_eq!(
        hosts(cli_layer(&["serve.allowed_hosts=a.example,b.example"])),
        two
    );
    assert_eq!(
        hosts(env_layer(&[("INFR_SERVE_ALLOWED_HOSTS", "*")])),
        Some(vec!["*".to_string()])
    );

    assert_eq!(
        Config::load_from_layers(&[
            file_layer("[serve]\nsse_keepalive_secs = 30\n"),
            env_layer(&[("INFR_SERVE_SSE_KEEPALIVE_SECS", "0")]),
        ])
        .serve
        .sse_keepalive_secs,
        0,
        "an explicit 0 in the environment must switch off a keep-alive the file set"
    );
    assert!(try_env_layer(&[("INFR_SERVE_MAX_BODY_BYTES", "0")]).is_err());
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_SERVE_MAX_BODY_BYTES", "8388608")])]);
    assert_eq!(cfg.serve.max_body_bytes, 8 << 20);
}

/// An unparseable KV dtype still counts as SPECIFIED (so the SWA ring gate still sees it) while
/// yielding no dtype (so the runner still falls through to f16).
#[test]
fn kv_dtype_presence_survives_an_unparseable_name() {
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_TYPE_K", "nonsense")])]);
    assert_eq!(
        cfg.kv.type_k, None,
        "no dtype — the runner falls through to f16"
    );
    assert!(cfg.kv.type_k_specified, "but the knob WAS supplied");
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_TYPE_K", "q8_0")])]);
    assert_eq!(cfg.kv.type_k, Some(crate::DType::Q8_0));
    assert!(cfg.kv.type_k_specified);
    assert!(!Config::default().kv.type_k_specified);
}

// ── Every key is read ────────────────────────────────────────────────────────

/// Setting ANY manifest key through the injected reader must change what the layer specifies.
///
/// This is the test that stops a knob being silently dropped during a migration: add a key to the
/// manifest and forget the `env.rs` line, and this fails. Never touches the real environment.
#[test]
fn env_layer_reads_every_key() {
    let empty = env_layer(&[]);
    assert!(empty.is_empty(), "an empty environment specifies nothing");
    for key in KEYS {
        let layer = env_layer(&[(key.env, key.sample)]);
        assert!(
            !layer.is_empty(),
            "{}={:?} was not read by the env layer at all",
            key.env,
            key.sample
        );
        assert_ne!(
            layer, empty,
            "{}={:?} left the layer unchanged — is it missing from env.rs?",
            key.env, key.sample
        );
        assert!(
            layer.is_path_set(key.path),
            "{}={:?} did not land on `{}`",
            key.env,
            key.sample,
            key.path
        );
    }
}

/// Every manifest path is a REAL config path, so `--set`, the TOML schema and the manifest cannot
/// drift apart. (The reverse does not hold: `device.threads` and `kernels.cpu.reference` are
/// fields with no env key, by design.)
#[test]
fn manifest_paths_are_real_config_paths() {
    let known = Config::all_paths();
    for key in KEYS {
        assert!(
            known.iter().any(|p| p == key.path),
            "manifest path `{}` ({}) is not a field on Config",
            key.path,
            key.env
        );
    }
    let mut envs: Vec<&str> = KEYS.iter().map(|k| k.env).collect();
    envs.sort_unstable();
    let before = envs.len();
    envs.dedup();
    assert_eq!(
        before,
        envs.len(),
        "an env var is listed twice in the manifest"
    );
}

// ── The manifest matches the tree ───────────────────────────────────────────

/// Every `INFR_*` literal in `crates/*/src`, `crates/*/tests`, `crates/*/build.rs` and
/// `crates/*/build` is accounted for.
///
/// Re-runs `manifest.rs`'s module-doc derivation command in Rust (no shell, so it works under
/// `cargo test` anywhere the repo is checked out) and cross-checks it against `KEYS` ∪
/// `NOT_MIGRATED` ∪ `NOT_KNOBS`. Without this, the next feature branch silently re-introduces an
/// ungoverned knob.
#[test]
fn manifest_matches_the_tree() {
    let Some(crates) = repo_crates_dir() else {
        // Packaged/vendored build: `crates/` is not next to us. Nothing to check.
        return;
    };
    let mut found: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        scan_for_keys(&dir.join("src"), &mut found);
        scan_for_keys(&dir.join("tests"), &mut found);
        scan_file_for_keys(&dir.join("build.rs"), &mut found);
        scan_for_keys(&dir.join("build"), &mut found);
    }
    found.sort_unstable();
    found.dedup();

    let known: Vec<&str> = KEYS
        .iter()
        .map(|k| k.env)
        .chain(NOT_MIGRATED.iter().map(|(k, _)| *k))
        .chain(NOT_KNOBS.iter().copied())
        .collect();

    let missing: Vec<&String> = found
        .iter()
        .filter(|k| !known.contains(&k.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "these INFR_* keys exist in the tree but not in config::manifest — add them to KEYS (or \
         to NOT_MIGRATED with a reason): {missing:?}"
    );

    let stale: Vec<&str> = KEYS
        .iter()
        .map(|k| k.env)
        .filter(|k| !found.iter().any(|f| f == k))
        .collect();
    assert!(
        stale.is_empty(),
        "these manifest keys no longer appear anywhere in the tree — drop them: {stale:?}"
    );
}

/// `<repo>/crates`, or `None` when we are not building from the repo.
fn repo_crates_dir() -> Option<std::path::PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")) // …/crates/infr-core
        .parent()?
        .to_path_buf();
    dir.is_dir().then_some(dir)
}

fn scan_for_keys(dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_for_keys(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            scan_file_for_keys(&path, out);
        }
    }
}

/// The `manifest.rs` module-doc derivation grep, in Rust: `"INFR_[A-Z_0-9]*"` string LITERALS (so
/// a doc comment mentioning a knob does not count), minus the `_TEST_` fixtures.
fn scan_file_for_keys(path: &Path, out: &mut Vec<String>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(rel) = text[i..].find("\"INFR_") {
        let start = i + rel + 1;
        let mut end = start;
        while end < bytes.len()
            && (bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit()
                || bytes[end] == b'_')
        {
            end += 1;
        }
        // `end > start + "INFR_".len()` drops the bare `"INFR_"` prefix literal (this file's own
        // scanner needle, and any `starts_with` guard), which is not a key.
        if bytes.get(end) == Some(&b'"') && end > start + 5 {
            let key = &text[start..end];
            if !key.contains("_TEST_") {
                out.push(key.to_string());
            }
        }
        i = end;
    }
}

/// **The R3 exit criterion, as a test so it cannot rot.**
///
/// The process environment is read for an `INFR_*` knob in exactly ONE place — the config
/// crate's env layer, through the injected reader `Config::load` passes it. Anything else is a
/// regression: a knob that has crept back onto ambient state, invisible to the config file, to
/// `--set`, and to any test that wants to drive it as a value.
///
/// This is the shell grep `env::var(_os)?("INFR_` over `crates/*/src`, `crates/*/tests`,
/// `crates/*/build.rs` and `crates/*/build`, in Rust, minus comments. The allowed hits are exactly
/// the permanent exclusions below:
///
/// * `INFR_TEST_GGUF` / `INFR_TEST_MODEL` / `INFR_LLAMA_DIFFUSION_CLI` — test/dev fixtures that
///   point at files on disk, deliberately left on the environment; `INFR_TEST_REQUIRE_MODELS`,
///   read only by `infr-testkit`'s `require_models`, which also says which models are optional:
///   unset, a test whose model is missing skips; `1`, a missing required model fails; `all`, a
///   missing optional one fails too; any other value is refused.
/// * `INFR_DECODE_DUMP_DIR` / `INFR_DECODE_DUMP_GEMM` — the ignored decode output dump's
///   optional raw-output directory and GEMM switch (`infr-vulkan/tests/decode_output_dump.rs`).
/// * `INFR_UMA_PROBE_MIB` / `INFR_UMA_PROBE_ROUNDS` / `INFR_UMA_PROBE_DIR` — the ignored UMA
///   placement probe's size, rounds and scratch directory (`infr-vulkan/src/uma_probe.rs`): knobs
///   of a test run by hand, never a runtime setting.
/// * `INFR_WDDM_PROBE_MIB` / `INFR_WDDM_PROBE_STEP_MIB` / `INFR_WDDM_PROBE_HOLD_SECS` /
///   `INFR_WDDM_PROBE_WAIT_SECS` / `INFR_WDDM_PROBE_RESERVE_FILL` — the ignored WDDM budget probe's
///   load, step, steady interval, notification window and over-budget reservation
///   (`infr-vulkan/src/wddm_probe.rs`): knobs of a test run by hand.
///
/// `RAYON_NUM_THREADS` is not an `INFR_*` knob and is not in scope: `infr-cli` still PUBLISHES it,
/// because rayon's global pool has no other input.
#[test]
fn no_infr_env_reads_outside_the_config_layer() {
    /// Keys any file may still read directly. `INFR_TEST_*` names are listed here and nowhere else:
    /// `manifest_matches_the_tree` skips every name containing `_TEST_`.
    const FIXTURE_KEYS: &[&str] = &[
        "INFR_TEST_GGUF",
        "INFR_TEST_GLSLC",
        "INFR_TEST_MODEL",
        "INFR_TEST_REQUIRE_MODELS",
        "INFR_TEST_TOKENS_UPDATE",
        "INFR_TEST_UNKNOWN_ENV_CHILD",
        "INFR_LLAMA_DIFFUSION_CLI",
        "INFR_LLAMA_FIXTURE_OUT",
        "INFR_EXL3_DUMP",
        "INFR_EXL3_DUMP_MODEL",
        "INFR_EXL3_TENSOR_DUMP",
        "INFR_DECODE_DUMP_DIR",
        "INFR_DECODE_DUMP_GEMM",
        "INFR_UMA_PROBE_MIB",
        "INFR_UMA_PROBE_ROUNDS",
        "INFR_UMA_PROBE_DIR",
        "INFR_WDDM_PROBE_MIB",
        "INFR_WDDM_PROBE_STEP_MIB",
        "INFR_WDDM_PROBE_HOLD_SECS",
        "INFR_WDDM_PROBE_WAIT_SECS",
        "INFR_WDDM_PROBE_RESERVE_FILL",
        "INFR_MATH_BENCH_CPU_ELEMENTS",
        "INFR_MATH_BENCH_CPU_REPS",
        "INFR_ACC_MODEL",
        "INFR_ACC_LLAMA",
        "INFR_AQ_MODELS",
        "INFR_AQ_SCHEMES",
        "INFR_AQ_SIM32",
        "INFR_AQ_UBATCH",
        "INFR_AQ_DETAIL",
        "INFR_AQ_SEQ",
        "INFR_AQ_SEQS",
        "INFR_AQ_ROWS",
        "INFR_BLESS",
        "INFR_DSV4_GGUF_DIR",
        "INFR_DSV4_MOE_BENCH",
        "INFR_L4_N",
        "INFR_L4_BOS",
        "INFR_L4_PROMPT",
        "INFR_LLAMA_DEBUG",
        "INFR_LLAMA_DUMP",
        "INFR_LLAMA_DUMP_MODEL",
        "INFR_LLAMA_DUMP_GEN",
        "INFR_METAL_MOE_ROWS",
        "INFR_METAL_MOE_REPS",
        "INFR_OP_HASH_BLESS",
        "INFR_PRECISION_MODELS",
        "INFR_TOL_MODELS",
        "INFR_TOL_ONLY",
        "INFR_TOL_PROMPTS",
        "INFR_TOL_SUBMIT",
        "INFR_TOL_UBATCH",
        "INFR_TOL_HEAD",
        "INFR_TOL_REPLAY",
        "INFR_TOL_ROWS",
        "INFR_TOL_SPLIT",
        "INFR_TOL_DEPTH",
        "INFR_TOL_DEEP_EMULATE",
        "INFR_TOL_OWN_ROUTING",
        "INFR_TOL_REFCACHE",
        "INFR_UPDATE_OFFSETS",
        "INFR_PROBE_ROWS",
        "INFR_PROBE_PIECES",
        "INFR_PROBE_ITERS",
        "INFR_PROBE_CHAIN",
        "INFR_TUNING_SNAPSHOT_UPDATE",
        "INFR_LOGITS_TAIL_N",
        "INFR_MATH_HARD_OUT",
        "INFR_BW_SCAN_MIB",
        "INFR_TEST_DEEPSEEK",
        "INFR_TEST_DEEPSEEK2",
        "INFR_TEST_DEEPSEEK_V32",
        "INFR_TEST_DIFFUSION_GEMMA",
        "INFR_TEST_LLAMA",
        "INFR_TEST_PAGER_TRACE",
        "INFR_TEST_QWEN2",
        "INFR_TEST_RECORDER_LEAK_CHILD",
        "INFR_TEST_PLAT_MEMORY_JOB_CHILD",
    ];

    let Some(crates) = repo_crates_dir() else {
        return; // packaged/vendored build — no `crates/` to scan
    };
    let mut offenders: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        scan_for_env_reads(&dir.join("src"), &mut offenders);
        scan_for_env_reads(&dir.join("tests"), &mut offenders);
        scan_file_for_env_reads(&dir.join("build.rs"), &mut offenders);
        scan_for_env_reads(&dir.join("build"), &mut offenders);
    }
    offenders.retain(|hit| {
        let (_, key) = hit.rsplit_once(' ').expect("hit is `path KEY`");
        !FIXTURE_KEYS.contains(&key)
    });
    assert!(
        offenders.is_empty(),
        "these sites read an INFR_* knob straight from the process environment — route it through \
         `config/env.rs` and take the value off the `Config` the caller already owns (R3): \
         {offenders:#?}"
    );
}

fn scan_for_env_reads(dir: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_for_env_reads(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            scan_file_for_env_reads(&path, out);
        }
    }
}

/// Every `std::env` var/var_os read of an `INFR_*` literal in `path` that is not inside a
/// comment, reported as `"<path> <KEY>"`. Comment lines are skipped so the campaign's own prose
/// (which names the reads it replaced) does not fail the check — a real read is never
/// comment-only.
fn scan_file_for_env_reads(path: &Path, out: &mut Vec<String>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    for line in text.lines() {
        let code = line.trim_start();
        if code.starts_with("//") {
            continue;
        }
        for needle in ["env::var(\"INFR_", "env::var_os(\"INFR_"] {
            let mut from = 0;
            while let Some(rel) = code[from..].find(needle) {
                let start = from + rel + needle.len() - "INFR_".len();
                let end = code[start..]
                    .find('"')
                    .map(|n| start + n)
                    .unwrap_or(code.len());
                out.push(format!("{} {}", path.display(), &code[start..end]));
                from = end.max(from + 1);
            }
        }
    }
}

// ── Every environment variable the project reads is `INFR_`-prefixed ────────

/// Names other tools own, read from the environment by the tree. Everything else the project
/// reads starts with `INFR_` (AGENTS.md, "Environment variables, no exceptions"). Keep this to
/// names the tree actually reads: `every_allowed_foreign_env_name_is_still_read` fails on an entry
/// nothing reads.
const FOREIGN_ENV_NAMES: &[&str] = &[
    // The user's home, config and cache locations (`infr-plat/src/paths.rs`, `infr-hub`, the UMA
    // probe) and the Hugging Face cache and token variables `infr-hub` honours.
    "HOME",
    "USERPROFILE",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HOME",
    "HF_TOKEN",
    // Read by `infr-cli`: rayon's own pool-size variable, the terminal width, and the PATH it
    // searches.
    "RAYON_NUM_THREADS",
    "COLUMNS",
    "PATH",
    // `CI` selects the tolerance gate's cache default (`tests/support/forced.rs`).
    "CI",
    // A Windows machine's CPU name, which `math_bench` records beside its numbers.
    "PROCESSOR_IDENTIFIER",
    // What cargo and rustc set for build scripts and tests, and the Vulkan SDK's location.
    "RUSTC",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "NUM_JOBS",
    "OUT_DIR",
    "CARGO_MANIFEST_DIR",
    "CARGO_PKG_VERSION",
    "CARGO_TARGET_TMPDIR",
    "CARGO_BIN_EXE_infr",
    "VULKAN_SDK",
];

/// Every literal name `text` reads from the process environment or, in a build script, hands
/// to cargo.
///
/// A read is `env::var(`, `env::var_os(`, `env!(` or `option_env!(` followed, across any
/// whitespace including a rustfmt line break, by a string literal or by an upper-case constant
/// of the same file (`const NAME: &str = "…"`); and a build script's `cargo:rustc-env=NAME` or
/// `cargo:rerun-if-env-changed=NAME`. Comments are blanked first: a whole-line `//` and a
/// trailing one (a `//` inside a `"…"` literal on the same line is kept; a raw string or a
/// `'"'` char literal that breaks the quote count can at worst blank the rest of that line).
/// `env::vars()` iteration and a child process's `.env("NAME", …)` are not reads of the
/// project's own environment and are not matched.
///
/// What it cannot see is a name that is not a literal: a variable (`env::var(var)`), a closure
/// over a list of names, or a constant declared in another file. Those are skipped, not
/// resolved.
fn env_names_read(text: &str) -> Vec<String> {
    fn is_name_char(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_'
    }
    /// `s` without leading whitespace.
    fn skip_ws(s: &str) -> &str {
        s.trim_start()
    }
    fn name_prefix(s: &str) -> &str {
        &s[..s.bytes().position(|b| !is_name_char(b)).unwrap_or(s.len())]
    }
    // Blank the comments, line by line, keeping the line breaks.
    let mut code = String::with_capacity(text.len());
    for line in text.lines() {
        let bytes = line.as_bytes();
        let (mut in_str, mut i) = (false, 0);
        let mut end = line.len();
        while i < bytes.len() {
            match bytes[i] {
                b'\\' if in_str => i += 1,
                b'"' => in_str = !in_str,
                b'\'' if !in_str && bytes[i..].starts_with(b"'\"'") => i += 2,
                b'/' if !in_str && bytes[i..].starts_with(b"//") => {
                    end = i;
                    break;
                }
                _ => {}
            }
            i += 1;
        }
        code.push_str(&line[..end]);
        code.push('\n');
    }

    let mut out = Vec::new();
    for needle in ["env::var(", "env::var_os(", "env!(", "option_env!("] {
        for (at, _) in code.match_indices(needle) {
            let arg = skip_ws(&code[at + needle.len()..]);
            if let Some(lit) = arg.strip_prefix('"') {
                out.push(lit.split('"').next().unwrap_or("").to_string());
            } else if arg.starts_with(|c: char| c.is_ascii_uppercase()) {
                let decl = format!("const {}: &str =", name_prefix(arg));
                if let Some(decl_at) = code.find(&decl) {
                    let value = skip_ws(&code[decl_at + decl.len()..]);
                    if let Some(lit) = value.strip_prefix('"') {
                        out.push(lit.split('"').next().unwrap_or("").to_string());
                    }
                }
            }
        }
    }
    for needle in ["cargo:rustc-env=", "cargo:rerun-if-env-changed="] {
        for (at, _) in code.match_indices(needle) {
            out.push(name_prefix(&code[at + needle.len()..]).to_string());
        }
    }
    // Not an identifier (prose, or this scanner's own needle list): not a name.
    out.retain(|n| !n.is_empty() && n.bytes().all(is_name_char));
    out.sort_unstable();
    out.dedup();
    out
}

/// The names [`env_names_read`] finds that are neither `INFR_`-prefixed nor in
/// [`FOREIGN_ENV_NAMES`].
fn unprefixed_env_names(text: &str) -> Vec<String> {
    let mut names = env_names_read(text);
    names.retain(|n| !n.starts_with("INFR_") && !FOREIGN_ENV_NAMES.contains(&n.as_str()));
    names
}

fn scan_trees_for_unprefixed_env_names(out: &mut Vec<String>) {
    fn walk(dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                walk_file(&path, out);
            }
        }
    }
    fn walk_file(path: &Path, out: &mut Vec<String>) {
        // This file names planted variables to prove the scanner, and its own reads are the
        // tool-owned ones in the allow-list.
        if path.ends_with("config/tests.rs") {
            return;
        }
        if let Ok(text) = std::fs::read_to_string(path) {
            out.extend(
                unprefixed_env_names(&text)
                    .into_iter()
                    .map(|n| format!("{} {n}", path.display())),
            );
        }
    }
    let Some(crates) = repo_crates_dir() else {
        return; // packaged/vendored build — no `crates/` to scan
    };
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        walk(&dir.join("src"), out);
        walk(&dir.join("tests"), out);
        walk_file(&dir.join("build.rs"), out);
        walk(&dir.join("build"), out);
    }
}

/// Every environment variable the project reads or sets for rustc starts with `INFR_`, a test
/// knob, a probe, a bench and a build script included. Only [`FOREIGN_ENV_NAMES`] are exempt.
/// This file is not scanned (see `walk_file`).
#[test]
fn every_env_name_the_project_owns_starts_with_infr() {
    let mut offenders = Vec::new();
    scan_trees_for_unprefixed_env_names(&mut offenders);
    assert!(
        offenders.is_empty(),
        "these sites read an environment variable that does not start with INFR_ — rename it \
         (AGENTS.md, \"Environment variables, no exceptions\"), or, for a name another tool \
         owns, add it to FOREIGN_ENV_NAMES: {offenders:#?}"
    );
}

/// The scanner's own contract: it flags each read form and ignores what is not a read, so the
/// guard above cannot pass because it matched nothing.
#[test]
fn the_env_prefix_scanner_flags_each_read_form() {
    let flagged = unprefixed_env_names(
        r#"
        let a = std::env::var("PLANTED_A");
        let b = std::env::var_os("PLANTED_B");
        let c = env!("PLANTED_C");
        let d = option_env!("PLANTED_D");
        const PLANTED_E_VAR: &str = "PLANTED_E";
        let e = std::env::var(PLANTED_E_VAR);
        emit!("cargo:rustc-env=PLANTED_F=1");
        let g = std::env::var(
            "PLANTED_G",
        );
        let h = ("http://example", std::env::var("PLANTED_H"));
        emit!("cargo:rerun-if-env-changed=PLANTED_I");
        "#,
    );
    assert_eq!(
        flagged,
        [
            "PLANTED_A",
            "PLANTED_B",
            "PLANTED_C",
            "PLANTED_D",
            "PLANTED_E",
            "PLANTED_F",
            "PLANTED_G",
            "PLANTED_H",
            "PLANTED_I"
        ]
    );
    let clean = unprefixed_env_names(
        &r#"
        // std::env::var("COMMENTED_OUT")
        let trailing = 1; // std::env::var("COMMENTED_TRAILING")
        let ok = std::env::var("@OK");
        let tool = std::env::var_os("HOME");
        let all = std::env::vars();
        let dynamic = std::env::var(name);
        cmd.env("CHILD_ONLY", "1");
        emit!("cargo:rustc-env=@BUILT=1");
        "#
        // The prefix is spelled apart so the knob guards do not read these as real names.
        .replace('@', "INFR_"),
    );
    assert!(clean.is_empty(), "{clean:?}");
}

/// A [`FOREIGN_ENV_NAMES`] entry nothing reads is a hole in the guard: drop it. This file is
/// left out of the scan, since its allow-list and its planted samples name them without reading.
#[test]
fn every_allowed_foreign_env_name_is_still_read() {
    let Some(crates) = repo_crates_dir() else {
        return;
    };
    fn collect(path: &Path, out: &mut Vec<String>) {
        if path.is_dir() {
            for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
                collect(&entry.path(), out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") && !path.ends_with("config/tests.rs")
        {
            out.extend(env_names_read(
                &std::fs::read_to_string(path).unwrap_or_default(),
            ));
        }
    }
    let mut read = Vec::new();
    for entry in std::fs::read_dir(&crates).expect("read crates/") {
        let dir = entry.expect("crates/ entry").path();
        for sub in ["src", "tests", "build.rs", "build"] {
            collect(&dir.join(sub), &mut read);
        }
    }
    let unread: Vec<&&str> = FOREIGN_ENV_NAMES
        .iter()
        .filter(|n| !read.iter().any(|r| r == **n))
        .collect();
    assert!(unread.is_empty(), "no longer read anywhere: {unread:?}");
}

// ── `--set` path validation ──────────────────────────────────────────────────

/// `--set` with a typo'd path is a HARD error with a did-you-mean, never a silent no-op: it was
/// typed for THIS run, so ignoring it would give a wrong result with no second chance to notice.
#[test]
fn dotted_path_setter_rejects_unknown_paths() {
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kernels.vulkan.bda_chunk_elem=2".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    match err {
        ConfigError::UnknownPath { path, suggestion } => {
            assert_eq!(path, "kernels.vulkan.bda_chunk_elem");
            assert_eq!(
                suggestion.as_deref(),
                Some("kernels.vulkan.bda_chunk_elems")
            );
        }
        other => panic!("expected an unknown-path error, got {other:?}"),
    }

    // A KNOWN path with a bad value is a value error, not an unknown-path error.
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kv.slots=banana".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(err, ConfigError::Value { .. }), "{err:?}");

    // A section is not a settable path.
    let mut p = PartialConfig::default();
    assert_eq!(
        p.set_path("kernels.vulkan", "1"),
        Err(SetPathError::Unknown)
    );

    // …and env NAMES are deliberately not accepted: they are not 1:1 with fields.
    assert_eq!(
        p.set_path("INFR_GEMM_WARP", "0"),
        Err(SetPathError::Unknown)
    );
}

/// `--set` reaches the knobs with no dedicated flag, across every value grammar.
#[test]
fn set_path_covers_every_value_grammar() {
    // `device.dev` is set by a lower layer first, so clearing it is observable.
    let cfg = Config::load_from_layers(&[
        file_layer("[device]\ndev = \"vulkan1\"\n"),
        cli_layer(&[
            "kernels.vulkan.gemm_warp=false",   // bool
            "kv.slots=7",                       // usize
            "sampling.temp=0.6",                // f32
            "device.ctx=32k",                   // SizeSpec
            "kv.type_k=q8_0",                   // DType
            "spec.draft=/tmp/draft.gguf",       // PathBuf
            "multi.pipeline=Vulkan0,Vulkan1",   // Vec<usize>
            "device.dev=none",                  // Option<String> → cleared
            "serve.api_keys=hunter2,swordfish", // Option<Vec<String>> → set
        ]),
    ]);
    assert!(!cfg.kernels.vulkan.gemm_warp);
    assert_eq!(cfg.kv.slots, 7);
    assert!((cfg.sampling.temp - 0.6).abs() < 1e-6);
    assert_eq!(cfg.device.ctx, Some(crate::SizeSpec::Bytes(32 * 1024)));
    assert_eq!(cfg.kv.type_k, Some(crate::DType::Q8_0));
    assert_eq!(
        cfg.spec.draft.as_deref(),
        Some(Path::new("/tmp/draft.gguf"))
    );
    assert_eq!(cfg.multi.pipeline.as_deref(), Some(&[0usize, 1][..]));
    assert_eq!(cfg.device.dev, None);
    assert_eq!(
        cfg.serve.api_keys.as_deref(),
        Some(&["hunter2".to_string(), "swordfish".to_string()][..])
    );
}

// ── The file layer announces diagnostics ────────────────────────────────────

/// A `prof.*` / `debug.*` knob turned on by the FILE is announced at startup, naming the file and
/// the fields — otherwise "why is my server printing timings" is unanswerable.
#[test]
fn file_set_diagnostics_are_announced() {
    let layer = file_layer("[prof]\nops = true\n\n[debug]\npoison_uninit = true\n");
    let line = super::announce_file_diagnostics(&layer, Path::new("/etc/infr/config.toml"))
        .expect("a file that enables diagnostics must announce it");
    assert!(line.contains("/etc/infr/config.toml"), "{line}");
    assert!(line.contains("prof.ops = true"), "{line}");
    assert!(line.contains("debug.poison_uninit = true"), "{line}");

    let off = file_layer("[debug]\nbarrier = false\n");
    let line = super::announce_file_diagnostics(&off, Path::new("infr.toml"))
        .expect("a file that turns the barriers off must say so");
    assert!(line.ends_with("debug.barrier = false"), "{line}");

    // A file that touches nothing diagnostic says nothing.
    let quiet = file_layer("[kv]\nslots = 2\n");
    assert_eq!(
        super::announce_file_diagnostics(&quiet, Path::new("infr.toml")),
        None
    );
    // Neither does one that sets a diagnostic knob to its DEFAULT.
    let noop = file_layer("[prof]\nops = false\n");
    assert_eq!(
        super::announce_file_diagnostics(&noop, Path::new("infr.toml")),
        None
    );
}

// ── the TOML schema itself ───────────────────────────────────────────────────

/// The file speaks the POSITIVE field names, and the sections nest exactly like the structs.
#[test]
fn toml_sections_mirror_the_struct_paths() {
    let cfg = Config::load_from_layers(&[file_layer(
        "[device]\n\
         dev = \"vulkan1\"\n\
         ctx = \"32k\"\n\
         \n\
         [kv]\n\
         type_k = \"q8_0\"\n\
         \n\
         [kernels.vulkan]\n\
         bda_chunk_elems = 2\n\
         gemm_warp = false\n\
         \n\
         [kernels.vulkan.tuning]\n\
         rows = false\n\
         \n\
         [multi]\n\
         pipeline = [0, 1]\n",
    )]);
    assert_eq!(cfg.device.dev.as_deref(), Some("vulkan1"));
    assert_eq!(cfg.device.ctx, Some(crate::SizeSpec::Bytes(32 * 1024)));
    assert_eq!(cfg.kv.type_k, Some(crate::DType::Q8_0));
    assert_eq!(cfg.kernels.vulkan.bda_chunk_elems, Some(2));
    assert!(!cfg.kernels.vulkan.gemm_warp);
    assert!(!cfg.kernels.vulkan.tuning.rows);
    assert_eq!(cfg.multi.pipeline.as_deref(), Some(&[0usize, 1][..]));
}

/// `prof.ops` is THE per-op profiling switch, on every backend, and it is reachable three ways.
///
/// Each backend used to have its own: `INFR_PROF2` reached only vulkan, `INFR_PROF_OPS` only the
/// cpu backend, and `INFR_METAL_PROFILE` only metal — so whether
/// `INFR_PROF_OPS=1 infr bench …` profiled anything depended on `--dev`, silently. Any future
/// backend gates on this field (through `infr_core::prof::enabled`, which also ANDs warmup
/// suppression), never on a knob of its own.
#[test]
fn prof_ops_is_the_one_knob_reachable_by_env_set_and_file() {
    let d = Config::default();
    assert!(!d.prof.ops, "diagnostic — off by default");

    // All three layers reach the same field.
    assert!(
        Config::load_from_layers(&[env_layer(&[("INFR_PROF_OPS", "1")])])
            .prof
            .ops
    );
    assert!(
        Config::load_from_layers(&[cli_layer(&["prof.ops=true"])])
            .prof
            .ops
    );
    assert!(
        Config::load_from_layers(&[file_layer("[prof]\nops = true\n")])
            .prof
            .ops
    );
}

/// **Every** `prof.*` knob is reachable by `--set` (and therefore by the TOML file), with the
/// documented spelling. The profiling knobs are the ones people reach for from a shell mid-debug,
/// so a `prof.*` path that only the environment can set is a gap, not a detail.
#[test]
fn every_prof_knob_is_reachable_by_set() {
    let cfg = Config::load_from_layers(&[cli_layer(&[
        "prof.ops=true",
        "prof.op_shapes=true",
        "prof.stages=true",
        "prof.vram=true",
        "prof.diffusion_trace=true",
        "prof.out=/tmp/p.json",
        "prof.metal_device_time=counters",
        "prof.metal_debug=true",
    ])]);
    assert!(cfg.prof.ops);
    assert!(cfg.prof.op_shapes);
    assert!(cfg.prof.stages);
    assert!(cfg.prof.vram);
    assert!(cfg.prof.diffusion_trace);
    assert_eq!(cfg.prof.out.as_deref(), Some(Path::new("/tmp/p.json")));
    assert_eq!(cfg.prof.metal_device_time, MetalDeviceTime::Counters);
    assert!(cfg.prof.metal_debug);
}

/// Metal's device-timing mode is NAMED, not an integer level.
///
/// Its predecessor `INFR_METAL_PROFILE` compared against the exact string literals `"2"` and
/// `"3"`, so `=20` silently meant "profiling on, level unrecognized" rather than "≥ 2" — a footgun
/// the docs had to carry a paragraph about. Named modes remove the class: a value either parses to
/// a mode or does not.
#[test]
fn metal_device_time_is_named_modes_not_a_level() {
    assert_eq!(
        Config::default().prof.metal_device_time,
        MetalDeviceTime::Off
    );

    for (value, want) in [
        ("off", MetalDeviceTime::Off),
        ("flush", MetalDeviceTime::Flush),
        ("counters", MetalDeviceTime::Counters),
        ("COUNTERS", MetalDeviceTime::Counters),
    ] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PROF_METAL_DEVICE_TIME", value)])]);
        assert_eq!(cfg.prof.metal_device_time, want, "{value:?}");
    }

    // The old grammar's trap: a numeric-looking value is not a level. It does not parse to a mode,
    // so it leaves the default rather than turning something half-on.
    for junk in ["2", "3", "20", "banana"] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_PROF_METAL_DEVICE_TIME", junk)])]);
        assert_eq!(
            cfg.prof.metal_device_time,
            MetalDeviceTime::Off,
            "{junk:?} must not select a mode"
        );
    }

    // `--set` is strict where the env layer is lenient (the file/`--set` rule for known keys).
    let mut p = PartialConfig::default();
    assert!(p.set_path("prof.metal_device_time", "2").is_err());
}

/// The migrated set, pinned key by key. A slice flips its own entries AND updates this list, so
/// "which knobs have actually moved" is one diff away and a stray flip cannot ride along
/// unnoticed. Every key below must come back clean from the three R3 greps — its read site
/// takes the value from a `Config`.
#[test]
fn migrated_keys_are_exactly_the_landed_slices() {
    /// S2 — `infr-core`'s own knobs: the `budget` spill knobs, the pager ring, and the `fusion`
    /// escape hatch.
    const S2: &[&str] = &[
        "INFR_KV_OVERFLOW",
        "INFR_KV_OVERFLOW_RESERVE_MIB",
        "INFR_KV_OVERFLOW_VRAM_MIB",
        "INFR_FUSE_ADD",
        "INFR_PAGER_RING",
    ];

    /// S3 — `infr-cpu`: the `kernels.cpu` knobs plus the diagnostics its interpreter
    /// gates. (`kernels.cpu.reference` is on the same struct but has no env key — it was never a
    /// variable, so it is not in `KEYS`.)
    const S3: &[&str] = &[
        "INFR_CPU_MAX_TIER",
        "INFR_CPU_SPINPOOL",
        "INFR_CPU_OP_HASH",
        "INFR_CPU_PREFILL_ROWS",
        "INFR_CPU_PREFILL_SPAN_TOKENS",
        "INFR_CPU_PREFILL_TOKENS",
        "INFR_CPU_REPACK_MIB",
        "INFR_CPU_MAX_SPINS",
        "INFR_MOE_COUNTS_DEBUG",
        "INFR_MOE_COUNTS_DUMP",
    ];

    /// S4 — `infr-llama`'s seam: the whole `kv`, `spec` and `multi` sections, `device.ubatch*`,
    /// `paging.cache` (read ONLY in the seam's placement
    /// binders), the two graph-shape gates, and the seam's own `prof.*` diagnostics.
    ///
    /// NOT here, deliberately: `sampling.*` — the SEAM reads it from `Config` now
    /// (`Sampler::from_cfg`), but `infr-cli`'s model-recommendation bridge
    /// (`set_default_sampling_env` + the DG bench arm) still reads `INFR_TEMP`/`INFR_TOP_K`/
    /// `INFR_TOP_P`/`INFR_SEED`/`INFR_IGNORE_EOS`/`INFR_MAX_NEW` from the environment until S8
    /// deletes it, and `INFR_THINK` is `infr-chat`'s until S7. Likewise `prof.prof`
    /// (`infr-vulkan`'s recorder still reads it) and `kernels.vulkan.{delta_strided, replay,
    /// gpu_pos}` (two-crate knobs — the llama half moved, S5b takes the Vulkan half).
    const S4: &[&str] = &[
        "INFR_CACHE",
        "INFR_DECODE_CHAIN",
        "INFR_PROF_STAGES",
        "INFR_PROF_DIFFUSION_TRACE",
        "INFR_EP_P2P",
        "INFR_EXPERT_PARALLEL",
        "INFR_KV_SLOTS",
        "INFR_KV_TYPE_K",
        "INFR_KV_TYPE_V",
        "INFR_MTP",
        "INFR_GATED_RMSNORM",
        "INFR_GPU_ARGMAX",
        "INFR_GPU_DRAFT_PROB",
        "INFR_GPU_EMBED",
        "INFR_GPU_MTP_ACCEPT",
        "INFR_GPU_SAMPLE",
        "INFR_KV_RING",
        "INFR_MTP_CKPT",
        "INFR_MTP_DRAFT_CHAIN",
        "INFR_MTP_REPRIME",
        "INFR_QKV_FUSE",
        "INFR_PIPELINE",
        "INFR_PIPELINE_P2P",
        "INFR_SPEC_DEBUG",
        "INFR_SPEC_DRAFT",
        "INFR_SPEC_K",
        "INFR_TENSOR_PARALLEL",
        "INFR_TP_P2P",
        "INFR_UBATCH",
        "INFR_UBATCH_PARALLEL",
    ];

    /// S5a — `infr-vulkan`'s CONSTRUCTION-time tier: everything `VulkanBackend::new_with` resolves
    /// once, at device selection / capability probing / allocator setup. The capability maskers
    /// fold into the PROBE (they are NOT `Capabilities` fields and nothing downstream re-reads
    /// them), `device.subgroup_pref` (since removed: an alias of the `device.sg_pref` tuning
    /// parameter) + `device.submit_dispatches` are the last two of the five loud keys, and
    /// `device.dev` reaches `pick_device` as a parameter.
    ///
    /// NOT here, deliberately: `paging.stats` (`INFR_PAGER_STATS`) — the Vulkan pager reads it
    /// from `Config` now, and the rest of the pager plumbing landed in S6; and the
    /// whole recorder/adapter/gemm hot-path tier, which is S5b.
    const S5A: &[&str] = &[
        "INFR_ACT_RECYCLE_MIB",
        "INFR_DEBUG_COOPMAT",
        "INFR_DEV",
        "INFR_FORCE_WAVE64",
        "INFR_COOPMAT",
        "INFR_F16",
        "INFR_I8_DOT",
        "INFR_PIPELINE_CACHE",
        "INFR_PUSH_DESC",
        "INFR_VRAM_GUARD",
        "INFR_POISON_UNINIT",
        "INFR_SUBMIT_DISPATCHES",
        "INFR_PROF_VRAM",
    ];

    /// S5b — `infr-vulkan`'s PER-OP / PER-DISPATCH tier: everything `recorder.rs`, `adapter.rs` and
    /// `kernels/` used to re-read inside a lowering or dispatch path. `Recorder` borrows
    /// `&VulkanCfg` off the backend that created it (R6), and the two MEMOIZED families are hoisted
    /// rather than de-memoized into per-call `getenv`s: the eleven `kernels.vulkan.gemv.*`
    /// keys (was `OnceLock<GemvKnobs>`) come off the borrowed config, and
    /// `kernels.vulkan.bda_chunk_{elems,bytes}` (was two `AtomicU64` cells) become two `Recorder`
    /// fields resolved at construction.
    ///
    /// This also closes the three two-crate knobs (`delta_strided`, `replay`, `gpu_pos` —
    /// the `infr-llama` halves moved in S4) and `prof.prof`, which S4 had to leave behind.
    ///
    /// NOT here, deliberately: `paging.stats` (`INFR_PAGER_STATS`) — the pager still
    /// reads the environment until S6; `prof.profile_out` (`infr-prof-rt`) and `debug.chat`
    /// (`infr-chat`) are S7.
    const S5B: &[&str] = &[
        "INFR_BDA_CHUNK_BYTES",
        "INFR_BDA_CHUNK_ELEMS",
        "INFR_DEBUG_BDA_CHUNK",
        "INFR_DEBUG_WIDE_DISPATCH",
        "INFR_DELTA_STRIDED",
        "INFR_F8_PREPACK",
        "INFR_FULL_BARRIER",
        "INFR_I8_ROW_SCALE",
        "INFR_KV_INLINE",
        "INFR_MMV_DECODE",
        "INFR_BARRIER",
        "INFR_ATTN_HD_SPEC",
        "INFR_F32_MROW",
        "INFR_F32_V4",
        "INFR_GEMM_WARP",
        "INFR_GPU_POS",
        "INFR_MMQ_FALLBACK",
        "INFR_MMV",
        "INFR_MMV_M4",
        "INFR_MMV_O4",
        "INFR_MOE_SM_POOL",
        "INFR_MROW",
        "INFR_MROW16",
        "INFR_NC_FA",
        "INFR_PROF_OPS",
        "INFR_PROF_OP_SHAPES",
        "INFR_SEAM_REPLAY",
    ];

    /// S6 — `infr-metal` (20). The backend is now `INFR_*`-free.
    ///
    /// Metal: `MetalBackend::new_with(cfg)`, and the executor (`exec.rs` and `exec/`) reads
    /// `self.metal()` (a borrow of the backend's `Config`) at each selector. Most are on-by-default
    /// kernel switches; `INFR_METAL_DELTANET`/`INFR_METAL_MOE` are a
    /// read-both-ways pair collapsed onto ONE positive field each; `INFR_METAL_PROFILE` is the
    /// three-derived-boolean literal grammar (`is_ok()` / `== "2"` / `== "3"`), NOT an int level.
    ///
    /// `INFR_PAGER_STATS` is here at last: S5a moved the Vulkan pager.
    const S6: &[&str] = &[
        "INFR_METAL_LMHEAD_MRV",
        "INFR_METAL_DELTANET",
        "INFR_METAL_MOE",
        "INFR_METAL_BF16_CMM",
        "INFR_METAL_BF16_NATIVE",
        "INFR_METAL_BF16_RT",
        "INFR_METAL_CONV1D_PAR",
        "INFR_METAL_DN_GATE_PREP",
        "INFR_METAL_DN_NORM_PREP",
        "INFR_METAL_F16_CMM",
        "INFR_METAL_F16_NATIVE",
        "INFR_METAL_F16_RT",
        "INFR_METAL_F32_CMM",
        "INFR_METAL_F32_NATIVE",
        "INFR_METAL_F32_RT",
        "INFR_METAL_KQUANT_NATIVE",
        "INFR_METAL_Q5K_RT",
        "INFR_METAL_RMSNORM_VEC4",
        "INFR_PROF_METAL_DEVICE_TIME",
        "INFR_PROF_METAL_DEBUG",
        "INFR_PAGER_STATS",
    ];

    /// S7 — the last four crates. `device.ctx` moved to the session-backed chats (`chat/mod.rs`'s
    /// `cfg_ctx`/`cfg_ctx_spec` + the diffusion chat's own copy); `sampling.think` and
    /// `debug.chat` to `infr-chat`'s renderer, which now takes the `&Config` its callers own;
    /// `prof.profile_out` is PUSHED into `infr-prof-rt` at startup (its report runs from a C
    /// `atexit` hook with nothing to borrow); `serve.*` moved onto `AppState`.
    ///
    /// NOT here: `INFR_DIFFUSION_VISUAL`, which goes to a plain clap flag rather than to
    /// `Config` — it stays in `manifest::NOT_MIGRATED`.
    ///
    /// `INFR_REQUEST_TIMEOUT_SECS` and `INFR_SERVE_STATS_SECS` were never migrated — both were BORN
    /// on `Config`, after the campaign, and their only read site is `infr-server`. A knob with no
    /// legacy `std::env::var` site is still `migrated` (the flag means "the read site takes the
    /// value from a `Config`", which is trivially true), so it has to be listed in some slice or
    /// this test fails. They join the slice that owns their section — `serve.*` is S7's — rather
    /// than growing a ninth, empty-by-construction one for post-campaign additions.
    const S7: &[&str] = &[
        "INFR_API_KEYS",
        "INFR_CTX",
        "INFR_DEBUG_CHAT",
        "INFR_SERVE_MAX_REPLY_TOKENS",
        "INFR_THINK",
        "INFR_PROF_OUT",
        "INFR_REQUEST_TIMEOUT_SECS",
        "INFR_SERVE_STATS_SECS",
    ];

    /// S8 — the CLI's own transitional bridge, and with it the LAST unmigrated knob. The six
    /// `sampling.*` keys had migrated READ sites since S4; what kept them `pending` was
    /// `infr-cli`, which re-published the resolved values into the process environment
    /// (`publish_transitional_env`) so that `apply_model_sampling_defaults` could probe
    /// `std::env::var(..).is_ok()` to decide whether a layer had specified them. S8 threads the
    /// `specified` `PartialConfig` down from `main()` instead, and deletes the publication.
    ///
    /// With this list, EVERY key in `KEYS` is migrated — which is what
    /// `no_infr_env_reads_outside_the_config_layer` enforces against the tree.
    const S8: &[&str] = &[
        "INFR_IGNORE_EOS",
        "INFR_MAX_NEW",
        "INFR_SEED",
        "INFR_TEMP",
        "INFR_TOP_K",
        "INFR_TOP_P",
    ];

    /// Keys added AFTER the migration campaign finished. There is no transitional half for these:
    /// they were born reading `Config` (R3), so they are `migrated` from
    /// their first commit and this list exists only to keep the count honest.
    const POST_MIGRATION: &[&str] = &[
        "INFR_DRAM_CACHE",
        "INFR_DRAM_BYPASS",
        "INFR_GPU_WAIT_TIMEOUT_MS",
        "INFR_LAYER_MAJOR",
        "INFR_PULL_JOBS",
        "INFR_ROPE_SCALING",
        "INFR_ROPE_SCALE",
        "INFR_ROPE_YARN_ORIG_CTX",
        "INFR_PAGER_TRACE",
        "INFR_TUNE",
        "INFR_TUNE_DISABLE",
        "INFR_TUNE_FILE",
        "INFR_TUNE_ROWS",
        "INFR_SERVE_ALLOWED_HOSTS",
        "INFR_SERVE_SSE_KEEPALIVE_SECS",
        "INFR_SERVE_MAX_BODY_BYTES",
        "INFR_SERVE_PREFIX_CACHE_PER_KEY",
        "INFR_MAX_VRAM",
    ];

    let mut got: Vec<&str> = KEYS.iter().filter(|k| k.migrated).map(|k| k.env).collect();
    got.sort_unstable();
    let mut want: Vec<&str> = S2
        .iter()
        .chain(S3)
        .chain(S4)
        .chain(S5A)
        .chain(S5B)
        .chain(S6)
        .chain(S7)
        .chain(S8)
        .chain(POST_MIGRATION)
        .copied()
        .collect();
    want.sort_unstable();
    assert_eq!(
        got, want,
        "the manifest's `migrated` set drifted from the slices that landed — flip an entry and \
         list it here in the SAME commit"
    );
}

// ── kernels.vulkan.tune / tuning ─────────────────────────────────────────────

/// The tuning map is reachable three ways — a `[kernels.vulkan.tune]` table (flat quoted keys or
/// nested tables), `INFR_TUNE`, and `--set kernels.vulkan.tune.<key>` — and each entry carries the
/// layer it came from. Folding keeps every layer's entries, lowest layer first.
#[test]
fn tune_map_reaches_every_layer_with_its_level() {
    use super::TuneLevel;
    let file = file_layer(
        "[kernels.vulkan.tune]\n\"gemv_sg.rows\" = 4\n\"mmv_mw.decode_int8@q4_k\" = false\n\
         [kernels.vulkan.tune.moe]\nsmall_m = 16\n",
    );
    let env = env_layer(&[("INFR_TUNE", "attn_flash.splits=2, moe.small_m=4")]);
    let cli = cli_layer(&["kernels.vulkan.tune.attn_canvas.chunks=5"]);
    let cfg = Config::load_from_layers(&[file, env, cli]);
    let got: Vec<(&str, &str, TuneLevel)> = cfg
        .kernels
        .vulkan
        .tune
        .entries
        .iter()
        .map(|e| (e.key.as_str(), e.value.as_str(), e.level))
        .collect();
    assert_eq!(
        got,
        vec![
            ("gemv_sg.rows", "4", TuneLevel::Config),
            ("mmv_mw.decode_int8@q4_k", "false", TuneLevel::Config),
            ("moe.small_m", "16", TuneLevel::Config),
            ("attn_flash.splits", "2", TuneLevel::Env),
            ("moe.small_m", "4", TuneLevel::Env),
            ("attn_canvas.chunks", "5", TuneLevel::Cli),
        ]
    );
}

/// The removed `INFR_CPU_MATH_TIER` (never released; `kernels.cpu.max_tier` replaced it) is not
/// read, as no removed `INFR_*` key is (the env policy: no aliases, no warnings): setting it,
/// even to a valid tier, specifies nothing. Turns red if an alias for it reappears.
#[test]
fn removed_math_tier_env_is_not_read() {
    for v in ["baseline", "avx2", "nonsense"] {
        assert!(
            env_layer(&[("INFR_CPU_MATH_TIER", v)]).is_empty(),
            "INFR_CPU_MATH_TIER={v} was read"
        );
    }
}

/// Hold removed spellings unread in every layer: each of `envs`, set to `""`, `"0"`, `"1"` or the
/// value it took when it was read, specifies nothing; `--set <path>=<value>` refuses each of `sets`
/// as an unknown path; and a config file setting it ignores the key with the unknown-key warning
/// (naming the key, or the section above it once no key is left there).
fn assert_not_read(envs: &[(&str, &str)], sets: &[(&str, &str)]) {
    for (env, sample) in envs {
        for v in ["", "0", "1", sample] {
            assert!(env_layer(&[(env, v)]).is_empty(), "{env}={v} was read");
        }
    }
    for (path, value) in sets {
        let err = cli::parse_reporting(&ConfigOverrides {
            sets: vec![format!("{path}={value}")],
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            matches!(&err, ConfigError::UnknownPath { path: p, .. } if p == path),
            "--set {path}: {err:?}"
        );
        let (table, key) = path.rsplit_once('.').expect("a dotted path");
        let (layer, warnings) = file::parse_str(
            &format!(
                "[{table}]
{key} = {value}
"
            ),
            Path::new("infr.toml"),
        )
        .expect("an unknown key is a warning, not an error");
        assert!(layer.is_empty(), "{path} was read from a file");
        let named = match &warnings[..] {
            [w] => w.split('`').nth(1).filter(|_| w.contains("unknown key `")),
            _ => None,
        };
        assert!(
            named.is_some_and(|n| *path == n || path.starts_with(&format!("{n}."))),
            "{path}: {warnings:?}"
        );
    }
}

/// The variables and keys that stated the negative, with `INFR_FULLBARRIER`, are not read in any
/// layer. Turns red if an alias for one reappears.
#[test]
fn removed_negative_switch_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_NO_COOPMAT", "1"),
            ("INFR_NO_F16", "1"),
            ("INFR_NO_GEMM_WARP", "1"),
            ("INFR_NO_MMQ_FALLBACK", "1"),
            ("INFR_NO_MMV", "1"),
            ("INFR_NO_MMV_M4", "1"),
            ("INFR_NO_MMV_O4", "1"),
            ("INFR_NO_MROW", "1"),
            ("INFR_NO_MROW16", "1"),
            ("INFR_NO_F32_MROW", "1"),
            ("INFR_NO_F32_V4", "1"),
            ("INFR_NO_NC_FA", "1"),
            ("INFR_NO_PUSH_DESC", "1"),
            ("INFR_NO_PIPELINE_CACHE", "1"),
            ("INFR_NO_GPU_POS", "1"),
            ("INFR_NO_FUSE_ADD", "1"),
            ("INFR_NO_KV_RING", "1"),
            ("INFR_NO_QKV_FUSE", "1"),
            ("INFR_NO_GATED_RMSNORM", "1"),
            ("INFR_NO_MTP_CKPT", "1"),
            ("INFR_NO_MTP_REPRIME", "1"),
            ("INFR_NO_MTP_DRAFT_CHAIN", "1"),
            ("INFR_NO_GPU_DRAFT_PROB", "1"),
            ("INFR_NO_GPU_MTP_ACCEPT", "1"),
            ("INFR_NO_GPU_ARGMAX", "1"),
            ("INFR_NO_GPU_SAMPLE", "1"),
            ("INFR_NO_GPU_EMBED", "1"),
            ("INFR_NO_THINK", "1"),
            ("INFR_NO_VRAM_GUARD", "1"),
            ("INFR_NO_MOE_SM_POOL", "1"),
            ("INFR_METAL_NO_F16_NATIVE", "1"),
            ("INFR_METAL_NO_F32_NATIVE", "1"),
            ("INFR_METAL_NO_BF16_NATIVE", "1"),
            ("INFR_METAL_NO_F16_CMM", "1"),
            ("INFR_METAL_NO_BF16_CMM", "1"),
            ("INFR_METAL_NO_F32_CMM", "1"),
            ("INFR_METAL_NO_F16_RT", "1"),
            ("INFR_METAL_NO_BF16_RT", "1"),
            ("INFR_METAL_NO_F32_RT", "1"),
            ("INFR_METAL_NO_KQUANT_NATIVE", "1"),
            ("INFR_METAL_NO_Q5K_RT", "1"),
            ("INFR_METAL_NO_RMSNORM_VEC4", "1"),
            ("INFR_METAL_NO_CONV1D_PAR", "1"),
            ("INFR_METAL_NO_DN_GATE_PREP", "1"),
            ("INFR_METAL_NO_DN_NORM_PREP", "1"),
            ("INFR_NO_I8DOT", "1"),
            ("INFR_NO_ATTN_HD", "1"),
            ("INFR_METAL_NODELTA", "1"),
            ("INFR_METAL_NOMOE", "1"),
            ("INFR_CPU_NO_SPINPOOL", "1"),
            ("INFR_TUNE_NO_ROWS", "1"),
            ("INFR_SEAM_NO_REPLAY", "1"),
            ("INFR_NOBARRIER", "1"),
            ("INFR_TOL_NO_REPLAY", "1"),
            ("INFR_L4_NOBOS", "1"),
            ("INFR_FULLBARRIER", "1"),
        ],
        &[
            ("sampling.no_think", "true"),
            ("debug.no_barrier", "true"),
            ("kernels.vulkan.no_replay", "true"),
            ("kernels.vulkan.no_vram_guard", "true"),
            ("kernels.vulkan.no_attn_hd_spec", "true"),
            ("kernels.vulkan.no_moe_sm_pool", "true"),
        ],
    );
}

/// The names that lacked a unit or did not say they were ceilings.
/// Turns red if an alias for one of them reappears.
#[test]
fn removed_unit_and_ceiling_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_VRAM_LIMIT", "1"),
            ("INFR_MAX_TOKENS_CAP", "1"),
            ("INFR_CPU_SPIN", "1"),
            ("INFR_CPU_PREFILL_SPAN", "1"),
            ("INFR_WDDM_PROBE_HOLD_S", "1"),
            ("INFR_WDDM_PROBE_WAIT_S", "1"),
        ],
        &[
            ("kernels.vulkan.vram_limit", "\"4g\""),
            ("serve.max_tokens_cap", "4096"),
            ("kernels.cpu.spin", "4"),
            ("kernels.cpu.prefill_span", "512"),
            ("paging.early_submit", "1"),
            ("kernels.metal.lmhead_mrv_uncapped", "true"),
        ],
    );
}

/// The transport variables that named the host path their value turned on.
/// Turns red if an alias for one of them reappears.
#[test]
fn removed_host_transport_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_PIPELINE_HOST", "1"),
            ("INFR_TP_HOST", "1"),
            ("INFR_EP_HOST", "1"),
        ],
        &[],
    );
}

/// The settings that held MiB under an `_mb` name.
/// Turns red if an alias for one of them reappears.
#[test]
fn removed_mb_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_KV_OVERFLOW_VRAM_MB", "1"),
            ("INFR_KV_OVERFLOW_RESERVE_MB", "1"),
            ("INFR_ACT_RECYCLE_MB", "1"),
            ("INFR_CPU_REPACK_MB", "1"),
        ],
        &[
            ("kv.overflow_vram_mb", "512"),
            ("kv.overflow_reserve_mb", "128"),
            ("kernels.vulkan.act_recycle_mb", "128"),
            ("kernels.cpu.repack_mb", "128"),
        ],
    );
}

/// Every run that reads the environment layer says it, the test and gate harnesses among them,
/// which install no subscriber: once per process, on stderr.
#[test]
fn reading_the_environment_layer_warns_once_without_a_subscriber() {
    const SELF: &str = "reading_the_environment_layer_warns_once_without_a_subscriber";
    if std::env::var_os("INFR_TEST_UNKNOWN_ENV_CHILD").is_some() {
        for _ in 0..2 {
            super::ConfigLayer::env().expect("env layer");
        }
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let mut cmd = std::process::Command::new(exe);
    cmd.args([SELF, "--nocapture"])
        .env("INFR_TEST_UNKNOWN_ENV_CHILD", "1")
        .env("INFR_NO_COOPMAT", "1")
        .stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().expect("spawn child test");
    assert!(out.status.success(), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let line = "warning: INFR_NO_COOPMAT is not a setting infr knows; it is ignored";
    assert_eq!(stderr.matches(line).count(), 1, "{stderr}");
}

/// The startup warning names what nothing reads, a removed spelling among them, and nothing else.
#[test]
fn only_a_variable_nothing_reads_is_reported_unknown() {
    let set = |names: &[&str]| super::unknown_env_names(names.iter().map(std::ffi::OsString::from));
    for key in KEYS {
        assert_eq!(set(&[key.env]), Vec::<String>::new());
    }
    for (name, _) in NOT_MIGRATED {
        assert_eq!(set(&[name]), Vec::<String>::new());
    }
    assert_eq!(
        set(&[
            "PATH",
            "INFR_NO_MMV",
            "INFR_MMV",
            "INFR_TEST_MODEL",
            "INFR_CM_8X8"
        ]),
        ["INFR_CM_8X8", "INFR_NO_MMV"]
    );
}

/// The removed `kernels.vulkan.dp4a_kq` and its `INFR_NO_DP4A_KQ` (never released; the tuning
/// parameter `gemm.dp4a_kq` replaced them) are not read in any layer. Turns red if an alias for
/// either reappears.
#[test]
fn removed_dp4a_kq_spellings_are_not_read() {
    assert_not_read(
        &[("INFR_NO_DP4A_KQ", "1")],
        &[("kernels.vulkan.dp4a_kq", "false")],
    );
}

/// The removed aliases of tuning parameters that no release had — `kernels.vulkan.i8cm_kq`
/// (`INFR_NO_I8CM_KQ`), `kq_fma_gemv` (`INFR_KQ_FMA_GEMV`), `mmv_q4k_meta` (`INFR_MMV_Q4K_META`)
/// and `gfx_queue` (`INFR_GFX_QUEUE`) — are not read in any layer. Turns red if an alias for one
/// reappears.
#[test]
fn removed_unreleased_tuning_aliases_are_not_read() {
    assert_not_read(
        &[
            ("INFR_NO_I8CM_KQ", "1"),
            ("INFR_KQ_FMA_GEMV", "1"),
            ("INFR_MMV_Q4K_META", "1"),
            ("INFR_GFX_QUEUE", "1"),
        ],
        &[
            ("kernels.vulkan.i8cm_kq", "false"),
            ("kernels.vulkan.kq_fma_gemv", "true"),
            ("kernels.vulkan.mmv_q4k_meta", "true"),
            ("kernels.vulkan.gfx_queue", "true"),
        ],
    );
}

/// The removed `kernels.vulkan.mmv_mw_warps` and its `INFR_MMV_MW_WARPS` (shipped in v0.3.0 and
/// removed after it; the alias of the tuning parameter `mmv_mw.warps`, removed since) are not read
/// in any layer. Turns red if an alias for either reappears.
#[test]
fn removed_mmv_mw_warps_spellings_are_not_read() {
    assert_not_read(
        &[("INFR_MMV_MW_WARPS", "4")],
        &[("kernels.vulkan.mmv_mw_warps", "4")],
    );
}

/// The removed `kernels.vulkan.mmv_mw` and its `INFR_MMV_MW` (shipped in v0.3.0 and removed after
/// it; the tuning parameter `mmv_mw.decode_int8@<format>` replaced them) are not read in any
/// layer. Turns red if either reappears.
#[test]
fn removed_mmv_mw_spellings_are_not_read() {
    assert_not_read(
        &[("INFR_MMV_MW", "0")],
        &[("kernels.vulkan.mmv_mw", "false")],
    );
}

/// The removed `kernels.vulkan.i8_coopmat` and `kernels.vulkan.mmv_fuse_quant` and their
/// `INFR_I8_COOPMAT` and `INFR_MMV_FUSE_QUANT` (shipped in v0.4.0 and removed after it; the tuning
/// parameters `gemm.i8_coopmat_q8` and `mmv_mw.fuse_quant` replaced them) are not read in any
/// layer. Turns red if any of them reappears.
#[test]
fn removed_i8_coopmat_and_mmv_fuse_quant_spellings_are_not_read() {
    assert_not_read(
        &[("INFR_I8_COOPMAT", "1"), ("INFR_MMV_FUSE_QUANT", "1")],
        &[
            ("kernels.vulkan.i8_coopmat", "true"),
            ("kernels.vulkan.mmv_fuse_quant", "true"),
        ],
    );
}

/// The removed `kernels.vulkan.coopmat_8x8` and its `INFR_CM_8X8` (shipped since v0.1.0 and
/// removed after v0.4.0; the tuning parameter `gemm.cm8` replaced them) are not read in any layer.
/// Turns red if either reappears.
#[test]
fn removed_coopmat_8x8_spellings_are_not_read() {
    assert_not_read(
        &[("INFR_CM_8X8", "1")],
        &[("kernels.vulkan.coopmat_8x8", "true")],
    );
}

/// The removed `kernels.vulkan.attn_decode` (`INFR_NO_ATTN_DECODE`) and
/// `kernels.vulkan.mrows_attn` (`INFR_NO_MROWS_ATTN` / `INFR_MROWS_ATTN`), shipped since v0.1.0 and
/// removed after v0.4.0 (the tuning parameters `attn_decode.enabled` and `attn_mrows.mode`
/// replaced them), are not read in any layer. Turns red if any of them reappears.
#[test]
fn removed_attn_decode_and_mrows_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_NO_ATTN_DECODE", "1"),
            ("INFR_NO_MROWS_ATTN", "1"),
            ("INFR_MROWS_ATTN", "1"),
        ],
        &[
            ("kernels.vulkan.attn_decode", "false"),
            ("kernels.vulkan.mrows_attn", "true"),
        ],
    );
}

/// The kernel switches kept beside the Vulkan tuning parameters that replaced them —
/// `kernels.vulkan.gemm_wide_tile`, `gemm_direct_a`, `small_bm`, `bm16`, `flash_stage`,
/// `flash_dequant`, `flash_warp`, `qk_warp`, `pv_warp`, `mla_sg` and `kv.coopmat_bda`, with their
/// variables (shipped since v0.1.0, removed after v0.4.0) — are not read in any layer. Turns red
/// if any of them reappears.
#[test]
fn removed_tuned_kernel_switch_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_GEMM_WIDE_TILE", "1"),
            ("INFR_GEMM_DIRECT_A", "1"),
            ("INFR_NO_SMALL_BM", "1"),
            ("INFR_NO_BM16", "1"),
            ("INFR_FLASH_STAGE", "1"),
            ("INFR_FLASH_DEQUANT", "1"),
            ("INFR_NO_FLASH_WARP", "1"),
            ("INFR_NO_QK_WARP", "1"),
            ("INFR_NO_PV_WARP", "1"),
            ("INFR_NO_MLA_SG", "1"),
            ("INFR_KV_COOPMAT_BDA", "1"),
        ],
        &[
            ("kernels.vulkan.gemm_wide_tile", "true"),
            ("kernels.vulkan.gemm_direct_a", "true"),
            ("kernels.vulkan.small_bm", "false"),
            ("kernels.vulkan.bm16", "false"),
            ("kernels.vulkan.flash_stage", "true"),
            ("kernels.vulkan.flash_dequant", "true"),
            ("kernels.vulkan.flash_warp", "false"),
            ("kernels.vulkan.qk_warp", "false"),
            ("kernels.vulkan.pv_warp", "false"),
            ("kernels.vulkan.mla_sg", "false"),
            ("kv.coopmat_bda", "true"),
        ],
    );
}

/// The removed `kernels.vulkan.dn_chunk_scan`, `dn_chunk` and `dn_split` and their
/// `INFR_DN_CHUNK_SCAN`, `INFR_NO_DN_CHUNK` and `INFR_NO_DN_SPLIT` (shipped in v0.4.0 and removed
/// after it; the tuning parameter `deltanet.prefill_mode` replaced them) are not read in any
/// layer. Turns red if any of them reappears.
#[test]
fn removed_dn_switch_spellings_are_not_read() {
    assert_not_read(
        &[
            ("INFR_DN_CHUNK_SCAN", "1"),
            ("INFR_NO_DN_CHUNK", "1"),
            ("INFR_NO_DN_SPLIT", "1"),
        ],
        &[
            ("kernels.vulkan.dn_chunk_scan", "false"),
            ("kernels.vulkan.dn_chunk", "false"),
            ("kernels.vulkan.dn_split", "false"),
        ],
    );
}

/// The removed aliases of tuning parameters that v0.3.0 shipped — `device.subgroup_pref`
/// (`INFR_SG`), the `[kernels.vulkan.gemv]` group (the `INFR_GEMV_*` and `INFR_NO_GEMV_*`
/// variables), and `kernels.vulkan.moe_small_m`, `canvas_chunk_n`, `flash_splits`, `flash_bm32`,
/// `flash_min_rows` and `pv_splits` with their variables — are not read in any layer. Turns red if
/// an alias for one reappears.
#[test]
fn removed_shipped_tuning_aliases_are_not_read() {
    assert_not_read(
        &[
            ("INFR_SG", "16"),
            ("INFR_NO_GEMV_RM", "1"),
            ("INFR_GEMV_RM", "4"),
            ("INFR_GEMV_RM_MAXOUT", "16384"),
            ("INFR_GEMV_RM_MINOUT", "1024"),
            ("INFR_NO_GEMV_SG", "1"),
            ("INFR_NO_GEMV_ID_SG", "1"),
            ("INFR_GEMV_SG_MINOUT", "1024"),
            ("INFR_GEMV_SG_MAXOUT", "4096"),
            ("INFR_GEMV_SG_NR", "4"),
            ("INFR_NO_GEMV_REG", "1"),
            ("INFR_GEMV_VARIANT", "rm"),
            ("INFR_MOE_SMALL_M", "16"),
            ("INFR_CANVAS_CHUNK_N", "5"),
            ("INFR_FLASH_SPLITS", "2"),
            ("INFR_FLASH_BM", "32"),
            ("INFR_FLASH_MIN_ROWS", "8"),
            ("INFR_PV_SPLITS", "2"),
        ],
        &[
            ("device.subgroup_pref", "16"),
            ("kernels.vulkan.gemv.no_rm", "true"),
            ("kernels.vulkan.gemv.rm", "4"),
            ("kernels.vulkan.gemv.rm_maxout", "9000"),
            ("kernels.vulkan.gemv.rm_minout", "1000"),
            ("kernels.vulkan.gemv.no_sg", "true"),
            ("kernels.vulkan.gemv.no_id_sg", "true"),
            ("kernels.vulkan.gemv.sg_minout", "512"),
            ("kernels.vulkan.gemv.sg_maxout", "4096"),
            ("kernels.vulkan.gemv.sg_nr", "4"),
            ("kernels.vulkan.gemv.variant", "\"sg\""),
            ("kernels.vulkan.moe_small_m", "16"),
            ("kernels.vulkan.canvas_chunk_n", "5"),
            ("kernels.vulkan.flash_splits", "2"),
            ("kernels.vulkan.flash_bm32", "true"),
            ("kernels.vulkan.flash_min_rows", "8"),
            ("kernels.vulkan.pv_splits", "2"),
        ],
    );
}

/// The removed `kv.force_q8` and its `INFR_KV_Q8` (shipped in v0.3.0 and removed after it; the
/// alias of a q8_0 fallback for each KV side `kv.type_k` / `kv.type_v` left unnamed) are not read
/// in any layer. Turns red if an alias for either reappears.
#[test]
fn removed_kv_force_q8_spellings_are_not_read() {
    assert_not_read(&[("INFR_KV_Q8", "1")], &[("kv.force_q8", "true")]);
}

/// `kernels.cpu.max_tier` takes a tier name in every layer and refuses anything else at load
/// time, as a config error naming the key, rather than letting a typo silently run the widest
/// tier. Turns red if the `SimdTier` value grammar accepts an unknown name.
#[test]
fn max_tier_is_checked_at_load() {
    use crate::simd::SimdTier;
    let ok = file::parse_str(
        "[kernels.cpu]
max_tier = \"AVX2\"
",
        Path::new("infr.toml"),
    )
    .expect("a tier name")
    .0;
    assert_eq!(ok.kernels.cpu.max_tier, Some(Some(SimdTier::Avx2)));
    // Every architecture's names load on every architecture: one file serves both.
    let arm = file::parse_str(
        "[kernels.cpu]
max_tier = \"dotprod\"
",
        Path::new("infr.toml"),
    )
    .expect("a tier name")
    .0;
    assert_eq!(arm.kernels.cpu.max_tier, Some(Some(SimdTier::Dotprod)));
    let err = file::parse_str(
        "[kernels.cpu]
max_tier = \"avx3\"
",
        Path::new("infr.toml"),
    )
    .unwrap_err();
    match err {
        ConfigError::Value { path, message } => {
            assert_eq!(path, "kernels.cpu.max_tier");
            assert!(
                message.contains("scalar, avx2, avx512, avx512vnni, dotprod"),
                "{message}"
            );
        }
        other => panic!("expected a value error, got {other:?}"),
    }
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kernels.cpu.max_tier=sse9".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(
        matches!(&err, ConfigError::Value { path, .. } if path == "kernels.cpu.max_tier"),
        "{err:?}"
    );
    let err = try_env_layer(&[("INFR_CPU_MAX_TIER", "avx3")]).unwrap_err();
    assert!(
        matches!(
            err,
            ConfigError::Env {
                key: "INFR_CPU_MAX_TIER",
                ..
            }
        ),
        "{err:?}"
    );
    assert_eq!(
        env_layer(&[("INFR_CPU_MAX_TIER", "scalar")])
            .kernels
            .cpu
            .max_tier,
        Some(Some(SimdTier::Scalar))
    );
}

/// `kernels.cpu.packed_tile` takes a width the packed GEMM is built for, from the file and the
/// command line, and refuses any other at load time as a config error naming the key. Turns red
/// if the `PackedTile` value grammar accepts a width with no kernel.
#[test]
fn packed_tile_is_checked_at_load() {
    use super::PackedTile;
    for t in PackedTile::ALL {
        let ok = file::parse_str(
            &format!(
                "[kernels.cpu]
packed_tile = {t}
"
            ),
            Path::new("infr.toml"),
        )
        .expect("a tile width")
        .0;
        assert_eq!(ok.kernels.cpu.packed_tile, Some(Some(t)));
    }
    let err = file::parse_str(
        "[kernels.cpu]
packed_tile = 5
",
        Path::new("infr.toml"),
    )
    .unwrap_err();
    match err {
        ConfigError::Value { path, message } => {
            assert_eq!(path, "kernels.cpu.packed_tile");
            assert!(message.contains("4, 6, 8"), "{message}");
        }
        other => panic!("expected a value error, got {other:?}"),
    }
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kernels.cpu.packed_tile=16".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(
        matches!(&err, ConfigError::Value { path, .. } if path == "kernels.cpu.packed_tile"),
        "{err:?}"
    );
}

/// A malformed key or value is refused at the layer: loudly from the environment and the command
/// line, as a value error from the file. (Whether the parameter EXISTS is the Vulkan resolver's
/// call — it owns the list.)
#[test]
fn tune_key_shape_is_checked() {
    for bad in [
        "nodot=1",
        "Gemv.rows=1",
        "gemv.rows@=1",
        "gemv.rows=",
        "gemv.rows",
    ] {
        let err = try_env_layer(&[("INFR_TUNE", bad)]).unwrap_err();
        assert!(
            matches!(
                err,
                ConfigError::Env {
                    key: "INFR_TUNE",
                    ..
                }
            ),
            "{bad}: {err:?}"
        );
    }
    let err = cli::parse_reporting(&ConfigOverrides {
        sets: vec!["kernels.vulkan.tune.gemv=4".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(err, ConfigError::Value { .. }), "{err:?}");
    assert!(file::parse_str(
        "[kernels.vulkan.tune]\n\"Bad.key\" = 1\n",
        Path::new("infr.toml")
    )
    .is_err());
    // A well-formed key for a parameter that does not exist passes here.
    assert!(try_env_layer(&[("INFR_TUNE", "no_such.param=1")]).is_ok());
}

/// [`TuneMap::pin`] appends a [`TuneLevel::Code`] entry, the level above every config layer, after
/// whatever the layers set, and leaves their entries as they were.
#[test]
fn a_code_pin_is_the_highest_level_and_appends() {
    use super::{TuneLevel, TuneMap};
    let mut cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_TUNE", "gemm_i8cm_kq.enabled=true")]),
        cli_layer(&["kernels.vulkan.tune.gemm_i8cm_kq.enabled=true"]),
    ]);
    cfg.kernels.vulkan.tune.pin("gemm_i8cm_kq.enabled", "false");
    let got: Vec<(&str, &str, TuneLevel)> = cfg
        .kernels
        .vulkan
        .tune
        .entries
        .iter()
        .map(|e| (e.key.as_str(), e.value.as_str(), e.level))
        .collect();
    assert_eq!(
        got,
        [
            ("gemm_i8cm_kq.enabled", "true", TuneLevel::Env),
            ("gemm_i8cm_kq.enabled", "true", TuneLevel::Cli),
            ("gemm_i8cm_kq.enabled", "false", TuneLevel::Code),
        ]
    );
    assert!(TuneLevel::Code > TuneLevel::Cli);
    let mut map = TuneMap::default();
    map.pin("a.b", "1");
    assert!(!map.is_empty());
}

/// A layer that sets no tuning key gets no tuning map from being stamped, and an empty layer stays
/// empty.
#[test]
fn a_layer_without_tuning_keys_has_no_tuning_map() {
    assert!(env_layer(&[("INFR_MMV", "0")])
        .kernels
        .vulkan
        .tune
        .is_none());
    assert!(env_layer(&[]).is_empty());
}

/// The switches whose key once stated the negative: each is on by default, both values arrive
/// from the file, the variable and `--set`, and each layer can undo the one below it.
#[test]
fn positive_switches_take_both_values_from_every_layer() {
    for (path, env) in [
        ("sampling.think", "INFR_THINK"),
        ("kernels.vulkan.attn_hd_spec", "INFR_ATTN_HD_SPEC"),
        ("kernels.vulkan.vram_guard", "INFR_VRAM_GUARD"),
        ("kernels.vulkan.moe_sm_pool", "INFR_MOE_SM_POOL"),
        ("kernels.vulkan.replay", "INFR_SEAM_REPLAY"),
        ("debug.barrier", "INFR_BARRIER"),
    ] {
        let got = |layers: &[PartialConfig]| Config::load_from_layers(layers).path_value(path);
        assert_eq!(got(&[]).as_deref(), Some("true"), "{path}: default");
        let (section, key) = path.rsplit_once('.').expect("a section and a key");
        for (on, digit) in [(false, "0"), (true, "1")] {
            let want = on.to_string();
            let file = file_layer(&format!("[{section}]\n{key} = {on}\n"));
            assert_eq!(got(&[file]), Some(want.clone()), "{path}: file {on}");
            let other = file_layer(&format!("[{section}]\n{key} = {}\n", !on));
            assert_eq!(
                got(&[other.clone(), env_layer(&[(env, digit)])]),
                Some(want.clone()),
                "{env}={digit} over the file"
            );
            let (cli, warnings) = cli::parse_reporting(&ConfigOverrides {
                sets: vec![format!("{path}={on}")],
                ..Default::default()
            })
            .expect("--set");
            assert!(warnings.is_empty(), "{warnings:?}");
            assert_eq!(got(&[other, cli]), Some(want), "--set {path}={on}");
        }
    }
}

/// `kernels.vulkan.tuning.*`: the file path, the rows switch and the disable list, from the file
/// and the environment.
#[test]
fn tuning_switches_parse() {
    let d = Config::default();
    assert!(d.kernels.vulkan.tuning.rows);
    assert!(d.kernels.vulkan.tuning.disable.is_empty());
    assert_eq!(d.kernels.vulkan.tuning.file, None);
    let cfg = Config::load_from_layers(&[file_layer(
        "[kernels.vulkan.tuning]\nfile = \"my.toml\"\nrows = false\ndisable = [\"a\", \"b\"]\n",
    )]);
    assert_eq!(
        cfg.kernels.vulkan.tuning.file.as_deref(),
        Some(Path::new("my.toml"))
    );
    assert!(!cfg.kernels.vulkan.tuning.rows);
    assert_eq!(cfg.kernels.vulkan.tuning.disable, vec!["a", "b"]);
    let cfg = Config::load_from_layers(&[env_layer(&[
        ("INFR_TUNE_ROWS", "0"),
        ("INFR_TUNE_DISABLE", "x, y"),
        ("INFR_TUNE_FILE", "t.toml"),
    ])]);
    assert!(!cfg.kernels.vulkan.tuning.rows);
    assert_eq!(cfg.kernels.vulkan.tuning.disable, vec!["x", "y"]);
    assert_eq!(
        cfg.kernels.vulkan.tuning.file.as_deref(),
        Some(Path::new("t.toml"))
    );
}

/// A relative `tuning.file` in a config file names a file beside that config file; an absolute
/// one, and one from the environment or the command line, are left as given (the environment's
/// and command line's stay relative to the working directory).
#[test]
fn a_relative_tuning_file_in_a_config_file_is_beside_it() {
    let text = "[kernels.vulkan.tuning]\nfile = \"tune.toml\"\n";
    let (p, _) = file::parse_str(text, Path::new("/etc/infr/config.toml")).unwrap();
    let cfg = Config::load_from_layers(&[p]);
    assert_eq!(
        cfg.kernels.vulkan.tuning.file.as_deref(),
        Some(Path::new("/etc/infr/tune.toml"))
    );
    // `./infr.toml` (no folder part) keeps the path as written.
    let cfg = Config::load_from_layers(&[file_layer(text)]);
    assert_eq!(
        cfg.kernels.vulkan.tuning.file.as_deref(),
        Some(Path::new("tune.toml"))
    );
    let abs = if cfg!(windows) {
        "C:/t/tune.toml"
    } else {
        "/t/tune.toml"
    };
    let (p, _) = file::parse_str(
        &format!("[kernels.vulkan.tuning]\nfile = \"{abs}\"\n"),
        Path::new("/etc/infr/config.toml"),
    )
    .unwrap();
    assert_eq!(
        Config::load_from_layers(&[p])
            .kernels
            .vulkan
            .tuning
            .file
            .as_deref(),
        Some(Path::new(abs))
    );
    let cfg = Config::load_from_layers(&[env_layer(&[("INFR_TUNE_FILE", "tune.toml")])]);
    assert_eq!(
        cfg.kernels.vulkan.tuning.file.as_deref(),
        Some(Path::new("tune.toml"))
    );
}

// ── Sampling range checks ────────────────────────────────────────────────────

/// The `Value` error for a merged stack, or a panic if it resolved.
fn sampling_refusal(layers: &[PartialConfig]) -> String {
    match Config::resolve(layers) {
        Err(ConfigError::Value { path, message }) => format!("{path}: {message}"),
        other => panic!("expected a Value error, got {other:?}"),
    }
}

/// A value the sampler would misread is refused whichever layer supplied it, and the error names
/// the key.
#[test]
fn out_of_range_sampling_values_are_refused_from_every_layer() {
    for bad in ["nan", "inf", "-inf", "-0.5", "2.5"] {
        let msg = sampling_refusal(&[env_layer(&[("INFR_TEMP", bad)])]);
        assert!(msg.starts_with("sampling.temp:"), "env temp {bad}: {msg}");
        let msg = sampling_refusal(&[file_layer(&format!("[sampling]\ntemp = {bad}\n"))]);
        assert!(msg.starts_with("sampling.temp:"), "file temp {bad}: {msg}");
        let msg = sampling_refusal(&[cli_layer(&[&format!("sampling.temp={bad}")])]);
        assert!(msg.starts_with("sampling.temp:"), "--set temp {bad}: {msg}");
    }
    for bad in ["nan", "inf", "-inf", "-0.1", "1.5"] {
        let msg = sampling_refusal(&[env_layer(&[("INFR_TOP_P", bad)])]);
        assert!(msg.starts_with("sampling.top_p:"), "env top_p {bad}: {msg}");
        let msg = sampling_refusal(&[file_layer(&format!("[sampling]\ntop_p = {bad}\n"))]);
        assert!(
            msg.starts_with("sampling.top_p:"),
            "file top_p {bad}: {msg}"
        );
        let msg = sampling_refusal(&[cli_layer(&[&format!("sampling.top_p={bad}")])]);
        assert!(
            msg.starts_with("sampling.top_p:"),
            "--set top_p {bad}: {msg}"
        );
    }
}

/// The check runs on the merged value: a bad lower layer that a higher one overrides is fine, and
/// a good lower layer cannot hide a bad higher one.
#[test]
fn sampling_range_check_sees_the_merged_value() {
    let bad_file = file_layer("[sampling]\ntemp = nan\n");
    let good_cli = cli_layer(&["sampling.temp=0.7"]);
    assert!(Config::resolve(&[bad_file, good_cli]).is_ok());
    let good_file = file_layer("[sampling]\ntemp = 0.7\n");
    let bad_env = env_layer(&[("INFR_TEMP", "nan")]);
    assert!(sampling_refusal(&[good_file, bad_env]).starts_with("sampling.temp:"));
}

/// The ends of each range are accepted, as the server accepts them, and so are the defaults.
#[test]
fn sampling_range_boundaries_load() {
    let cfg = Config::resolve(&[env_layer(&[("INFR_TEMP", "2"), ("INFR_TOP_P", "0")])]).unwrap();
    assert_eq!((cfg.sampling.temp, cfg.sampling.top_p), (2.0, 0.0));
    let cfg = Config::resolve(&[file_layer("[sampling]\ntemp = 0.0\ntop_p = 1.0\n")]).unwrap();
    assert_eq!((cfg.sampling.temp, cfg.sampling.top_p), (0.0, 1.0));
    assert_eq!(Config::resolve(&[]).unwrap(), Config::default());
}

// ── BDA chunk cap validation ─────────────────────────────────────────────────

/// `0` and `1` are refused for `kernels.vulkan.bda_chunk_{elems,bytes}` from every source
/// (environment, config file, and `--set`), naming the key; `2` and above are accepted.
#[test]
fn bda_chunk_caps_refuse_zero_and_one_from_every_layer() {
    for (env_key, toml_key, dotted) in [
        (
            "INFR_BDA_CHUNK_ELEMS",
            "bda_chunk_elems",
            "kernels.vulkan.bda_chunk_elems",
        ),
        (
            "INFR_BDA_CHUNK_BYTES",
            "bda_chunk_bytes",
            "kernels.vulkan.bda_chunk_bytes",
        ),
    ] {
        for bad in ["0", "1"] {
            let err = try_env_layer(&[(env_key, bad)]).expect_err(env_key);
            let text = err.to_string();
            assert!(text.contains(env_key), "env {env_key}={bad}: {text}");
            assert!(text.contains("at least 2"), "env {env_key}={bad}: {text}");

            let msg = sampling_refusal(&[file_layer(&format!(
                "[kernels.vulkan]\n{toml_key} = {bad}\n"
            ))]);
            assert!(msg.starts_with(&format!("{dotted}:")), "file {bad}: {msg}");
            assert!(msg.contains("at least 2"), "file {bad}: {msg}");

            let msg = sampling_refusal(&[cli_layer(&[&format!("{dotted}={bad}")])]);
            assert!(msg.starts_with(&format!("{dotted}:")), "--set {bad}: {msg}");
            assert!(msg.contains("at least 2"), "--set {bad}: {msg}");
        }

        for good in ["2", "65537", "4294967296"] {
            let want: u64 = good.parse().unwrap();
            let env_cfg = Config::resolve(&[env_layer(&[(env_key, good)])]).unwrap();
            let file_cfg = Config::resolve(&[file_layer(&format!(
                "[kernels.vulkan]\n{toml_key} = {good}\n"
            ))])
            .unwrap();
            let cli_cfg = Config::resolve(&[cli_layer(&[&format!("{dotted}={good}")])]).unwrap();
            for cfg in [env_cfg, file_cfg, cli_cfg] {
                let got = if toml_key == "bda_chunk_elems" {
                    cfg.kernels.vulkan.bda_chunk_elems
                } else {
                    cfg.kernels.vulkan.bda_chunk_bytes
                };
                assert_eq!(got, Some(want), "{dotted}={good}");
            }
        }
    }
}

/// The BDA chunk cap check runs on the merged config: a valid higher layer overrides a bad lower
/// layer, and a bad higher layer is refused over a valid lower layer.
#[test]
fn bda_chunk_cap_validation_sees_the_merged_value() {
    let bad_file = file_layer("[kernels.vulkan]\nbda_chunk_elems = 0\n");
    let good_cli = cli_layer(&["kernels.vulkan.bda_chunk_elems=1024"]);
    let cfg = Config::resolve(&[bad_file, good_cli]).unwrap();
    assert_eq!(cfg.kernels.vulkan.bda_chunk_elems, Some(1024));

    let good_file = file_layer("[kernels.vulkan]\nbda_chunk_bytes = 1024\n");
    let bad_cli = cli_layer(&["kernels.vulkan.bda_chunk_bytes=1"]);
    let msg = sampling_refusal(&[good_file, bad_cli]);
    assert!(msg.starts_with("kernels.vulkan.bda_chunk_bytes:"), "{msg}");
}

// ── rope ─────────────────────────────────────────────────────────────────────

/// The default leaves every model as its file declares it, and the three keys parse from the
/// environment, a file and `--set`.
#[test]
fn rope_keys_parse_and_default_to_the_files_own_scaling() {
    use super::RopeScaling;
    let d = Config::default();
    assert_eq!(d.rope.scaling, RopeScaling::File);
    assert_eq!((d.rope.scale, d.rope.yarn_orig_ctx), (None, None));
    assert_eq!(d.rope.yarn_opt_in(), Ok(None));

    let from_env = Config::load_from_layers(&[env_layer(&[
        ("INFR_ROPE_SCALING", "yarn"),
        ("INFR_ROPE_SCALE", "4"),
        ("INFR_ROPE_YARN_ORIG_CTX", "32768"),
    ])]);
    assert_eq!(from_env.rope.scaling, RopeScaling::Yarn);
    assert_eq!(from_env.rope.scale, Some(4.0));
    assert_eq!(from_env.rope.yarn_orig_ctx, Some(32768));

    let from_file = Config::load_from_layers(&[file_layer(
        "[rope]\nscaling = \"yarn\"\nscale = 2.5\nyarn_orig_ctx = 8192\n",
    )]);
    assert_eq!(
        (
            from_file.rope.scaling,
            from_file.rope.scale,
            from_file.rope.yarn_orig_ctx
        ),
        (RopeScaling::Yarn, Some(2.5), Some(8192))
    );

    let from_set = Config::load_from_layers(&[cli_layer(&[
        "rope.scaling=yarn",
        "rope.scale=4",
        "rope.yarn_orig_ctx=none",
    ])]);
    assert_eq!(from_set.rope.scale, Some(4.0));
    assert_eq!(from_set.rope.yarn_orig_ctx, None);
}

/// A bad rope value in the environment, or an unknown scaling name anywhere, is refused rather
/// than leaving the file's rope in place.
#[test]
fn a_bad_rope_value_is_refused() {
    assert!(try_env_layer(&[("INFR_ROPE_SCALING", "linear")]).is_err());
    assert!(try_env_layer(&[("INFR_ROPE_SCALE", "four")]).is_err());
    assert!(try_env_layer(&[("INFR_ROPE_YARN_ORIG_CTX", "-1")]).is_err());
    let err =
        file::parse_str("[rope]\nscaling = \"banana\"\n", Path::new("infr.toml")).unwrap_err();
    assert!(
        matches!(&err, ConfigError::Value { path, .. } if path == "rope.scaling"),
        "{err:?}"
    );
}

/// What `yarn_opt_in` resolves, and refuses, each error naming its key.
#[test]
fn the_yarn_opt_in_resolves_or_names_the_key_it_refuses() {
    use super::YarnOptIn;
    let rope = |pairs: &[(&str, &str)]| Config::load_from_layers(&[env_layer(pairs)]).rope;
    let yarn = [("INFR_ROPE_SCALING", "yarn")];

    let got = rope(&[yarn[0], ("INFR_ROPE_SCALE", "4")]).yarn_opt_in();
    assert_eq!(
        got,
        Ok(Some(YarnOptIn {
            factor: 4.0,
            orig_ctx: None
        }))
    );
    let got = rope(&[
        yarn[0],
        ("INFR_ROPE_SCALE", "4"),
        ("INFR_ROPE_YARN_ORIG_CTX", "8192"),
    ])
    .yarn_opt_in();
    assert_eq!(
        got,
        Ok(Some(YarnOptIn {
            factor: 4.0,
            orig_ctx: Some(8192)
        }))
    );

    for (pairs, key) in [
        (vec![yarn[0]], "rope.scale"),
        (vec![yarn[0], ("INFR_ROPE_SCALE", "1")], "rope.scale"),
        (vec![yarn[0], ("INFR_ROPE_SCALE", "0.5")], "rope.scale"),
        (vec![yarn[0], ("INFR_ROPE_SCALE", "NaN")], "rope.scale"),
        (vec![yarn[0], ("INFR_ROPE_SCALE", "inf")], "rope.scale"),
        (
            vec![
                yarn[0],
                ("INFR_ROPE_SCALE", "4"),
                ("INFR_ROPE_YARN_ORIG_CTX", "0"),
            ],
            "rope.yarn_orig_ctx",
        ),
        (vec![("INFR_ROPE_SCALE", "4")], "rope.scale"),
        (
            vec![("INFR_ROPE_YARN_ORIG_CTX", "8192")],
            "rope.yarn_orig_ctx",
        ),
        (
            vec![("INFR_ROPE_SCALING", "file"), ("INFR_ROPE_SCALE", "4")],
            "rope.scale",
        ),
    ] {
        let why = rope(&pairs).yarn_opt_in().expect_err(&format!("{pairs:?}"));
        assert!(why.contains(key), "{pairs:?}: {why:?} must name {key}");
    }
}

/// `kv.overflow` is on by default, so whether the user supplied it is recorded beside it: the
/// backend's no-driver-support warning reads it. Any layer counts (the TOML file, the environment
/// with any value, `0` included, and `--set`), and a stack where none names it does not.
#[test]
fn kv_overflow_specified_is_set_by_any_layer_that_names_the_key() {
    assert!(!Config::default().kv.overflow_specified);
    let none = Config::load_from_layers(&[file_layer(""), env_layer(&[]), cli_layer(&[])]);
    assert!(none.kv.overflow && !none.kv.overflow_specified);
    for value in ["", "0", "1"] {
        let cfg = Config::load_from_layers(&[env_layer(&[("INFR_KV_OVERFLOW", value)])]);
        assert!(cfg.kv.overflow_specified, "INFR_KV_OVERFLOW={value:?}");
    }
    let file = Config::load_from_layers(&[file_layer("[kv]\noverflow = false\n")]);
    assert!(file.kv.overflow_specified && !file.kv.overflow, "TOML");
    let cli = Config::load_from_layers(&[cli_layer(&["kv.overflow=false"])]);
    assert!(cli.kv.overflow_specified && !cli.kv.overflow, "--set");
    // A layer that names another key does not count, and a lower layer's mention survives a
    // higher layer's silence.
    let other = Config::load_from_layers(&[file_layer("[kv]\nslots = 9\n")]);
    assert!(!other.kv.overflow_specified);
    let stacked =
        Config::load_from_layers(&[file_layer("[kv]\noverflow = true\n"), env_layer(&[])]);
    assert!(stacked.kv.overflow_specified);
}
