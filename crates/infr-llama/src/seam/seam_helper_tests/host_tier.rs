//! The host tier: the CPU arena's pricing and a spill priced before it.

use super::*;

/// The CPU arena budget holds back the cache the CPU runner allocates, an explicit f32 pair at
/// twice the f16 default and a gated-out format at its fallback.
#[test]
fn cpu_arena_prices_the_kv_formats_the_cpu_runner_allocates() {
    let cfg = kv_geometry(2, 128);
    let ctx = 1000;
    let bytes = |ec: &EngineConfig| super::cpu_kv_bytes(&cfg, ec, ctx);
    let f16 = bytes(&EngineConfig::default());
    let fmt_bytes =
        |k, v| super::kv_bytes_estimate_fmt(&cfg, ctx, false, 1, super::KvAlign::NONE, k, v);
    assert_eq!(f16, fmt_bytes(DType::F16, DType::F16));
    assert_eq!(bytes(&kv_ec(Some(DType::F32), Some(DType::F32))), 2 * f16);
    assert_eq!(
        bytes(&kv_ec(Some(DType::Q8_0), None)),
        fmt_bytes(DType::Q8_0, DType::F16)
    );
    let no_turbo = kv_geometry(2, 64);
    assert_eq!(
        super::cpu_kv_bytes(&no_turbo, &kv_ec(Some(DType::Turbo3), None), ctx),
        super::cpu_kv_bytes(&no_turbo, &EngineConfig::default(), ctx),
        "turbo3 on 64-wide heads allocates f16 on the CPU too"
    );
}

/// The CPU repack reserve is priced only for a fused Q4_K expert bank on a VNNI path, at the
/// configured budget.
#[test]
fn the_cpu_repack_cache_is_priced_only_where_it_can_fill() {
    let t = |name: &str, dtype| infr_core::loader::TensorInfo {
        name: name.to_string(),
        shape: vec![1],
        dtype,
        offset: 0,
        nbytes: 1,
    };
    let ec = EngineConfig::default();
    let budget = (ec.kernels.cpu.repack_mib as u64) << 20;
    let fused = [t("blk.0.ffn_gate_up_exps.weight", DType::Q4K)];
    assert_eq!(cpu_repack_reserve(&ec, &fused, true), budget);
    assert_eq!(cpu_repack_reserve(&ec, &fused, false), 0, "no VNNI path");
    let split = [
        t("blk.0.ffn_gate_exps.weight", DType::Q4K),
        t("blk.0.ffn_up_exps.weight", DType::Q4K),
    ];
    assert_eq!(cpu_repack_reserve(&ec, &split, true), 0, "split banks");
    let q6 = [t("blk.0.ffn_gate_up_exps.weight", DType::Q6K)];
    assert_eq!(cpu_repack_reserve(&ec, &q6, true), 0, "not Q4_K");
    let mut small = EngineConfig::default();
    small.kernels.cpu.repack_mib = 7;
    assert_eq!(cpu_repack_reserve(&small, &fused, true), 7 << 20);
}

/// The order system RAM is priced in for a streamed session whose cache spills
/// whole, through the function the dense placement prices it with ([`super::price_host_tier`]):
/// the spill first, then the weights' host tier from what it leaves, then the spill checked
/// beside the arena that tier is built with, all against one reading. 8 GiB available leaves 4
/// to spare; 6 GiB of weights page in 64 MiB blocks. An automatic tier beside a 3 GiB spill
/// takes the 1 GiB left and both load, where a tier sized first would take all 4. A spill past
/// the spare is refused, naming its size and the tier's. An explicit tier keeps exactly its
/// size, and a spill that does not fit beside it is refused naming both.
#[test]
fn a_spilled_cache_is_priced_before_the_weights_host_tier() {
    use infr_core::hostmem::ArenaPlan;
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let available = Some(8 * GIB);
    let classes = [(64 * MIB as usize, 96usize)];
    let auto = EngineConfig::default();
    let fixed = |b: u64| {
        let mut ec = EngineConfig::default();
        ec.paging.dram = Some(infr_core::SizeSpec::Bytes(b));
        ec
    };
    let price = |ec: &EngineConfig, host: u64| {
        let spill = super::StreamedSpill {
            ctx: 4096,
            split: super::KvSplit { vram: 0, host },
            k_fmt: DType::F16,
            v_fmt: DType::F16,
        };
        super::price_host_tier(ec, available, false, false, &classes, Some(spill))
    };
    let priced = price(&auto, 3 * GIB).expect("a 3 GiB spill beside an automatic tier");
    assert_eq!(
        (priced.plan, priced.arena, priced.kv_spill_host),
        (ArenaPlan::Take(GIB), GIB, 3 * GIB)
    );
    assert_eq!(priced.slots, vec![16]);
    // The spill uses all of the spare: the tier steps aside, and the spill still loads.
    let priced = price(&auto, 4 * GIB).expect("a spill of the whole spare");
    assert_eq!(priced.arena, 0, "{:?}", priced.plan);
    let msg = price(&auto, 4 * GIB + 1)
        .expect_err("a spill past the spare")
        .to_string();
    assert!(
        msg.contains("4.00 GiB of its") && msg.contains("0.00 GiB the weights' host tier"),
        "{msg}"
    );
    // An explicit tier keeps its size beside a spill that fits with it, and one that does not.
    let priced = price(&fixed(GIB), 3 * GIB).expect("a 3 GiB spill beside a 1 GiB tier");
    assert_eq!((priced.plan, priced.arena), (ArenaPlan::Take(GIB), GIB));
    let msg = price(&fixed(2 * GIB), 3 * GIB)
        .expect_err("a spill beside a 2 GiB tier")
        .to_string();
    assert!(
        msg.contains("3.00 GiB of its")
            && msg.contains("2.00 GiB the weights' host tier")
            && msg.contains("INFR_DRAM_CACHE"),
        "{msg}"
    );
    // No spill: the tier takes the half rule's whole spare.
    let priced = super::price_host_tier(&auto, available, false, false, &classes, None)
        .expect("no spill to refuse");
    assert_eq!(
        (priced.plan, priced.arena),
        (ArenaPlan::Take(4 * GIB), 4 * GIB)
    );
    // Under system placement, even an explicit `paging.dram` disables the host tier.
    let sys_priced = super::price_host_tier(&fixed(2 * GIB), available, true, true, &classes, None)
        .expect("system placement disables host tier");
    assert_eq!(
        (sys_priced.plan, sys_priced.arena),
        (ArenaPlan::Skip(infr_core::hostmem::Skip::Disabled), 0)
    );
}
