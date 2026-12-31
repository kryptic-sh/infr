//! DiffusionGemma Canvas-mask attention on Vulkan: the `AttnMask::Canvas` parity at the
//! real DiffusionGemma shapes with the base `attn_nc_fa_bidir` builds and the tiled
//! hd=512 build.

use super::*;

/// DiffusionGemma canvas attention on Vulkan against the CPU reference: the Canvas mask over
/// `[lo, kv_len)` at the real DG shapes (256 canvas rows, 16 heads; the sliding-window layers
/// hd=256 over 8 KV heads, the global layers hd=512 over 2) and kv lengths 264, 1024 and 4096,
/// with the base `attn_nc_fa_bidir` builds and with the tiled Canvas build forced on
/// (`attn_nc_fa.canvas_tile=true`, the hd=512 global layers' `_r32` tile). The tiled build is
/// bit-identical to the base one (`attention_prefill_nc_fa_bidir_tiled_is_bit_identical`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn diffusion_gemma_canvas_attention_vulkan_parity() {
    let backend = |tile: bool| -> Option<infr_vulkan::VulkanBackend> {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels.vulkan.tune.pin(
            "attn_nc_fa.canvas_tile",
            if tile { "true" } else { "false" },
        );
        // A pin naming a parameter the tuning does not know is refused at construction, so a
        // backend here ran with `tile` in force.
        let be = infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(cfg)).ok()?;
        Some(be)
    };
    let (Some(vk_base), Some(vk_tiled)) = (backend(false), backend(true)) else {
        return; // no GPU — self-skip
    };
    let cpu = infr_cpu::CpuBackend::new();
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    // (rows, kv_len, nh, nkv, hd, lo): lo is 0 on the global layers and the last
    // `n_swa - 1 = 1023` prompt positions on the SWA layers (lo = 0 while P <= 1023).
    let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
        (256, 264, 16, 8, 256, 0),
        (256, 1024, 16, 8, 256, 0),
        (256, 4096, 16, 8, 256, 2817),
        (256, 264, 16, 2, 512, 0),
        (256, 1024, 16, 2, 512, 0),
        (256, 4096, 16, 2, 512, 0),
    ];
    for &(rows, kv_len, nh, nkv, hd, lo) in cases {
        // DiffusionGemma pushes gemma-family attention scale 1.0.
        let scale = 1.0;
        let qf = to_f16(&synth(rows * nh * hd, 71 + rows));
        let kf = to_f16(&synth(kv_len * nkv * hd, 73 + kv_len));
        let vf = to_f16(&synth(kv_len * nkv * hd, 79 + kv_len));
        let n_out = rows * nh * hd;
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![rows * nh * hd], DType::F16));
        let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
        let dst = g.output(f32d(n_out));
        g.push(Op::Attention {
            q,
            k_cache: kc,
            v_cache: vc,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Canvas { lo },
            pos: (kv_len - rows) as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let exec = |be: &dyn Backend| -> Vec<f32> {
            let plan = be.compile(&g).expect("compile");
            let up = |bytes: &[u8], usage| {
                let b = be.alloc(bytes.len(), usage).expect("alloc");
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let qb = up(&qf, BufferUsage::Activations);
            let kcb = up(&kf, BufferUsage::KvCache);
            let vcb = up(&vf, BufferUsage::KvCache);
            let ob = be.alloc(n_out * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(q, qb.as_ref())
                .bind(kc, kcb.as_ref())
                .bind(vc, vcb.as_ref())
                .bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &b).expect("execute");
            let mut out = vec![0f32; n_out];
            be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let cpu_out = exec(&cpu);
        let base_out = exec(&vk_base);
        let tiled_out = exec(&vk_tiled);
        let err_base = maxerr(&cpu_out, &base_out);
        let err_tiled = maxerr(&cpu_out, &tiled_out);
        let err_cross = maxerr(&base_out, &tiled_out);
        println!(
            "Canvas attention {rows}x{nh}/{nkv}x{hd} kv {kv_len} lo {lo}: base max_err={err_base:e}, \
             tiled max_err={err_tiled:e}, base-vs-tiled={err_cross:e}"
        );
        assert!(
            err_base < 2e-3,
            "{hd} kv {kv_len}: base nc_fa_bidir diverges from CPU: {err_base:e}"
        );
        assert!(
            err_tiled < 2e-3,
            "{hd} kv {kv_len}: tiled nc_fa_bidir diverges from CPU: {err_tiled:e}"
        );
        assert_eq!(
            err_cross, 0.0,
            "{hd} kv {kv_len}: the tiled Canvas build is not bit-identical to the base: {err_cross:e}"
        );
    }
    let tiled_built = vk_tiled.built_kernel_names();
    assert!(
        tiled_built.contains(&"attn_nc_fa_bidir_hd512_r32"),
        "tiled backend: the _r32 build never ran: {tiled_built:?}"
    );
    let base_built = vk_base.built_kernel_names();
    assert!(
        base_built.contains(&"attn_nc_fa_bidir_hd256")
            && base_built.contains(&"attn_nc_fa_bidir_hd512")
            && base_built
                .iter()
                .all(|k| !k.ends_with("_r64") && !k.ends_with("_r32")),
        "base backend builds: {base_built:?}"
    );
}
