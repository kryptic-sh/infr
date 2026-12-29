//! The `-DGQA_G` builds of the rows-batched split-K pass (`attn_mrows.gqa_heads` 2 and 4) against
//! the one-head build: the same device, the same inputs, and every output bit equal. A shared
//! workgroup loads each K/V element once for its heads but keeps each head's own reduction order,
//! so a difference in any bit of the partials (`pm`, `pl`, `pacc`) or of the combined output is a
//! defect, not a tolerance. A head that read another head's `q`, or wrote another head's partial
//! row, would move bits, because every head's `q` differs in these inputs. The cases cover a
//! sliding window and non-finite V rows planted where some rows of a group mask them, so the
//! per-head masked re-sum and each row's window base are read too.
//!
//! The same holds for the 16-lane builds (`attn_mrows.subgroup` 16): the `_sg16` shared builds
//! against the `_sg16` one-head build. They are not bit-identical to the 32-lane builds, so they are
//! compared only with each other here (the host-reference tests in `attn_mrows_tests` bound them
//! against the f64 reference). On a device that cannot pin 16 the request resolves to 32, and the
//! same test then asserts the stock builds ran.
#[cfg(test)]
pub mod tests {
    use crate::VulkanBackend;
    use crate::attn_mrows_tests::tests::{inputs, upload_f16};
    use crate::recorder::capture_test_grids;
    use infr_core::backend::{Backend, BufferUsage};

    /// `(nh, nkv, hd)`: eight and two kv heads at four heads per kv head (the g = 4 builds), and
    /// two heads per kv head (g = 2); the hd = 64 shape has one q vec4 on only half of a subgroup.
    const SHAPES: &[(usize, usize, usize)] = &[(16, 8, 128), (32, 8, 128), (8, 2, 64)];
    /// One batched group is four rows, so 2 to 8 rows cover a short last group (2, 3), one whole
    /// group (4) and two groups with a short or full second (5, 8). A single row never takes the
    /// batched tier.
    const ROWS: std::ops::RangeInclusive<usize> = 2..=8;
    /// One chunk (70), two (300), and many with a partial last chunk (8192 + 77).
    const KV_LENS: &[usize] = &[70, 300, 8192 + 77];
    /// No window, and one of 64 keys (every `KV_LENS` entry is longer).
    const WINDOWS: &[usize] = &[0, 64];

    /// Everything one pass-1 and combine run wrote, as raw bits, and the grids it dispatched.
    struct Run {
        o: Vec<u32>,
        pm: Vec<u32>,
        pl: Vec<u32>,
        pacc: Vec<u32>,
        grids: Vec<(&'static str, [u32; 3])>,
    }

    /// A backend with `attn_mrows.gqa_heads` and `attn_mrows.subgroup` as requested. The subgroup
    /// width in use is `be.tuning().attn_mrows_subgroup`: 32 where the device cannot pin 16.
    fn backend(gqa_heads: usize, subgroup: u32) -> VulkanBackend {
        let gqa = gqa_heads.to_string();
        let sg = subgroup.to_string();
        let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
            ("attn_mrows.gqa_heads", &gqa),
            ("attn_mrows.subgroup", &sg),
        ]);
        let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        assert_eq!(be.tuning().attn_mrows_gqa_heads, gqa_heads);
        be
    }

    /// The width a device that can pin 16 (and is not on the wave64 path) uses for a request of
    /// `subgroup`, and 32 for every other device.
    fn expected_subgroup(be: &VulkanBackend, subgroup: u32) -> u32 {
        let caps = be.caps();
        let can16 = !be.shared.wave64 && caps.subgroup_min <= 16 && 16 <= caps.subgroup_max;
        if subgroup == 16 && can16 { 16 } else { 32 }
    }

    fn bits(be: &VulkanBackend, b: &dyn infr_core::backend::Buffer, n: usize) -> Vec<u32> {
        let mut bytes = vec![0u8; n * 4];
        be.download(b, &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
    }

    fn run(
        be: &VulkanBackend,
        bda: bool,
        (q, k, v): (&[f32], &[f32], &[f32]),
        rows: usize,
        kv_len: usize,
        (nh, nkv, hd): (usize, usize, usize),
        window: usize,
    ) -> Run {
        let pos = kv_len - rows;
        let chunk = crate::adapter::ATTN_MROWS_CHUNK;
        let n_chunks = kv_len.div_ceil(chunk);
        let bq = upload_f16(be, BufferUsage::Activations, q);
        let bk = upload_f16(be, BufferUsage::KvCache, k);
        let bv = upload_f16(be, BufferUsage::KvCache, v);
        let o = be
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let pm = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let ((), grids) = capture_test_grids(|| {
            let rec = be.recorder().unwrap();
            if bda {
                rec.attn_kv_split_at(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    bk.device_addr().expect("a KvCache buffer has an address"),
                    bv.device_addr().expect("a KvCache buffer has an address"),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    window,
                    None,
                    false,
                    false,
                    0,
                    true,
                    None,
                );
            } else {
                rec.attn_kv_split(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    window,
                    None,
                    false,
                    false,
                    0,
                    true,
                );
            }
            rec.finish().unwrap();
        });
        Run {
            o: bits(be, o.as_ref(), rows * nh * hd),
            pm: bits(be, pm.as_ref(), rows * nh * n_chunks),
            pl: bits(be, pl.as_ref(), rows * nh * n_chunks),
            pacc: bits(be, pacc.as_ref(), rows * nh * n_chunks * hd),
            grids,
        }
    }

    /// Sets the V row of every kv head at position `at` to `x`.
    fn plant_v(v: &mut [f32], nkv: usize, hd: usize, at: usize, x: f32) {
        v[at * nkv * hd..(at + 1) * nkv * hd].fill(x);
    }

    /// Plants NaN, `+inf` and, under a window, `-inf` V rows where some rows of the last group
    /// mask them: the NaN is the key after row 0's own, past row 0's causal end; the `+inf` is
    /// the last row's own key, past every other row's; the `-inf` is the key at row 0's window
    /// base, below every later row's.
    /// A planted window can leave no row with a finite `o` element (row 0 attends the `-inf` key,
    /// every later row the NaN one); such a case checks `pm`, `pl` and `pacc` but nothing finite
    /// in `o`.
    fn plant_non_finite(
        v: &mut [f32],
        (rows, kv_len): (usize, usize),
        nkv: usize,
        hd: usize,
        window: usize,
    ) {
        let pos = kv_len - rows;
        plant_v(v, nkv, hd, pos + 1, f32::NAN);
        plant_v(v, nkv, hd, pos + rows - 1, f32::INFINITY);
        if window > 0 && pos + 1 >= window {
            plant_v(v, nkv, hd, pos + 1 - window, f32::NEG_INFINITY);
        }
    }

    /// The pass-1 kernel a run dispatched, as `(name, grid)`; there is exactly one.
    fn pass1(run: &Run) -> (&'static str, [u32; 3]) {
        let pass1: Vec<_> = run
            .grids
            .iter()
            .filter(|(name, _)| name.starts_with("attn_partial"))
            .collect();
        assert_eq!(pass1.len(), 1, "pass-1 kernels in {:?}", run.grids);
        *pass1[0]
    }

    /// The first element at which two runs' bits differ, as `(buffer, index)`.
    fn first_difference(a: &Run, b: &Run) -> Option<(&'static str, usize)> {
        for (name, x, y) in [
            ("pm", &a.pm, &b.pm),
            ("pl", &a.pl, &b.pl),
            ("pacc", &a.pacc, &b.pacc),
            ("o", &a.o, &b.o),
        ] {
            assert_eq!(x.len(), y.len(), "{name} length");
            if let Some(at) = x.iter().zip(y).position(|(p, q)| p != q) {
                return Some((name, at));
            }
        }
        None
    }

    /// The `_g2` and `_g4` builds, bound and by device address, write the bits the one-head build
    /// writes, for 2 to 8 rows over short and long caches, and each run dispatches the build the
    /// parameter names, over `nh / gqa_heads` workgroups a chunk.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_mrows_gqa_heads_are_bit_identical() {
        gqa_heads_are_bit_identical(32);
    }

    /// [`attn_mrows_gqa_heads_are_bit_identical`] on `attn_mrows.subgroup` 16: the `_sg16` builds of
    /// two and four heads against the `_sg16` one-head build. Where the device cannot pin 16 the
    /// request resolves to 32, and the stock builds are the ones checked (and named).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_mrows_sg16_gqa_heads_are_bit_identical() {
        gqa_heads_are_bit_identical(16);
    }

    fn gqa_heads_are_bit_identical(subgroup: u32) {
        let one = backend(1, subgroup);
        let sg = expected_subgroup(&one, subgroup);
        assert_eq!(one.tuning().attn_mrows_subgroup, sg);
        if sg != subgroup {
            println!(
                "sg{subgroup} not pinnable on {}: ran the {sg}-lane builds (fallback check only)",
                one.caps().name
            );
        }
        let shared = [(2, backend(2, subgroup)), (4, backend(4, subgroup))];
        let max_shared = one.max_shared_memory_bytes();
        let mut reached = [false; 5];
        // Finite `o` elements compared in the planted cases.
        let mut finite_o = 0usize;
        for &(nh, nkv, hd) in SHAPES {
            for rows in ROWS {
                for &kv_len in KV_LENS {
                    for &window in WINDOWS {
                        for planted in [false, true] {
                            let (q, k, mut v) = inputs(rows, kv_len, nh, nkv, hd);
                            if planted {
                                plant_non_finite(&mut v, (rows, kv_len), nkv, hd, window);
                            }
                            for bda in [false, true] {
                                let tag = format!(
                                    "rows={rows} kv={kv_len} nh={nh}/{nkv} hd={hd} \
                                     window={window} planted={planted} {}",
                                    if bda { "bda" } else { "bound" }
                                );
                                let shape = (nh, nkv, hd);
                                let base =
                                    run(&one, bda, (&q, &k, &v), rows, kv_len, shape, window);
                                let n_chunks = kv_len.div_ceil(crate::adapter::ATTN_MROWS_CHUNK);
                                let want_name = |g: usize| {
                                    let bda = if bda { "_bda" } else { "" };
                                    let sg16 = if sg == 16 { "_sg16" } else { "" };
                                    if g == 1 {
                                        format!("attn_partial_mrows_c256{bda}{sg16}")
                                    } else {
                                        format!("attn_partial_mrows_c256_g{g}{bda}{sg16}")
                                    }
                                };
                                let (name, grid) = pass1(&base);
                                assert_eq!(name, want_name(1), "{tag}");
                                assert_eq!(grid[0] as usize, nh * n_chunks, "{tag}");
                                for (want, be) in &shared {
                                    let taken = crate::kernels::attn_mrows_gqa_heads(
                                        *want, nh, nkv, max_shared, sg, hd,
                                    );
                                    let got =
                                        run(be, bda, (&q, &k, &v), rows, kv_len, shape, window);
                                    let (name, grid) = pass1(&got);
                                    assert_eq!(name, want_name(taken), "{tag} want {want}");
                                    assert_eq!(
                                        grid,
                                        [
                                            (nh / taken * n_chunks) as u32,
                                            rows.div_ceil(4) as u32,
                                            1
                                        ],
                                        "{tag} want {want}"
                                    );
                                    assert_eq!(
                                        first_difference(&base, &got),
                                        None,
                                        "{tag} want {want}: the shared build moved a bit"
                                    );
                                    if planted {
                                        finite_o += base
                                            .o
                                            .iter()
                                            .filter(|&&x| f32::from_bits(x).is_finite())
                                            .count();
                                    }
                                    reached[taken] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(finite_o > 0, "no planted case compared a finite o element");
        // Each shared build ran, unless this device's shared memory cannot hold it.
        for g in [2, 4] {
            if crate::kernels::attn_mrows_shared_bytes(g, sg, 128) > max_shared {
                assert!(!reached[g], "g{g} ran past {max_shared} shared bytes");
                infr_testkit::note_skip(&format_args!(
                    "g{g}: it needs more than {max_shared} shared bytes"
                ));
            } else {
                assert!(reached[g], "no case reached the g{g} build");
            }
        }
    }
}
