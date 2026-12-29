//! The GPU's KV-cache stores against the host quantizers the emulated reference stores with:
//! `quant_kv` (`q4_0`, `q4_1`, `q5_0`, `q5_1`, `iq4_nl`) against
//! `infr_cpu::kvquant::quantize_row`, and `store_q8` against `quantize_q8_0_row`, each from an f32
//! source and from an f16 one (the roped K), whose values the host quantizes widened.
//!
//! The bytes are held to equality, scale and codes. Every divide that sets a scale or its
//! reciprocal (and `iq4_nl`'s least-squares fit) is `exact_div` in the shaders, correctly rounded
//! like the host's, and `roundEven` is exact, so what is left on the GPU is the multiplies and adds,
//! which Vulkan allows one ULP off but which every device tested rounds as the host does. A device
//! that does not fails here, and the bound it would need is not one to assume: the failing block
//! and its bytes are printed.
//!
//! The `q8_0` fixture holds rounding ties of both kinds, told apart by where the even code lies:
//! toward zero (2.5 gives 2) or away from it (3.5 gives 4). Equality at all of them is what tells
//! `roundEven` from half-away, half-toward-zero, half-up and truncation, each of which gets one
//! kind wrong; the test asserts the fixture holds at least `MIN_TIES_PER_KIND` of each kind, so the
//! check cannot pass by not running.
//!
//! The fixture also holds, for every format, blocks whose scale is not a power of two and whose
//! elements are within a few ULP of the point where their code changes (a rounding tie, or for
//! `iq4_nl` a midpoint between two codebook entries; `infr_testkit::near_tie_block`), where a
//! divide off the host's by a last bit changes a code; a power-of-two scale cannot show that, as a
//! driver's `/` is exact for it. Each format holds its own minimum of them. Only the f32-source
//! run keeps them: an f16 source rounds every value to 11 bits, which moves the elements off the
//! points they were placed at, so the f16-source run is held to equality but its near-tie
//! sensitivity is the f32 run's.
//!
//! The multiplies and adds that feed a compared value are `precise` in the shaders (including
//! `iq4_nl`'s scaled value, which `best_index` compares against codebook entries): Vulkan lets a
//! compiler fuse a multiply and an add or subtract into one fma (one rounding, not two) unless the
//! result is `NoContraction`, and the host rounds each separately, so a fused site would differ by
//! a last bit.
//! Mesa RADV does this for a product with no other use: taking `precise` off one `q4_0` temporary
//! fails this test.
//!
//! Run: `INFR_DEV=Vulkan0 cargo test -p infr-llama --test quant_kv_parity -- --ignored`

#[cfg(not(target_os = "macos"))]
use half::f16;
#[cfg(not(target_os = "macos"))]
use infr_core::DType;
#[cfg(not(target_os = "macos"))]
use infr_core::backend::{Backend, Buffer, BufferUsage};
#[cfg(not(target_os = "macos"))]
use infr_cpu::kvquant;
use infr_testkit::NearTie;
#[cfg(not(target_os = "macos"))]
use infr_vulkan::VulkanBackend;

#[cfg(not(target_os = "macos"))]
const BLOCK: usize = 32;

/// A seeded generator of values spread over several orders of magnitude.
#[cfg(not(target_os = "macos"))]
struct Lcg(rngr::Lcg64);

#[cfg(not(target_os = "macos"))]
impl Lcg {
    fn next(&mut self) -> f32 {
        let bits = self.0.next_u64();
        let u = (bits >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
        let mag = 10f32.powf(u * 4.0 - 2.0);
        if bits & 1 == 0 { mag } else { -mag }
    }
}

/// The source the stores are checked on: special blocks (all zero, a negative extreme, a
/// constant, steps that land on halves of a code, a lone nonzero element), then seeded noise.
/// The near-tie blocks in [`source`]: for each format, the kind of `infr_testkit::near_tie_block`,
/// how many blocks, and the fewest elements within 4 ULP of the point where their code changes
/// that those blocks must hold.
const NEAR_TIE_BLOCKS: [(&str, NearTie, u32, usize); 6] = [
    ("q8_0", NearTie::Scale(127), 8, 100),
    ("q4_0", NearTie::Scale(8), 24, 400),
    ("q5_0", NearTie::Scale(16), 24, 400),
    ("q4_1", NearTie::Range(15), 24, 300),
    ("q5_1", NearTie::Range(31), 24, 300),
    ("iq4_nl", NearTie::Iq4Nl, 24, 400),
];

#[cfg(not(target_os = "macos"))]
fn source() -> Vec<f32> {
    let block = |head: &[f32]| {
        let mut b = head.to_vec();
        b.resize(BLOCK, 0.0);
        b
    };
    let mut x = Vec::new();
    x.extend(vec![0.0; BLOCK]);
    x.extend(block(&[-8.0, 1.0, 3.5, -0.5, 7.0]));
    x.extend(vec![0.75; BLOCK]);
    x.extend((0..BLOCK).map(|i| i as f32 * 0.5 - 8.0));
    x.extend((0..BLOCK).map(|i| 127.0 - i as f32 * 2.5));
    x.extend(block(&[0.0, 0.0, -3.0]));
    // Rounding ties for `q8_0`: the block's amax is `127 * s`, so its scale is `s` and every other
    // element `(k + 0.5) * s` is a half-way product, with `s` a power of two, so the values are
    // exact in f16 too.
    for s in [1.0f32, 2.0, 0.25, 8.0] {
        x.extend((0..BLOCK).map(|j| {
            if j == 0 {
                127.0 * s
            } else {
                let k = ((j as i32 * 17) % 253) - 126;
                (2 * k + 1) as f32 * 0.5 * s
            }
        }));
    }
    // Blocks whose scale is not a power of two and whose elements are within a few ULP of the
    // point where their code changes, for each format (`NEAR_TIE_BLOCKS`): a divide off the
    // host's by a last bit, or a product fused with the add or subtract after it, changes a code.
    for (what, kind, seeds, min) in NEAR_TIE_BLOCKS {
        let first = x.len();
        for seed in 0..seeds {
            x.extend(infr_testkit::near_tie_block(seed, kind));
        }
        let near: usize = x[first..]
            .chunks(BLOCK)
            .map(|b| infr_testkit::near_ties(b, kind))
            .sum();
        assert!(
            near >= min,
            "{what}: the fixture holds {near} near-ties, fewer than {min}"
        );
    }
    let mut rng = Lcg(rngr::Lcg64::new(0x5EED));
    while x.len() < 224 * BLOCK {
        x.push(rng.next());
    }
    x
}

#[cfg(not(target_os = "macos"))]
fn upload(be: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let b = be.alloc(bytes.len(), usage).unwrap();
    be.upload(b.as_ref(), bytes).unwrap();
    b
}

#[cfg(not(target_os = "macos"))]
fn download(be: &VulkanBackend, b: &dyn Buffer, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    be.download(b, &mut v).unwrap();
    v
}

/// The source as the store reads it: `(bytes, the f32 values the host quantizes)`.
#[cfg(not(target_os = "macos"))]
fn as_read(x: &[f32], f16_src: bool) -> (Vec<u8>, Vec<f32>) {
    if f16_src {
        let h: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        (
            h.iter().flat_map(|v| v.to_le_bytes()).collect(),
            h.iter().map(|v| v.to_f32()).collect(),
        )
    } else {
        (bytemuck::cast_slice(x).to_vec(), x.to_vec())
    }
}

/// The fixture must hold at least this many `q8_0` rounding ties of each kind (the even code
/// toward zero, or away from it).
#[cfg(not(target_os = "macos"))]
const MIN_TIES_PER_KIND: usize = 20;

/// The `q8_0` rounding ties in `read`, by kind: `[even code toward zero, even code away from
/// zero]`. A tie is a block product `v * (1 / (amax / 127))`, in f32 as the host computes it, that
/// is exactly half way between two integers.
#[cfg(not(target_os = "macos"))]
fn q8_ties(read: &[f32]) -> [usize; 2] {
    let mut ties = [0usize; 2];
    for blk in read.chunks(BLOCK) {
        let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        for &v in blk {
            let y = v * id;
            if y.fract().abs() == 0.5 {
                ties[(y.round_ties_even().abs() > y.abs()) as usize] += 1;
            }
        }
    }
    ties
}

/// `got` equal to `want`, block by block (`bb` bytes each); the first block that differs is
/// printed with both of its byte strings and the source block.
#[cfg(not(target_os = "macos"))]
fn assert_blocks_equal(got: &[u8], want: &[u8], read: &[f32], bb: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (b, (g, w)) in got.chunks(bb).zip(want.chunks(bb)).enumerate() {
        assert!(
            g == w,
            "{what} block {b}: GPU {g:02x?} against the host's {w:02x?}, from {:?}",
            &read[b * BLOCK..(b + 1) * BLOCK]
        );
    }
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_gpu_kv_stores_match_the_host_quantizers() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    eprintln!("device: {}", be.capabilities().name);
    let x = source();
    let n = x.len();
    let nblk = n / BLOCK;
    for f16_src in [false, true] {
        let (bytes, read) = as_read(&x, f16_src);
        let src = upload(&be, &bytes, BufferUsage::Activations);
        for dt in [
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Iq4Nl,
        ] {
            let bb = infr_gguf::nbytes(dt, BLOCK);
            let dst = upload(&be, &vec![0u8; nblk * bb], BufferUsage::KvCache);
            let rec = be.recorder().unwrap();
            rec.quant_kv(dt, src.as_ref(), dst.as_ref(), n, 0, f16_src);
            rec.finish().unwrap();
            let got = download(&be, dst.as_ref(), nblk * bb);
            let mut want = vec![0u8; nblk * bb];
            kvquant::quantize_row(dt, &read, &mut want);
            let what = format!("{dt:?} f16 source {f16_src}");
            assert_blocks_equal(&got, &want, &read, bb, &what);
            eprintln!("{what}: {} blocks equal the host's", nblk);
        }
        // Q8_0, planar on the GPU: every code, then every scale.
        let dst = upload(&be, &vec![0u8; n + nblk * 2], BufferUsage::KvCache);
        let rec = be.recorder().unwrap();
        rec.store_q8(src.as_ref(), dst.as_ref(), n, 0, n, f16_src, 0);
        rec.finish().unwrap();
        let planar = download(&be, dst.as_ref(), n + nblk * 2);
        let got: Vec<u8> = (0..nblk)
            .flat_map(|b| {
                let d = &planar[n + b * 2..n + b * 2 + 2];
                let q = &planar[b * BLOCK..(b + 1) * BLOCK];
                d.iter().chain(q).copied().collect::<Vec<u8>>()
            })
            .collect();
        let mut want = vec![0u8; nblk * 34];
        kvquant::quantize_q8_0_row(&read, &mut want);
        let what = format!("Q8_0 f16 source {f16_src}");
        let ties = q8_ties(&read);
        assert!(
            ties.iter().all(|&t| t >= MIN_TIES_PER_KIND),
            "{what}: the fixture holds too few rounding ties (even code toward zero, away): {ties:?}"
        );
        assert_blocks_equal(&got, &want, &read, 34, &what);
        eprintln!(
            "{what}: {} blocks equal the host's, {ties:?} rounding ties (even code toward zero, away) among them",
            nblk
        );
    }
}

/// `iq4_nl`'s `best_index` for the scaled value `y` (the product `id * x` rounded to f32, as the
/// host computes it and the shader's `precise` product is), comparing the distances to the two
/// bracketing codebook entries. With `exact_product` the distances are taken from the unrounded
/// product, as a compiler that fuses the multiply into the subtraction would.
fn iq4_index(y: f32, exact_product: Option<f64>) -> usize {
    const VALUES: [i32; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let mu = (1..16).find(|&m| y < VALUES[m] as f32).unwrap_or(15);
    let (lo, hi) = (VALUES[mu - 1], VALUES[mu]);
    let below = match exact_product {
        None => (y - lo as f32) < (hi as f32 - y),
        Some(p) => ((p - lo as f64) as f32) < ((hi as f64 - p) as f32),
    };
    if below { mu - 1 } else { mu }
}

/// The `iq4_nl` near-tie blocks are placed so a compare fed by a fused product picks another code
/// than the host's: that is what makes `the_gpu_kv_stores_match_the_host_quantizers` see a
/// compiler that contracts `id * x` into `best_index`'s subtractions. At least `MIN_FUSED_FLIPS`
/// of the elements must flip, so the fixture cannot lose that property unnoticed.
#[test]
fn the_iq4_nl_fixture_separates_a_fused_compare_from_the_hosts() {
    const MIN_FUSED_FLIPS: usize = 50;
    let (_, kind, seeds, _) = NEAR_TIE_BLOCKS[5];
    let mut flips = 0;
    for seed in 0..seeds {
        let block = infr_testkit::near_tie_block(seed, kind);
        let id = 1.0 / (block[0] / -127.0);
        for &x in &block[1..] {
            let (y, p) = (id * x, id as f64 * x as f64);
            if iq4_index(y, None) != iq4_index(y, Some(p)) {
                flips += 1;
            }
        }
    }
    assert!(
        flips >= MIN_FUSED_FLIPS,
        "only {flips} elements change code under a fused compare"
    );
}
