//! GPU compute kernels for the transformer ops the Llama forward needs (RMSNorm, RoPE, …),
//! plus a generic cached-kernel runner. Each op is validated against the host reference in
//! `infr-llama` (the working oracle).
//!
//! The eager op runners (one submit each) are built for the crate's tests only; the forward passes
//! record the same kernels through the recorder.

use ash::vk;

use infr_core::error::Result;
#[cfg(test)]
use infr_core::{Backend, backend::BufferUsage};

#[cfg(test)]
use super::as_vk_buf;
use super::{VulkanBackend, be};

pub use crate::compute_kernel::{ComputeKernel, destroy_compute_kernel, try_make_compute_kernel};
pub use crate::subgroup::{SubgroupPin, WAVE64_WIDTH, subgroup_pin};

#[cfg(test)]
thread_local! {
    /// How many [`EagerBind`]s on this test thread have destroyed their descriptor pool.
    static TEST_EAGER_POOLS_FREED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What `rope_angle.glsl`'s `rope_sincos` may be off by, absolute, from the sine and cosine of
/// its f32 angle over the rope domain: [`tests::rope_angle_matches_f64`] derives it and holds the
/// kernel to it, and the per-kernel harness's rope family bounds the rotary kernels with it.
#[cfg(test)]
pub const ROPE_SINCOS_ABS: f64 = 1.0 / 4_194_304.0;

/// Set-0 descriptor binding for one one-shot dispatch (the eager runners, the probes and
/// kernels/gemm_eager.rs's eager/bench GEMMs). A [`ComputeKernel`]'s set layout carries
/// PUSH_DESCRIPTOR_KHR whenever the device has `VK_KHR_push_descriptor`, and such a layout must
/// never be passed to `vkAllocateDescriptorSets`
/// (VUID-VkDescriptorSetAllocateInfo-pSetLayouts-00308) — so this pushes the set inside the command
/// buffer in that case, and otherwise holds a descriptor pool of its own with one classic set in
/// it, destroyed with the binding. Build with [`VulkanBackend::eager_bind`]; record with
/// [`EagerBind::bind`].
pub struct EagerBind<'a> {
    shared: &'a super::VulkanShared,
    /// `Some` iff the binding is a classic one; `set` is allocated from it.
    pool: Option<vk::DescriptorPool>,
    set: Option<vk::DescriptorSet>,
    /// One STORAGE_BUFFER info per binding 0..n_buf; owned here so the write structs built in
    /// [`Self::writes`] stay valid for the synchronous `one_shot` submit.
    infos: Vec<vk::DescriptorBufferInfo>,
}

impl EagerBind<'_> {
    fn writes(&self) -> Vec<vk::WriteDescriptorSet<'_>> {
        self.infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                let w = vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info));
                match self.set {
                    Some(set) => w.dst_set(set),
                    None => w, // push descriptors: dst_set is ignored by the spec
                }
            })
            .collect()
    }

    /// Record the set-0 binding into the one-shot command buffer (push or classic, per
    /// construction).
    ///
    /// # Safety
    /// - `cmd` is a command buffer of this binding's device and of its pool
    ///   ([`super::VulkanShared::cmd_pool`]) in the recording state, which no other thread records
    ///   into or allocates beside.
    /// - `layout` is `k.pipeline_layout` of the kernel this binding was built for.
    /// - This binding, the buffers it names and the kernel live until the submission of `cmd` has
    ///   completed, or the backend is poisoned.
    pub(crate) unsafe fn bind(&self, cmd: vk::CommandBuffer, layout: vk::PipelineLayout) {
        match (self.set, &self.shared.push_descriptor) {
            // SAFETY: the caller's (`cmd`, `layout`); the set was allocated for this layout and
            // written, and lives as long as `self`.
            (Some(set), _) => unsafe {
                self.shared.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[set],
                    &[],
                )
            },
            // SAFETY: the caller's (`cmd`, `layout`, what the writes name); the writes are this
            // binding's own, built for that layout.
            (None, Some(pd)) => unsafe {
                pd.cmd_push_descriptor_set(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &self.writes(),
                )
            },
            (None, None) => unreachable!("a set is allocated whenever push_descriptor is None"),
        }
    }
}

impl Drop for EagerBind<'_> {
    fn drop(&mut self) {
        // A failed wait leaves the pool to the GPU that may still be using its set (`gpu_wait`).
        if let Some(pool) = self.pool.filter(|_| !self.shared.poisoned()) {
            // SAFETY: created on this device and destroyed only here; by [`Self::bind`]'s contract
            // no submission still uses its set.
            unsafe { self.shared.device.destroy_descriptor_pool(pool, None) };
            #[cfg(test)]
            TEST_EAGER_POOLS_FREED.with(|n| n.set(n.get() + 1));
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Build the [`EagerBind`] for one one-shot dispatch of `k`: with push descriptors the
    /// writes are recorded later by [`EagerBind::bind`]; without, a pool and a classic set are
    /// made for this binding and written here.
    pub(crate) fn eager_bind(
        &self,
        k: &ComputeKernel,
        bufs: &[vk::Buffer],
    ) -> Result<EagerBind<'_>> {
        assert_eq!(bufs.len(), k.n_buf);
        if k.is_unbuilt() {
            return Err(self.build_error(k));
        }
        let device = &self.shared.device;
        let mut bind = EagerBind {
            shared: &self.shared,
            pool: None,
            set: None,
            infos: bufs
                .iter()
                .map(|&buffer| vk::DescriptorBufferInfo {
                    buffer,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                })
                .collect(),
        };
        if self.shared.push_descriptor.is_none() {
            let pool_sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: k.n_buf as u32,
            }];
            // SAFETY: the device is the backend's, and the create info is made of locals that
            // outlive the call.
            let pool = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
            }
            .map_err(|e| be(format!("create_descriptor_pool: {e}")))?;
            bind.pool = Some(pool);
            #[cfg(test)]
            if crate::TEST_DESC_SETS_LEFT.with(std::cell::Cell::get) == Some(0) {
                return Err(be("planted descriptor set allocation failure"));
            }
            // SAFETY: the pool was made above, sized for this one set, and no one else holds it;
            // the layout is the kernel's, built on this device.
            let sets = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(std::slice::from_ref(&k.ds_layout)),
                )
            }
            .map_err(|e| be(format!("alloc set: {e}")))?;
            bind.set = Some(sets[0]);
            // SAFETY: the set is new and in no command buffer; the writes name `bufs`, which the
            // caller holds.
            unsafe { device.update_descriptor_sets(&bind.writes(), &[]) };
        }
        Ok(bind)
    }

    /// Eagerly run a kernel: bind `inputs` (read) then one output buffer (read_write), push
    /// `push` bytes, dispatch `groups` workgroups in x. Host-visible buffers → memcpy I/O.
    #[cfg(test)]
    pub(crate) fn run_kernel(
        &self,
        k: ComputeKernel,
        inputs: &[&[f32]],
        out_len: usize,
        push: &[u8],
        groups: u32,
    ) -> Result<Vec<f32>> {
        k.check_call(inputs.len() + 1, push.len()).map_err(be)?;
        self.kernel_limits()
            .check_grid(k.name, [groups, 1, 1])
            .map_err(be)?;

        // input buffers (host-visible) + output buffer (readback)
        let mut bufs = Vec::with_capacity(k.n_buf);
        for inp in inputs {
            let bytes: &[u8] = bytemuck::cast_slice(inp);
            let b = self.alloc(bytes.len().max(4), BufferUsage::Staging)?;
            self.upload(b.as_ref(), bytes)?;
            bufs.push(b);
        }
        let out = self.alloc((out_len * 4).max(4), BufferUsage::Readback)?;

        let vk_bufs: Vec<vk::Buffer> = bufs
            .iter()
            .map(|b| b.as_ref())
            .chain(std::iter::once(out.as_ref()))
            .map(|b| as_vk_buf(b).map(|v| v.buffer))
            .collect::<Result<Vec<_>>>()?;
        let binding = self.eager_bind(&k, &vk_bufs)?;

        crate::recorder::note_test_grid(k.name, [groups, 1, 1]);
        let shared = &self.shared;
        // SAFETY: `cmd` is the buffer `one_shot` is recording on this device; `k.check_call` and
        // `check_grid` validated the binding count, push-constant size and grid, `binding` was
        // built for `k` and `vk_bufs`, and `one_shot` waits for completion before returning, so
        // `k`, `binding`, `bufs`, `out` and `push` all outlive the submission (or are leaked on a
        // poisoned backend).
        self.one_shot(|cmd| unsafe {
            shared
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            binding.bind(cmd, k.pipeline_layout);
            if k.push_size > 0 {
                shared.device.cmd_push_constants(
                    cmd,
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            shared.device.cmd_dispatch(cmd, groups, 1, 1);
        })?;

        let mut out_bytes = vec![0u8; out_len * 4];
        self.download(out.as_ref(), &mut out_bytes)?;
        Ok(bytemuck::cast_slice(&out_bytes).to_vec())
    }

    /// RMSNorm over rows: `y[r,i] = x[r,i] / sqrt(mean(x[r]^2)+eps) * w[i]`.
    #[cfg(test)]
    pub(crate) fn rmsnorm(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let sg = if self.shared.wave64 {
            crate::ops::WAVE64_WIDTH
        } else {
            let max_sg = self.caps().subgroup_max;
            if max_sg > 0 && max_sg < 32 {
                max_sg
            } else {
                32
            }
        };
        let k = self.kernel_params(
            "rmsnorm",
            crate::kernels::rmsnorm_spv(),
            3,
            12,
            crate::spec::KernelParams::multi(sg, (256 / sg).max(1)),
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.run_kernel(k, &[x, w], rows * dim, &push, rows as u32) // one workgroup per row
    }

    /// RoPE (ggml NORM, interleaved pairs) over `x` laid out `[t, n_heads, hd]`.
    #[cfg(test)]
    pub(crate) fn rope(
        &self,
        x: &[f32],
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
    ) -> Result<Vec<f32>> {
        // push_size 32 must match rope.comp's full PC block (…, out_base, pos_stride) AND the
        // recorder's `kernel("rope", …, 32)` — the kernel cache is shared by name, so a smaller
        // range here would create a pipeline layout that doesn't contain the shader's block
        // (VUID-VkComputePipelineCreateInfo-layout-10069).
        let k = self.kernel("rope", crate::kernels::rope_spv(), 3, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&0u32.to_ne_bytes()); // pos_offset
        push[24..28].copy_from_slice(&0u32.to_ne_bytes()); // out_base (eager: write at row 0)
        push[28..32].copy_from_slice(&1u32.to_ne_bytes()); // pos_stride
        let groups = (t * n_heads) as u32;
        let freqs = infr_core::math::rope_freqs(theta, rope_dim);
        self.run_kernel(k, &[x, &freqs], t * n_heads * hd, &push, groups)
    }

    /// SwiGLU activation: `y[i] = silu(gate[i]) * up[i]`.
    #[cfg(test)]
    pub(crate) fn silu_mul(&self, gate: &[f32], up: &[f32], n: usize) -> Result<Vec<f32>> {
        let k = self.kernel("silu_mul", crate::kernels::silu_mul_spv(), 3, 36);
        // Full params: the trailing `do_clamp`/`limit` pair stays zero (this eager helper has no
        // SwiGLU-clamp caller), but must be PUSHED or the shader reads stale words.
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        self.run_kernel(k, &[gate, up], n, &push, (n as u32).div_ceil(64))
    }

    /// Elementwise add: `y[i] = a[i] + b[i]`.
    #[cfg(test)]
    pub(crate) fn add(&self, a: &[f32], b: &[f32], n: usize) -> Result<Vec<f32>> {
        let k = self.kernel("add", crate::kernels::add_spv(), 3, 4);
        self.run_kernel(
            k,
            &[a, b],
            n,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(256),
        )
    }

    /// Causal GQA attention (online softmax). q `[t, nh, hd]`, k/v `[t, nkv, hd]` → `[t, nh, hd]`.
    /// Requires `hd <= 128`.
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the host operands and the four dimensions that shape them"
    )]
    pub(crate) fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        t: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) -> Result<Vec<f32>> {
        assert!(hd <= 128, "attention kernel supports hd<=128");
        let kern = self.kernel("attention", crate::kernels::attention_spv(), 4, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        let groups = (t * nh).div_ceil(crate::recorder::ATTENTION_WG) as u32;
        self.run_kernel(kern, &[q, k, v], t * nh * hd, &push, groups)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use infr_core::backend::Buffer;
    use std::sync::Arc;

    /// Host RoPE over `x` `[t, nh, hd]` as `rope.comp` computes it: token `p` at position
    /// `pos0 + p`, the first `rd` lanes rotated (interleaved NORM pairs, or NEOX split halves), the
    /// angle divided by `ff[pair]` when given and its sine negated for the backward build, and
    /// lanes `rd..hd` passed through.
    #[expect(
        clippy::too_many_arguments,
        reason = "one test case's inputs and shape, each read on its own"
    )]
    pub fn host_rope(
        x: &[f32],
        t: usize,
        nh: usize,
        hd: usize,
        rd: usize,
        theta: f32,
        pos0: usize,
        ff: Option<&[f32]>,
        neox: bool,
        backward: bool,
    ) -> Vec<f32> {
        let mut want = x.to_vec();
        let hf = rd / 2;
        for p in 0..t {
            for h in 0..nh {
                let base = (p * nh + h) * hd;
                for i in 0..hf {
                    let freq = (theta as f64).powf(-2.0 * i as f64 / rd as f64) as f32;
                    let mut ang = (pos0 + p) as f32 * freq;
                    if let Some(ff) = ff {
                        ang /= ff[i];
                    }
                    let (mut s, co) = ang.sin_cos();
                    if backward {
                        s = -s;
                    }
                    let (i0, i1) = if neox {
                        (i, i + hf)
                    } else {
                        (2 * i, 2 * i + 1)
                    };
                    let (a, b) = (x[base + i0], x[base + i1]);
                    want[base + i0] = a * co - b * s;
                    want[base + i1] = a * s + b * co;
                }
            }
        }
        want
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rmsnorm_matches_host() {
        let be = VulkanBackend::new().unwrap();
        let (rows, dim, eps) = (3usize, 8usize, 1e-5f32);
        let x: Vec<f32> = (0..rows * dim).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let w: Vec<f32> = (0..dim).map(|i| 1.0 + i as f32 * 0.05).collect();
        let got = be.rmsnorm(&x, &w, rows, dim, eps).unwrap();
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let scale = 1.0 / (ms + eps).sqrt();
            for i in 0..dim {
                let want = row[i] * scale * w[i];
                assert!(
                    (got[r * dim + i] - want).abs() < 1e-4,
                    "{} vs {}",
                    got[r * dim + i],
                    want
                );
            }
        }
    }

    fn run_rope_angle_test(be: &VulkanBackend, mode: u32, n: usize, x: &[f32]) -> Vec<f32> {
        let spv = crate::kernels::spv_words(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/rope_angle_test.spv"
        )));
        let k = be.kernel("rope_angle_test", &spv, 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&mode.to_ne_bytes());
        let out_len = if mode == 0 { 2 * n } else { n };
        be.run_kernel(k, &[x], out_len, &push, (n as u32).div_ceil(64))
            .unwrap()
    }

    /// `exact_div.glsl` routes non-finite (quiet/signaling NaN, `+Inf`, `-Inf`) and signed zero
    /// operands identically to the host's binary32 `a / b`, including sign bits of zeros and
    /// infinities.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn exact_div_routes_nonfinite_and_zero_operands_like_cpu() {
        let be = VulkanBackend::new().unwrap();
        let vals = [
            0.0f32,
            -0.0,
            1e-40,
            -3e-41,
            1.0,
            -1.0,
            3.0,
            -3.0,
            1e38,
            -3.4e38,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xff80_0001),
            f32::from_bits(0x7fff_ffff),
        ];
        let pairs: Vec<f32> = vals
            .iter()
            .flat_map(|&a| vals.iter().flat_map(move |&b| [a, b]))
            .collect();
        let n = pairs.len() / 2;
        let got = run_rope_angle_test(&be, 1, n, &pairs);
        for (&[a, b], &g) in pairs.as_chunks::<2>().0.iter().zip(&got) {
            let want = a / b;
            let ok = if want.is_nan() {
                g.is_nan()
            } else {
                g.to_bits() == want.to_bits()
            };
            assert!(
                ok,
                "exact_div({:#010x} [{}], {:#010x} [{}]) = {:#010x} [{}], expected {:#010x} [{}]",
                a.to_bits(),
                a,
                b.to_bits(),
                b,
                g.to_bits(),
                g,
                want.to_bits(),
                want
            );
        }
        println!("exact_div nonfinite+zero: {n} pairs match CPU bits");
    }

    /// rope_angle.glsl, which every RoPE shader takes its angle from, against the host: `sin`
    /// and `cos` against f64 over the RoPE domain (to its 2^24 limit, densely around the odd
    /// multiples of pi/4, plus tiny and negative angles, and NaN past the limit), and the divide
    /// the rotary shaders take (`exact_div`, correctly rounded) on RoPE's own quotients, bit for bit
    /// against the CPU's binary32 `a / b`, and the driver's `/` on the same quotients within the
    /// 2.5 ULP Vulkan allows it, for comparison (the frequencies are the CPU's own table, see
    /// `rope_freq_table_is_the_cpu_table_built_once`). `exact_div` also takes the special values
    /// (zero, infinity, subnormal and overflowing operands). The trig bound follows from the
    /// reduction: `r` is within about 2^-24 ABSOLUTE of `x - k*pi/2` over the domain, however
    /// small `r` is, and the polynomials and the final rounding add about another 2^-24, so
    /// [`super::ROPE_SINCOS_ABS`] absolute has room; below pi/4 there is no reduction and the
    /// bound is 2 ulp of the result. The GLSL built-ins miss it on drivers that use the 2^-11 the
    /// spec allows.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rope_angle_matches_f64() {
        let be = VulkanBackend::new().unwrap();
        let run =
            |mode: u32, n: usize, x: &[f32]| -> Vec<f32> { run_rope_angle_test(&be, mode, n, x) };

        // The divide, against binary32 `/`: RoPE's own angle-by-divisor quotients and a spread
        // of operand magnitudes.
        let mut pairs: Vec<f32> = Vec::new();
        for pos in (0..131072u32).step_by(509) {
            for (i, f) in infr_core::math::rope_freqs(5e5, 64).iter().enumerate() {
                pairs.extend([pos as f32 * f, 1.0 + i as f32 * 0.25]);
                // gemma4's "never rotate" divisor.
                pairs.extend([pos as f32 * f, 1e30]);
            }
        }
        let mut rng = rngr::XorShift32::new(0x2545_f491);
        for _ in 0..1 << 16 {
            let mut next = || {
                let seed = rng.next_u32();
                // Exponents within 2^-20..2^20, any significand: normal operands and quotient.
                f32::from_bits((seed & 0x007f_ffff) | ((107 + (seed >> 23) % 41) << 23))
            };
            pairs.extend([next(), next()]);
        }
        // `exact_div` is the CPU's binary32 quotient, bit for bit.
        let got = run(1, pairs.len() / 2, &pairs);
        let bad: Vec<_> = pairs
            .chunks(2)
            .zip(&got)
            .filter(|(ab, g)| (ab[0] / ab[1]).to_bits() != g.to_bits())
            .take(8)
            .map(|(ab, g)| (ab[0], ab[1], *g))
            .collect();
        assert!(
            bad.is_empty(),
            "exact_div differs from the CPU a / b: {bad:?}"
        );
        let special = [
            0.0f32,
            -0.0,
            1e-40,
            -3e-41,
            1.0,
            3.0,
            1e38,
            3.4e38,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let sp: Vec<f32> = special
            .iter()
            .flat_map(|&a| special.iter().flat_map(move |&b| [a, b]))
            .collect();
        let got_sp = run(1, sp.len() / 2, &sp);
        for (ab, g) in sp.chunks(2).zip(&got_sp) {
            let want = ab[0] / ab[1];
            assert!(
                want.to_bits() == g.to_bits() || (want.is_nan() && g.is_nan()),
                "exact_div({}, {}) = {g}, the CPU's {want}",
                ab[0],
                ab[1]
            );
        }
        // The driver's `/` is held only to the 2.5 ULP Vulkan allows (an ULP being the spacing of
        // binary32 around the exact quotient, read in f64).
        let got = run(2, pairs.len() / 2, &pairs);
        let dist = |ab: &[f32], g: f32| {
            let exact = ab[0] as f64 / ab[1] as f64;
            let spacing =
                2f64.powi(exact.abs().max(f32::MIN_POSITIVE as f64).log2().floor() as i32 - 23);
            (g as f64 - exact).abs() / spacing
        };
        let worst_div = pairs
            .chunks(2)
            .zip(&got)
            .map(|(ab, g)| dist(ab, *g))
            .fold(0f64, infr_testkit::nan_max64);
        println!(
            "the driver's `/` over {} quotients: worst {worst_div:.2} ULP",
            got.len()
        );
        assert!(
            worst_div <= 2.5,
            "the driver's `/` is more than 2.5 ULP from the exact quotient: {worst_div}"
        );

        // sin and cos over the RoPE domain.
        let mut xs: Vec<f32> = (0..1 << 20)
            .map(|i| i as f32 * (1.25 * 131072.0 / (1 << 20) as f32))
            .collect();
        for &theta in &[1e4f32, 5e5, 1e6] {
            let freqs = infr_core::math::rope_freqs(theta, 128);
            for pos in (0..131072u32).step_by(61) {
                xs.extend(freqs.iter().step_by(7).map(|f| pos as f32 * f));
            }
        }
        // Positions to the domain limit, where pair 0's angle (its frequency is 1) is the
        // position itself: a spread, and dense samples around the odd multiples of pi/4, where
        // a rounded `x * 2/pi` picks the wrong quadrant.
        let mut rng = rngr::XorShift32::new(0x9e37_79b9);
        let mut next = move || rng.next_u32();
        let limit = infr_core::math::ROPE_ANGLE_MAX;
        xs.extend(
            (0..1 << 18).map(|_| 131072.0 + (next() >> 8) as f32 * (limit - 131072.0) / limit),
        );
        let odd_max = (limit as f64 / std::f64::consts::FRAC_PI_4) as u32 / 2;
        for _ in 0..1 << 16 {
            let j = 2 * (next() % odd_max) + 1;
            let c = (j as f64 * std::f64::consts::FRAC_PI_4) as f32;
            for d in -3i32..=3 {
                let v = f32::from_bits(c.to_bits().wrapping_add_signed(d));
                if v <= limit {
                    xs.push(v);
                }
            }
        }
        xs.push(limit);
        xs.extend((0..126).map(|e| 2f32.powi(-e)));
        xs.extend([1e-30f32, 3e-8]);
        // The quadrant boundaries and their binary32 neighbours.
        use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
        for c in [FRAC_PI_4, FRAC_PI_2, PI, 3.0 * FRAC_PI_2, TAU] {
            xs.extend([
                c,
                f32::from_bits(c.to_bits() - 1),
                f32::from_bits(c.to_bits() + 1),
            ]);
        }
        let neg: Vec<f32> = xs.iter().map(|x| -x).collect();
        xs.extend(neg);
        let got = run(0, xs.len(), &xs);
        let ulp = |v: f64| {
            let v = v.abs().max(f32::MIN_POSITIVE as f64);
            2f64.powi(v.log2().floor() as i32 - 23)
        };
        let (mut worst_abs, mut worst_ulp) = (0f64, 0f64);
        let mut bad = Vec::new();
        for (i, &x) in xs.iter().enumerate() {
            let xd = x as f64;
            for (g, w) in [(got[2 * i], xd.sin()), (got[2 * i + 1], xd.cos())] {
                let err = (g as f64 - w).abs();
                let ok = if xd.abs() < std::f64::consts::FRAC_PI_4 {
                    worst_ulp = worst_ulp.max(err / ulp(w));
                    err <= 2.0 * ulp(w)
                } else {
                    worst_abs = worst_abs.max(err);
                    err <= super::ROPE_SINCOS_ABS
                };
                if !ok && bad.len() < 8 {
                    bad.push((x, g, w));
                }
            }
        }
        println!(
            "rope_sincos over {} angles: worst {worst_abs:.3e} absolute (|x| >= pi/4), \
             {worst_ulp:.2} ulp (|x| < pi/4)",
            xs.len()
        );
        assert!(bad.is_empty(), "rope_sincos misses its bound: {bad:?}");
        let past = [f32::from_bits(limit.to_bits() + 1), 3e7, 1e10, -1e10];
        let got = run(0, past.len(), &past);
        assert!(
            got.iter().all(|v| v.is_nan()),
            "rope_sincos past 2^24 must be NaN: {past:?} -> {got:?}"
        );
    }

    /// The frequency table every rotary kernel binds holds [`infr_core::math::rope_freqs`] bit for
    /// bit, and a second request for the same shape returns the same buffer rather than uploading
    /// another (red if `rope_freq_table` builds per call or keys on less than theta and rope_dim).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rope_freq_table_is_the_cpu_table_built_once() {
        let be = VulkanBackend::new().unwrap();
        let read = |b: &dyn Buffer| {
            let mut bytes = vec![0u8; b.len_bytes()];
            be.download(b, &mut bytes).unwrap();
            bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
        };
        for (theta, d) in [(1e4f32, 128usize), (1e6, 128), (5e5, 64), (12345.678, 512)] {
            let t = be.rope_freq_table(theta, d).unwrap();
            let want: Vec<u32> = infr_core::math::rope_freqs(theta, d)
                .iter()
                .map(|f| f.to_bits())
                .collect();
            assert_eq!(read(t.as_ref()), want, "theta {theta} rope_dim {d}");
            assert!(Arc::ptr_eq(&t, &be.rope_freq_table(theta, d).unwrap()));
        }
        let a = be.rope_freq_table(1e4, 128).unwrap();
        assert!(!Arc::ptr_eq(&a, &be.rope_freq_table(1e6, 128).unwrap()));
        assert!(!Arc::ptr_eq(&a, &be.rope_freq_table(1e4, 64).unwrap()));
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rope_matches_host() {
        let be = VulkanBackend::new().unwrap();
        // More (token, head) pairs than one workgroup holds, the last workgroup ragged, so a grid
        // sized short of them leaves rows un-roped.
        let (t, nh, hd, rd, theta) = (13usize, 11usize, 8usize, 8usize, 10000.0f32);
        let x: Vec<f32> = (0..t * nh * hd).map(|i| (i as f32) * 0.03).collect();
        let got = be.rope(&x, t, nh, hd, rd, theta).unwrap();
        // host reference (ggml NORM interleaved)
        let want = host_rope(&x, t, nh, hd, rd, theta, 0, None, false, false);
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
    }

    /// More rotation pairs than `rope.comp` has lanes in a workgroup: every pair must rotate.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rope_wider_than_a_workgroup_matches_host() {
        let be = VulkanBackend::new().unwrap();
        let hd = 2 * (2 * crate::recorder::ROPE_WG + 16);
        let (t, nh, theta) = (3usize, 5usize, 1e4f32);
        let x: Vec<f32> = (0..t * nh * hd).map(|i| (i as f32 * 0.37).sin()).collect();
        let got = be.rope(&x, t, nh, hd, hd, theta).unwrap();
        let want = host_rope(&x, t, nh, hd, hd, theta, 0, None, false, false);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, infr_testkit::nan_max);
        assert!(worst < 1e-6, "worst |gpu - host| {worst:e}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn silu_mul_matches_host() {
        let be = VulkanBackend::new().unwrap();
        let n = 100usize;
        let gate: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 2.0).collect();
        let up: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02).collect();
        let got = be.silu_mul(&gate, &up, n).unwrap();
        for i in 0..n {
            let g = gate[i];
            let want = (g / (1.0 + (-g).exp())) * up[i];
            assert!((got[i] - want).abs() < 1e-4, "{} vs {}", got[i], want);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn add_matches_host() {
        let be = VulkanBackend::new().unwrap();
        let n = 100usize;
        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5).collect();
        let got = be.add(&a, &b, n).unwrap();
        for i in 0..n {
            assert!((got[i] - (a[i] + b[i])).abs() < 1e-4);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_matches_host() {
        let be = VulkanBackend::new().unwrap();
        // More (token, head) pairs than one workgroup holds, the last workgroup ragged, so a grid
        // sized short of them leaves rows unwritten (the readback buffer starts zeroed, which no
        // row of this output is).
        let (t, nh, nkv, hd) = (13usize, 12usize, 4usize, 8usize);
        let q: Vec<f32> = (0..t * nh * hd).map(|i| (i as f32 * 0.013).sin()).collect();
        let k: Vec<f32> = (0..t * nkv * hd)
            .map(|i| (i as f32 * 0.017).cos())
            .collect();
        let v: Vec<f32> = (0..t * nkv * hd).map(|i| 0.1 + i as f32 * 0.011).collect();
        let (got, grids) = crate::recorder::capture_test_grids(|| {
            be.attention(&q, &k, &v, t, nh, nkv, hd).unwrap()
        });
        crate::kernel_precision::attention::check_online_attention(
            &q,
            &k,
            &v,
            (t, nh, nkv, hd),
            &got,
        )
        .unwrap_or_else(|why| panic!("attn.comp against its emulation: {why}"));
        // One thread per (token, head) pair: the grid is the pairs in `ATTENTION_WG`-wide groups.
        let groups = (t * nh).div_ceil(crate::recorder::ATTENTION_WG) as u32;
        assert_eq!(grids, [("attention", [groups, 1, 1])]);
    }

    /// Without push descriptors each binding holds a set from a pool of its own. Two bindings of
    /// one kernel, both made before either is recorded, each dispatch over the buffers they name;
    /// each destroys its pool when dropped, and so does one whose set cannot be allocated.
    #[test]
    #[ignore = "needs a Vulkan device"]
    fn two_classic_bindings_of_one_kernel_each_keep_their_own_buffers() {
        const N: usize = 64;
        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.push_desc = false;
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("vulkan backend");
        let k = be.kernel("add", crate::kernels::add_spv(), 3, 4);
        let buffer = |v: f32, usage| {
            let b = be.alloc(N * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&[v; N]))
                .unwrap();
            b
        };
        let sets: Vec<[Box<dyn Buffer>; 3]> = [(1.0, 2.0), (30.0, 40.0)]
            .iter()
            .map(|&(a, b)| {
                [
                    buffer(a, BufferUsage::Staging),
                    buffer(b, BufferUsage::Staging),
                    buffer(0.0, BufferUsage::Readback),
                ]
            })
            .collect();
        let binds: Vec<EagerBind<'_>> = sets
            .iter()
            .map(|bufs| {
                let vk_bufs = bufs
                    .each_ref()
                    .map(|b| as_vk_buf(b.as_ref()).unwrap().buffer);
                be.eager_bind(&k, &vk_bufs).unwrap()
            })
            .collect();
        for bind in &binds {
            assert!(bind.set.is_some(), "the binding is a classic one");
            be.one_shot(|cmd| {
                // SAFETY: `cmd` is `one_shot`'s, recorded on this thread alone; the kernel is in
                // `be`'s cache, which lives as long as `be`, and it, the binding and its buffers
                // outlive the call, which waits for the submission.
                unsafe {
                    be.shared.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        k.pipeline,
                    );
                    bind.bind(cmd, k.pipeline_layout);
                    be.shared.device.cmd_push_constants(
                        cmd,
                        k.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &(N as u32).to_ne_bytes(),
                    );
                    be.shared.device.cmd_dispatch(cmd, 1, 1, 1);
                }
            })
            .unwrap();
        }
        for (bufs, want) in sets.iter().zip([3.0f32, 70.0]) {
            let mut got = [0.0f32; N];
            be.download(bufs[2].as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            assert_eq!(got, [want; N]);
        }
        let freed = TEST_EAGER_POOLS_FREED.with(std::cell::Cell::get);
        drop(binds);
        assert_eq!(
            TEST_EAGER_POOLS_FREED.with(std::cell::Cell::get),
            freed + 2,
            "each binding destroys its pool"
        );

        // A set that cannot be allocated: the call fails and the pool made for it is destroyed.
        let vk_bufs = sets[0]
            .each_ref()
            .map(|b| as_vk_buf(b.as_ref()).unwrap().buffer);
        crate::TEST_DESC_SETS_LEFT.with(|n| n.set(Some(0)));
        let failed = be.eager_bind(&k, &vk_bufs).map(drop);
        crate::TEST_DESC_SETS_LEFT.with(|n| n.set(None));
        assert!(failed.is_err(), "bound without a set");
        assert_eq!(
            TEST_EAGER_POOLS_FREED.with(std::cell::Cell::get),
            freed + 3,
            "the pool of a failed binding is destroyed"
        );
    }
}
