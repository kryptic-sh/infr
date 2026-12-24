//! The eager coopmat GEMMs on [`VulkanBackend`]: one blocking dispatch from host slices, for the
//! parity tests and the benches.

use ash::vk;
use half::f16;
use infr_core::{backend::BufferUsage, error::Result, Backend};

use super::*;
use crate::{as_vk_buf, VulkanBackend};

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// mul_mm-style warp-tiled coopmat GEMM `C[m,n]=A[m,k]·B[k,n]`. m,n %128, k %16.
    ///
    /// # Panics
    ///
    /// On a shape outside those multiples, or `a` or `b` of another length than it gives.
    pub(crate) fn matmul_warp(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        assert!(m.is_multiple_of(128) && n.is_multiple_of(128) && k.is_multiple_of(16));
        let kern = self.kernel_sg(
            "native_gemm_warp_ab_f16",
            native_gemm_warp_ab_f16_spv(),
            3,
            12,
            32,
        );
        self.run_gemm(kern, a, b, m, k, n, (n / 128) as u32, (m / 128) as u32)
    }

    /// Tiled cooperative-matrix GEMM (shared-memory, 64x64 tiles): `C[m,n]=A[m,k]*B[k,n]`.
    /// f16 inputs, f32 output. v1 requires m,n multiples of 64 and k multiple of 32.
    ///
    /// # Panics
    ///
    /// On a shape outside those multiples, or `a` or `b` of another length than it gives.
    pub(crate) fn matmul_f16(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        assert!(
            m.is_multiple_of(64) && n.is_multiple_of(64) && k.is_multiple_of(32),
            "tiled coopmat GEMM needs m,n %64 and k %32 (got {m},{k},{n})"
        );
        let kern = self.kernel_sg("native_gemm_ab_f16", native_gemm_ab_f16_spv(), 3, 12, 32);
        self.run_gemm(kern, a, b, m, k, n, (n / 64) as u32, (m / 64) as u32)
    }

    /// Benchmark ONLY the tiled GEMM dispatch (weights pre-uploaded as f16; no host
    /// conversion / transfer in the loop). Returns avg seconds per dispatch.
    pub(crate) fn bench_tiled_gemm(
        &self,
        m: usize,
        k: usize,
        n: usize,
        iters: usize,
    ) -> Result<f64> {
        let kern = self.kernel_sg("native_gemm_ab_f16", native_gemm_ab_f16_spv(), 3, 12, 32);
        let a16 = vec![0u16; m * k];
        let b16 = vec![0u16; k * n];
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging)?;
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging)?;
        let buf_c = self.alloc(m * n * 4, BufferUsage::Activations)?;
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))?;
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))?;

        let bufs = [
            as_vk_buf(buf_a.as_ref())?.buffer,
            as_vk_buf(buf_b.as_ref())?.buffer,
            as_vk_buf(buf_c.as_ref())?.buffer,
        ];
        let (gx, gy) = ((n / 64) as u32, (m / 64) as u32);
        self.kernel_limits()
            .check_grid(kern.name, [gx, gy, 1])
            .map_err(infr_core::error::backend)?;
        let binding = self.eager_bind(&kern, &bufs)?;

        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());

        let dispatch = || {
            let shared = &self.shared;
            // SAFETY: `cmd` is the buffer `one_shot` is recording; `kern` is a cached pipeline of
            // this backend, `binding` was built for it, and the push constants are its 12 bytes.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
                binding.bind(cmd, kern.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    kern.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                shared.device.cmd_dispatch(cmd, gx, gy, 1);
            })
        };
        dispatch()?; // warm
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dispatch()?;
        }
        Ok(t.elapsed().as_secs_f64() / iters as f64)
    }

    /// Benchmark the mul_mm-style warp-tiled GEMM (m,n %128, k %16). Returns avg sec/dispatch.
    pub(crate) fn bench_warp_gemm(
        &self,
        m: usize,
        k: usize,
        n: usize,
        iters: usize,
    ) -> Result<f64> {
        let kern = self.kernel_sg(
            "native_gemm_warp_ab_f16",
            native_gemm_warp_ab_f16_spv(),
            3,
            12,
            32,
        );
        let a16 = vec![0u16; m * k];
        let b16 = vec![0u16; k * n];
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging)?;
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging)?;
        let buf_c = self.alloc(m * n * 4, BufferUsage::Activations)?;
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))?;
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))?;
        let bufs = [
            as_vk_buf(buf_a.as_ref())?.buffer,
            as_vk_buf(buf_b.as_ref())?.buffer,
            as_vk_buf(buf_c.as_ref())?.buffer,
        ];
        let (gx, gy) = ((n / 128) as u32, (m / 128) as u32);
        self.kernel_limits()
            .check_grid(kern.name, [gx, gy, 1])
            .map_err(infr_core::error::backend)?;
        let binding = self.eager_bind(&kern, &bufs)?;
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
        let dispatch = || {
            let shared = &self.shared;
            // SAFETY: `cmd` is the buffer `one_shot` is recording; `kern` is a cached pipeline of
            // this backend, `binding` was built for it, and the push constants are its 12 bytes.
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
                binding.bind(cmd, kern.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    kern.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                shared.device.cmd_dispatch(cmd, gx, gy, 1);
            })
        };
        dispatch()?; // warm
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dispatch()?;
        }
        Ok(t.elapsed().as_secs_f64() / iters as f64)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the kernel, the two operands, the shape and the grid"
    )]
    fn run_gemm(
        &self,
        kern: crate::ops::ComputeKernel,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        gx: u32,
        gy: u32,
    ) -> Result<Vec<f32>> {
        assert_eq!(a.len(), m * k);
        assert_eq!(b.len(), k * n);

        let a16: Vec<u16> = a.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
        let b16: Vec<u16> = b.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging)?;
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging)?;
        let buf_c = self.alloc(m * n * 4, BufferUsage::Readback)?;
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))?;
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))?;

        let bufs = [
            as_vk_buf(buf_a.as_ref())?.buffer,
            as_vk_buf(buf_b.as_ref())?.buffer,
            as_vk_buf(buf_c.as_ref())?.buffer,
        ];
        self.kernel_limits()
            .check_grid(kern.name, [gx, gy, 1])
            .map_err(infr_core::error::backend)?;
        let binding = self.eager_bind(&kern, &bufs)?;

        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());

        let shared = &self.shared;
        // SAFETY: `cmd` is the buffer `one_shot` is recording; `kern` is a cached pipeline of
        // this backend, `binding` was built for it, and the push constants are its 12 bytes.
        self.one_shot(|cmd| unsafe {
            shared
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
            binding.bind(cmd, kern.pipeline_layout);
            shared.device.cmd_push_constants(
                cmd,
                kern.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            );
            shared.device.cmd_dispatch(cmd, gx, gy, 1);
        })?;

        let mut c_bytes = vec![0u8; m * n * 4];
        self.download(buf_c.as_ref(), &mut c_bytes)?;
        Ok(bytemuck::cast_slice(&c_bytes).to_vec())
    }
}
