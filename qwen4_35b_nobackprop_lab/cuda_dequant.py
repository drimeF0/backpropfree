"""Compiled CUDA kernels for fast Q4_K and Q6_K -> fp16 dequantization on Tesla T4."""

from __future__ import annotations

import hashlib
import os
import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <stdint.h>

__global__ void dequant_q4_k_kernel(const uint8_t* __restrict__ blocks, __half* __restrict__ out, int64_t n_blocks) {
    int64_t blk_idx = blockIdx.x;
    if (blk_idx >= n_blocks) return;
    int tid = threadIdx.x; // 0..255

    const uint8_t* b = blocks + blk_idx * 144;
    __half d_h = *reinterpret_cast<const __half*>(b);
    __half dmin_h = *reinterpret_cast<const __half*>(b + 2);
    float d = __half2float(d_h);
    float dmin = __half2float(dmin_h);

    const uint8_t* scales = b + 4;
    const uint8_t* qs = b + 16;

    int j = tid >> 6;         // 0..3
    int rem = tid & 63;
    int nibble = rem >> 5;    // 0..1
    int l = rem & 31;         // 0..31
    int sb = (j << 1) | nibble; // 0..7

    uint8_t sc, mn;
    if (sb < 4) {
        sc = scales[sb] & 0x3F;
        mn = scales[sb + 4] & 0x3F;
    } else {
        int r = sb - 4;
        sc = (scales[r + 8] & 0x0F) | ((scales[r] >> 2) & 0x30);
        mn = (scales[r + 8] >> 4) | ((scales[r + 4] >> 2) & 0x30);
    }

    uint8_t qbyte = qs[(j << 5) + l];
    uint8_t q = (qbyte >> (nibble << 2)) & 0x0F;
    float val = d * float(sc) * float(q) - dmin * float(mn);
    out[blk_idx * 256 + tid] = __float2half(val);
}

__global__ void dequant_q6_k_kernel(const uint8_t* __restrict__ blocks, __half* __restrict__ out, int64_t n_blocks) {
    int64_t blk_idx = blockIdx.x;
    if (blk_idx >= n_blocks) return;
    int tid = threadIdx.x; // 0..255

    const uint8_t* b = blocks + blk_idx * 210;
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(b + 192);
    __half d_h = *reinterpret_cast<const __half*>(b + 208);
    float d = __half2float(d_h);

    int half_blk = tid >> 7;        // 0..1
    int e_in = tid & 127;           // 0..127
    int nibble_l = e_in >> 6;       // 0..1
    int pos_l = e_in & 63;          // 0..63
    uint8_t ql_v = (ql[half_blk * 64 + pos_l] >> (nibble_l << 2)) & 0x0F;

    int crumb = e_in >> 5;          // 0..3
    int pos_h = e_in & 31;          // 0..31
    uint8_t qh_v = (qh[half_blk * 32 + pos_h] >> (crumb << 1)) & 0x03;

    int q = int(ql_v | (qh_v << 4)) - 32;
    int sb = tid >> 4;              // 0..15
    float val = d * float(scales[sb]) * float(q);
    out[blk_idx * 256 + tid] = __float2half(val);
}

torch::Tensor dequant_q4_k_cuda(torch::Tensor blocks) {
    TORCH_CHECK(blocks.is_cuda() && blocks.dtype() == torch::kUInt8 && blocks.is_contiguous());
    c10::cuda::CUDAGuard device_guard(blocks.device());
    int64_t total_bytes = blocks.numel();
    TORCH_CHECK(total_bytes % 144 == 0);
    int64_t n_blocks = total_bytes / 144;
    auto out = torch::empty({n_blocks, 256}, blocks.options().dtype(torch::kFloat16));
    if (n_blocks > 0) {
        dequant_q4_k_kernel<<<n_blocks, 256>>>(blocks.data_ptr<uint8_t>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_blocks);
    }
    return out;
}

torch::Tensor dequant_q6_k_cuda(torch::Tensor blocks) {
    TORCH_CHECK(blocks.is_cuda() && blocks.dtype() == torch::kUInt8 && blocks.is_contiguous());
    c10::cuda::CUDAGuard device_guard(blocks.device());
    int64_t total_bytes = blocks.numel();
    TORCH_CHECK(total_bytes % 210 == 0);
    int64_t n_blocks = total_bytes / 210;
    auto out = torch::empty({n_blocks, 256}, blocks.options().dtype(torch::kFloat16));
    if (n_blocks > 0) {
        dequant_q6_k_kernel<<<n_blocks, 256>>>(blocks.data_ptr<uint8_t>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()), n_blocks);
    }
    return out;
}
"""

_CPP_SRC = r"""
torch::Tensor dequant_q4_k_cuda(torch::Tensor blocks);
torch::Tensor dequant_q6_k_cuda(torch::Tensor blocks);
"""

_EXT = None


def get_cuda_dequant_ext():
    global _EXT
    if _EXT is None and torch.cuda.is_available():
        src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:8]
        build_dir = f"/tmp/torch_ext_q4k_{os.getuid()}_{src_hash}"
        os.makedirs(build_dir, exist_ok=True)
        _EXT = load_inline(
            name="qwen4_gguf_dequant_cuda",
            cpp_sources=[_CPP_SRC],
            cuda_sources=[_CUDA_SRC],
            functions=["dequant_q4_k_cuda", "dequant_q6_k_cuda"],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT
