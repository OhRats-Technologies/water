"""Fused NVRTC CUDA kernel for exact Per-Survivor Pair-Feedback Viterbi (PS-B2).

Replaces the 32-step + 32-traceback Python loop in `viterbi_encode_2d_ps_feedback`
with one warp-per-lane CUDA kernel that keeps all survivor errors, DP costs, and
backpointers inside shared memory and registers. Bit-exact tie-breaking with
PyTorch `cost.min(dim=1)` (strict `<` in `(prev_s, q_idx)` order).
"""
from __future__ import annotations

import ctypes
import functools
from typing import Tuple

import torch

from water.targets.cuda import compile_source, driver

_KERNEL_SRC = r"""
extern "C" __global__ void viterbi_ps_b2_kernel(
    const float* __restrict__ base_tgt,   // (B, 2, 16, 2)
    const float* __restrict__ wp_blk,     // (B, 2, 16, 2)
    const float* __restrict__ M_in,       // (16, 2, 16, 2)
    const float* __restrict__ D_in,       // (16, 2, 2)
    const float* __restrict__ cb_sb,      // (N_STATES, N_BRANCHES, 2)
    int* __restrict__ out_br,             // (B, 32)
    float* __restrict__ out_dec,          // (B, 2, 16, 2)
    int B
) {
    constexpr int NS = __N_STATES__;
    constexpr int NB = __N_BRANCHES__;
    constexpr int KPN = NB / NS;

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;  // 0..NS-1 (one thread per state, single warp NS <= 32)

    // Ping-pong survivor error buffer: [2][NS][2_halves][16_pairs][2_xy] = 4096 floats (16 KB max at NS=32)
    __shared__ float surv_err[2][NS][2][16][2];
    __shared__ float s_dp[NS];
    __shared__ float s_zD[NS][2];
    __shared__ float s_zn2[NS];
    __shared__ short back_s[32][NS];
    __shared__ short back_br[32][NS];

    // Preload base_tgt and wp_blk for this lane (64 floats each) into SMEM
    __shared__ float s_bt[2][16][2];
    __shared__ float s_wp[2][16][2];
    for (int i = tid; i < 64; i += NS) {
        int half = i >> 5;
        int pair = (i >> 1) & 15;
        int c = i & 1;
        s_bt[half][pair][c] = base_tgt[b * 64 + i];
        s_wp[half][pair][c] = wp_blk[b * 64 + i];
    }

    s_dp[tid] = (tid == 0) ? 0.0f : 1e9f;
    // Zero initial survivor errors
    for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 16; ++j) {
            surv_err[0][tid][h][j][0] = 0.0f;
            surv_err[0][tid][h][j][1] = 0.0f;
        }
    }
    __syncthreads();

    int cur_buf = 0;
    for (int t = 0; t < 32; ++t) {
        const int s_pair = t >> 1;
        const int half = t & 1;

        // Load 2x2 Schur pivot D_s
        const float d00 = D_in[s_pair * 4 + 0];
        const float d01 = D_in[s_pair * 4 + 1];
        const float d10 = D_in[s_pair * 4 + 2];
        const float d11 = D_in[s_pair * 4 + 3];

        // 1. Each thread `tid` computes target z for predecessor state `tid`
        float zx = s_bt[half][s_pair][0];
        float zy = s_bt[half][s_pair][1];
        for (int j = 0; j < s_pair; ++j) {
            const float ex = surv_err[cur_buf][tid][half][j][0];
            const float ey = surv_err[cur_buf][tid][half][j][1];
            // M_in[j, c, s_pair, d] -> flat index ((j * 2 + c) * 16 + s_pair) * 2 + d
            const int base0 = ((j * 2 + 0) * 16 + s_pair) * 2;
            const int base1 = ((j * 2 + 1) * 16 + s_pair) * 2;
            zx += ex * M_in[base0 + 0] + ey * M_in[base1 + 0];
            zy += ex * M_in[base0 + 1] + ey * M_in[base1 + 1];
        }
        const float zDx = zx * d00 + zy * d10;
        const float zDy = zx * d01 + zy * d11;
        s_zD[tid][0] = zDx;
        s_zD[tid][1] = zDy;
        s_zn2[tid] = zDx * zx + zDy * zy;
        __syncthreads();

        // 2. Each thread `tid` now acts as NEXT state `ns = tid` and minimizes over (prev_s, q_idx)
        float best_cost = 1e30f;
        int best_ps = 0;
        int best_br = tid;
        float best_cx = 0.0f;
        float best_cy = 0.0f;

        for (int ps = 0; ps < NS; ++ps) {
            const float dp_ps = s_dp[ps];
            const float p_zDx = s_zD[ps][0];
            const float p_zDy = s_zD[ps][1];
            const float p_zn2 = s_zn2[ps];
            for (int q = 0; q < KPN; ++q) {
                const int br = q * NS + tid;
                const int cb_off = (ps * NB + br) * 2;
                const float cx = cb_sb[cb_off + 0];
                const float cy = cb_sb[cb_off + 1];
                const float cDx = cx * d00 + cy * d10;
                const float cDy = cx * d01 + cy * d11;
                const float cn2 = cDx * cx + cDy * cy;
                const float dist = p_zn2 + cn2 - 2.0f * (p_zDx * cx + p_zDy * cy);
                const float cost = dp_ps + dist;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_ps = ps;
                    best_br = br;
                    best_cx = cx;
                    best_cy = cy;
                }
            }
        }

        const int nxt_buf = 1 - cur_buf;
        // Copy survivor errors from best_ps up to s_pair (only pairs already written!)
        const int max_p0 = (half == 0) ? s_pair : (s_pair + 1);
        const int max_p1 = s_pair;
        for (int j = 0; j < max_p0; ++j) {
            surv_err[nxt_buf][tid][0][j][0] = surv_err[cur_buf][best_ps][0][j][0];
            surv_err[nxt_buf][tid][0][j][1] = surv_err[cur_buf][best_ps][0][j][1];
        }
        for (int j = 0; j < max_p1; ++j) {
            surv_err[nxt_buf][tid][1][j][0] = surv_err[cur_buf][best_ps][1][j][0];
            surv_err[nxt_buf][tid][1][j][1] = surv_err[cur_buf][best_ps][1][j][1];
        }
        surv_err[nxt_buf][tid][half][s_pair][0] = s_wp[half][s_pair][0] - best_cx;
        surv_err[nxt_buf][tid][half][s_pair][1] = s_wp[half][s_pair][1] - best_cy;

        back_s[t][tid] = (short)best_ps;
        back_br[t][tid] = (short)best_br;
        __syncthreads();
        s_dp[tid] = best_cost;
        cur_buf = nxt_buf;
        __syncthreads();
    }

    // 3. Traceback on thread 0 (32 steps inside SMEM -> ~0.5 us)
    if (tid == 0) {
        int cur = 0;
        float best = s_dp[0];
        for (int s = 1; s < NS; ++s) {
            if (s_dp[s] < best) {
                best = s_dp[s];
                cur = s;
            }
        }
        for (int t = 31; t >= 0; --t) {
            const int ps = (int)back_s[t][cur];
            const int br = (int)back_br[t][cur];
            out_br[b * 32 + t] = br;
            const int half = t & 1;
            const int s_pair = t >> 1;
            const int cb_off = (ps * NB + br) * 2;
            const int dec_off = ((b * 2 + half) * 16 + s_pair) * 2;
            out_dec[dec_off + 0] = cb_sb[cb_off + 0];
            out_dec[dec_off + 1] = cb_sb[cb_off + 1];
            cur = ps;
        }
    }
}
"""


@functools.lru_cache(maxsize=None)
def _get_ps_kernel(n_states: int, n_branches: int, device_index: int):
    src = _KERNEL_SRC.replace("__N_STATES__", str(n_states)).replace("__N_BRANCHES__", str(n_branches))
    mod, _ = compile_source(src, f"viterbi_ps_b2_s{n_states}_b{n_branches}", torch.device("cuda", device_index))
    err, fn = driver.cuModuleGetFunction(mod, b"viterbi_ps_b2_kernel")
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuModuleGetFunction(viterbi_ps_b2_kernel) failed: {err}")
    return mod, fn


@torch.no_grad()
def viterbi_encode_2d_ps_feedback_cuda(
    base_tgt: torch.Tensor,
    wp_blk: torch.Tensor,
    M_in: torch.Tensor,
    D_in: torch.Tensor,
    cb: torch.Tensor,
    n_states: int,
    n_branches: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused CUDA Per-Survivor Pair-Feedback Viterbi (PS-B2). Drop-in for `viterbi_encode_2d_ps_feedback`."""
    B = base_tgt.shape[0]
    dev = base_tgt.device
    bt = base_tgt.contiguous().float()
    wp = wp_blk.contiguous().float()
    m_in = M_in.contiguous().float()
    d_in = D_in.contiguous().float()
    cb_f = cb.contiguous().float()
    out_br = torch.empty((B, 32), device=dev, dtype=torch.int32)
    out_dec = torch.empty((B, 2, 16, 2), device=dev, dtype=torch.float32)

    _, fn = _get_ps_kernel(n_states, n_branches, dev.index or 0)
    stream = torch.cuda.current_stream(dev).cuda_stream

    args = [
        ctypes.c_uint64(bt.data_ptr()),
        ctypes.c_uint64(wp.data_ptr()),
        ctypes.c_uint64(m_in.data_ptr()),
        ctypes.c_uint64(d_in.data_ptr()),
        ctypes.c_uint64(cb_f.data_ptr()),
        ctypes.c_uint64(out_br.data_ptr()),
        ctypes.c_uint64(out_dec.data_ptr()),
        ctypes.c_int32(B),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    err, = driver.cuLaunchKernel(
        fn,
        B, 1, 1,
        n_states, 1, 1,
        0,
        stream,
        arg_ptrs,
        0,
    )
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel(viterbi_ps_b2_kernel) failed: {err}")
    return out_br, out_dec
