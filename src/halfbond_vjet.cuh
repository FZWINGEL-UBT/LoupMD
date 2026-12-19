// Half-Bond (j > i) Veronese-Jet gconv_bwd kernel template (10p, l_x <= 1 even, C=128).
//
// Verified in standalone CUDA ABBA on murphy (RTX 4000 Ada, sm_89, SrTiO3 5k, 140k full / 70k half-bonds):
//   k_stock_full (Q=40, 20,480 B SMEM, 58 regs, 1 bar): 2.2186 ms (323.1 GB/s)
//   k_vjet_hb    (j>i,       0 B SMEM, 40 regs, 0 bar): 1.1291 ms (317.4 GB/s) -> 1.965x (1.951x w/ memset)
//
// CUDA-only helper header; HIP builds skip this block cleanly.
#pragma once
#if !defined(LOUP_HIP)

#include <cuda_runtime.h>
#include <cstdint>

namespace loup {

// Half-bond (j > i) Veronese-Jet backward kernel:
// Pins receiver i's 16-float receiver jet (G0 + p1 + A2 + hoisted G3_sub) in registers (0 B s_q SMEM, 0 barriers),
// iterates only undirected bonds j > i (reading R_ij/weights once per bond instead of twice), and atomicAdds only on j.
template <int C_FIX = 128>
__global__ void __launch_bounds__(128)
gconv_bwd_vjet_hb_10p_kernel(int N, int C_arg, const int* __restrict__ hb_ptr, const int* __restrict__ hb_j,
                             const float4* __restrict__ hb_vec_len, const float* __restrict__ weights,
                             const float* __restrict__ x0, const float* __restrict__ g_in,
                             float* __restrict__ g_out, float* __restrict__ edge_dvec) {
    const int C = C_FIX ? C_FIX : C_arg;
    const int i = blockIdx.x;
    const int ch = threadIdx.x;
    if (i >= N || ch >= C) return;

    const float xi = __ldg(x0 + (int64_t)i * C + ch);
    const float* gi = g_in + (int64_t)i * 16 * C + ch;
    const float g0 = __ldg(gi + 0 * C);
    const float g1 = __ldg(gi + 1 * C), g2 = __ldg(gi + 2 * C), g3 = __ldg(gi + 3 * C);
    const float g4 = __ldg(gi + 4 * C), g5 = __ldg(gi + 5 * C), g6 = __ldg(gi + 6 * C), g7 = __ldg(gi + 7 * C),
                g8 = __ldg(gi + 8 * C);
    const float g9 = __ldg(gi + 9 * C), g10 = __ldg(gi + 10 * C), g11 = __ldg(gi + 11 * C), g12 = __ldg(gi + 12 * C),
                g13 = __ldg(gi + 13 * C), g14 = __ldg(gi + 14 * C), g15 = __ldg(gi + 15 * C);

    float dhi = 0.0f;
    const int eb = hb_ptr[i], ee = hb_ptr[i + 1];
    for (int e = eb; e < ee; ++e) {
        const int j = __ldg(hb_j + e);
        const float4 vl = __ldg(hb_vec_len + e);
        const float ux = vl.x, uy = vl.y, uz = vl.z;
        const float xj = __ldg(x0 + (int64_t)j * C + ch);

        const float* we = weights + (int64_t)e * 10 * C + ch;
        const float w0 = __ldg(we + 0 * C), w1 = __ldg(we + 1 * C), w2 = __ldg(we + 2 * C), w3 = __ldg(we + 3 * C);
        const float w4 = __ldg(we + 4 * C), w5 = __ldg(we + 5 * C), w6 = __ldg(we + 6 * C), w7 = __ldg(we + 7 * C);
        const float w8 = __ldg(we + 8 * C), w9 = __ldg(we + 9 * C);

        const float s0 = w0 * g0;
        const float p1 = fmaf(w1, ux, fmaf(w2, uy, w3 * uz));
        const float phi1 = fmaf(g1, ux, fmaf(g2, uy, g3 * uz));
        const float phi2 = fmaf(g4, ux * ux, fmaf(g5, uy * uy, fmaf(g6, uz * uz, fmaf(g7, ux * uy, g8 * ux * uz))));
        const float phi3 = fmaf(g9, ux * ux * ux, fmaf(g10, uy * uy * uy, fmaf(g11, uz * uz * uz,
                           fmaf(g12, ux * ux * uy, fmaf(g13, ux * ux * uz, fmaf(g14, uy * uy * uz, g15 * ux * uy * uz))))));

        const float acc_j = fmaf(w4, phi1, fmaf(w5, phi2, fmaf(w6, phi3, s0)));
        const float acc_i = fmaf(w7, phi1, fmaf(w8, phi2, fmaf(w9, phi3, p1)));
        dhi = fmaf(acc_i, xj, dhi);
        atomicAdd(g_out + (int64_t)j * C + ch, acc_j * xi);

        if (edge_dvec) {
            const float fsc = xi * xj * (acc_j + acc_i);
            atomicAdd(edge_dvec + (int64_t)e * 3 + 0, fsc * ux);
            atomicAdd(edge_dvec + (int64_t)e * 3 + 1, fsc * uy);
            atomicAdd(edge_dvec + (int64_t)e * 3 + 2, fsc * uz);
        }
    }
    atomicAdd(g_out + (int64_t)i * C + ch, dhi);
}

}  // namespace loup
#endif  // !defined(LOUP_HIP)
