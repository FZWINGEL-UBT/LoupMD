#pragma once
// Real GPU Whole-MD Step Harness & Two-Level Neighbor-List Engine for LOUPT_WS (4 Dec 2026).
// Runs genuine velocity-Verlet NVE molecular dynamics directly on LOUPT_WS production kernels
// with live FP64 positions/velocities, displacement-triggered GPU cell-list outer rebuilds
// (sphere-trimmed small bins, 1-pass 16-lane fill, zero sorting), optional cheap inner L1
// filtering (rc1 + skin_l1), fused Verlet + pos_s refresh + displacement check, step-0 exact
// parity verification vs host build_ws_lists, and NVE energy conservation verification.

// Included inside `namespace loupt` in loupt.cu (after Buf, CK, Clock, secs);
// <cub/cub.cuh> is included at global scope in loupt.cu.
namespace ws {

constexpr double kMdConv = 9.648533212e-3;   // (eV/A) / amu -> A / fs^2
constexpr double kMdKb   = 8.617333262e-5;   // eV / K

struct WsMdCell {
    double c[9];    // rows a0, a1, a2
    double inv[9];  // inv(c): frac[k] = x*inv[k] + y*inv[3+k] + z*inv[6+k]
};

// -----------------------------------------------------------------------------
// 1. Fused Velocity-Verlet mid-step + pos_s update + dual displacement check
//    All arrays live in static species-sorted `si` order [0, Np).
//    Loads hoisted first (HOIST=1 style) for high memory-level parallelism.
// -----------------------------------------------------------------------------
__global__ void k_md_verlet_step(
    int Np, double dt, double thresh_out2, double thresh_l1_2, bool check_l1,
    const int* __restrict__ orig_of,
    const int* __restrict__ z_sort,
    const float* __restrict__ Fs,
    const double* __restrict__ inv_m,
    double* __restrict__ pos64,
    double* __restrict__ vel64,
    const double* __restrict__ ref_out,
    const double* __restrict__ ref_l1,
    float4* __restrict__ pos_s,
    int* __restrict__ flags  // [0]=need_outer, [1]=need_inner_l1
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (si < Np && orig_of[si] >= 0);
    bool trig_out = false, trig_l1 = false;
    if (active) {
        const size_t i3 = (size_t)si * 3;
        const double fx = (double)Fs[i3 + 0], fy = (double)Fs[i3 + 1], fz = (double)Fs[i3 + 2];
        const double im = inv_m[si];
        const double vx0 = vel64[i3 + 0], vy0 = vel64[i3 + 1], vz0 = vel64[i3 + 2];
        const double x0  = pos64[i3 + 0], y0  = pos64[i3 + 1], z0  = pos64[i3 + 2];
        const double rox = ref_out[i3 + 0], roy = ref_out[i3 + 1], roz = ref_out[i3 + 2];
        const double rlx = check_l1 ? ref_l1[i3 + 0] : rox;
        const double rly = check_l1 ? ref_l1[i3 + 1] : roy;
        const double rlz = check_l1 ? ref_l1[i3 + 2] : roz;
        const int sp = z_sort[si];

        const double k = dt * kMdConv * im;
        const double vx = vx0 + k * fx;
        const double vy = vy0 + k * fy;
        const double vz = vz0 + k * fz;
        const double x  = x0 + dt * vx;
        const double y  = y0 + dt * vy;
        const double z  = z0 + dt * vz;

        vel64[i3 + 0] = vx; vel64[i3 + 1] = vy; vel64[i3 + 2] = vz;
        pos64[i3 + 0] = x;  pos64[i3 + 1] = y;  pos64[i3 + 2] = z;
        pos_s[si] = make_float4((float)x, (float)y, (float)z, __uint_as_float((uint32_t)sp));

        const double dox = x - rox, doy = y - roy, doz = z - roz;
        if (dox * dox + doy * doy + doz * doz >= thresh_out2) trig_out = true;
        if (check_l1) {
            const double dlx = x - rlx, dly = y - rly, dlz = z - rlz;
            if (dlx * dlx + dly * dly + dlz * dlz >= thresh_l1_2) trig_l1 = true;
        }
    }
    const unsigned m_out = __ballot_sync(0xffffffffu, trig_out);
    const unsigned m_l1  = check_l1 ? __ballot_sync(0xffffffffu, trig_l1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (m_out) flags[0] = 1;
        if (m_l1)  flags[1] = 1;
    }
}

// Half-kick only (used to initialize leapfrog v(t+dt/2) = v(t) + 0.5*dt*a(t) and close for E_kin check)
__global__ void k_md_half_kick(
    int Np, double half_dt,
    const int* __restrict__ orig_of,
    const float* __restrict__ Fs,
    const double* __restrict__ inv_m,
    double* __restrict__ vel64
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np || orig_of[si] < 0) return;
    const size_t i3 = (size_t)si * 3;
    const double k = half_dt * kMdConv * inv_m[si];
    vel64[i3 + 0] += k * (double)Fs[i3 + 0];
    vel64[i3 + 1] += k * (double)Fs[i3 + 1];
    vel64[i3 + 2] += k * (double)Fs[i3 + 2];
}

// Compute total kinetic energy (eV) in double precision
__global__ void k_md_ekin(
    int Np, const int* __restrict__ orig_of,
    const double* __restrict__ mass,
    const double* __restrict__ vel64,
    double* __restrict__ out_ekin
) {
    __shared__ double sh[256];
    double s = 0.0;
    const int stride = gridDim.x * 256;
    for (int si = blockIdx.x * 256 + threadIdx.x; si < Np; si += stride) {
        if (orig_of[si] >= 0) {
            const double vx = vel64[3 * (size_t)si + 0];
            const double vy = vel64[3 * (size_t)si + 1];
            const double vz = vel64[3 * (size_t)si + 2];
            s += 0.5 * mass[si] * (vx * vx + vy * vy + vz * vz) / kMdConv;
        }
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_ekin, sh[0]);
}

// Save ref_l1 = pos64 on inner-L1 rebuild (positions NOT wrapped so outer/L2/L0 shift codes stay valid)
__global__ void k_md_save_ref_l1(int Np, const double* __restrict__ pos64, double* __restrict__ ref_l1) {
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < (size_t)Np * 3) ref_l1[t] = pos64[t];
}

// -----------------------------------------------------------------------------
// 2. Spatial Cell-List Binning + Sphere-Trimmed 1-Pass 16-Lane Outer Neighbor Fill
// -----------------------------------------------------------------------------
__global__ void k_md_wrap_and_bin(
    int Np, WsMdCell cell, int nx, int ny, int nz,
    const int* __restrict__ orig_of,
    const int* __restrict__ z_sort,
    double* __restrict__ pos64,
    double* __restrict__ ref_out,
    double* __restrict__ ref_l1,
    float4* __restrict__ pos_s,
    int* __restrict__ atom_bin,
    int* __restrict__ bin_cnt
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np) return;
    if (orig_of[si] < 0) {
        atom_bin[si] = -1;
        return;
    }
    const size_t i3 = (size_t)si * 3;
    const double x0 = pos64[i3 + 0], y0 = pos64[i3 + 1], z0 = pos64[i3 + 2];
    double f0 = x0 * cell.inv[0] + y0 * cell.inv[3] + z0 * cell.inv[6];
    double f1 = x0 * cell.inv[1] + y0 * cell.inv[4] + z0 * cell.inv[7];
    double f2 = x0 * cell.inv[2] + y0 * cell.inv[5] + z0 * cell.inv[8];
    f0 -= floor(f0); if (f0 >= 1.0) f0 = 0.0;
    f1 -= floor(f1); if (f1 >= 1.0) f1 = 0.0;
    f2 -= floor(f2); if (f2 >= 1.0) f2 = 0.0;

    const double x = f0 * cell.c[0] + f1 * cell.c[3] + f2 * cell.c[6];
    const double y = f0 * cell.c[1] + f1 * cell.c[4] + f2 * cell.c[7];
    const double z = f0 * cell.c[2] + f1 * cell.c[5] + f2 * cell.c[8];
    pos64[i3 + 0] = x; pos64[i3 + 1] = y; pos64[i3 + 2] = z;
    ref_out[i3 + 0] = x; ref_out[i3 + 1] = y; ref_out[i3 + 2] = z;
    ref_l1[i3 + 0] = x; ref_l1[i3 + 1] = y; ref_l1[i3 + 2] = z;
    pos_s[si] = make_float4((float)x, (float)y, (float)z, __uint_as_float((uint32_t)z_sort[si]));

    int bx = (int)(f0 * nx); if (bx < 0) bx = 0; if (bx >= nx) bx = nx - 1;
    int by = (int)(f1 * ny); if (by < 0) by = 0; if (by >= ny) by = ny - 1;
    int bz = (int)(f2 * nz); if (bz < 0) bz = 0; if (bz >= nz) bz = nz - 1;
    const int b = (bx * ny + by) * nz + bz;
    atom_bin[si] = b;
    atomicAdd(bin_cnt + b, 1);
}

__global__ void k_md_scatter_bins(
    int Np,
    const int* __restrict__ atom_bin,
    const float4* __restrict__ pos_s,
    int* __restrict__ bin_cur,
    float4* __restrict__ bin_pos,
    int* __restrict__ bin_si
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np) return;
    const int b = atom_bin[si];
    if (b < 0) return;
    const int dst = atomicAdd(bin_cur + b, 1);
    bin_pos[dst] = pos_s[si];
    bin_si[dst] = si;
}

// 1-pass 16-lane subwarp outer fill over sphere-trimmed stencil offsets!
// Writes packed eid = (si_j << 5) | shift_code directly into outer_eid[si * outer_stride + k].
__global__ void __launch_bounds__(128) k_md_fill_outer(
    int Np, int nx, int ny, int nz, int n_st, float r_outer2, int outer_stride,
    const char4* __restrict__ stencil,
    const float4* __restrict__ sh_in,
    const int* __restrict__ atom_bin,
    const float4* __restrict__ pos_s,
    const int* __restrict__ bin_off,
    const float4* __restrict__ bin_pos,
    const int* __restrict__ bin_si,
    uint32_t* __restrict__ outer_eid,
    int* __restrict__ outer_deg,
    int* __restrict__ overflow_max
) {
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int sub_id = threadIdx.x >> 4;   // 0..7
    const int sub_ln = threadIdx.x & 15;   // 0..15
    const int si = blockIdx.x * 8 + sub_id;
    if (si >= Np) return;

    const int b = atom_bin[si];
    if (b < 0) {
        if (sub_ln == 0) outer_deg[si] = 0;
        return;
    }

    const int bz = b % nz;
    const int tmp = b / nz;
    const int by = tmp % ny;
    const int bx = tmp / ny;
    const float4 pi = __ldg(pos_s + si);

    const bool hi_half = ((threadIdx.x & 16) != 0);
    const unsigned sub_mask = hi_half ? 0xffff0000u : 0x0000ffffu;
    const unsigned lo_mask  = ((1u << sub_ln) - 1u) << (hi_half ? 16 : 0);

    uint32_t* dst = outer_eid + (size_t)si * outer_stride;
    int deg = 0;

    for (int s = 0; s < n_st; ++s) {
        const char4 st = __ldg(stencil + s);
        int nbx = bx + (int)st.x, sx = 0;
        if (nx == 1) { nbx = 0; sx = -(int)st.x; }
        else if (nbx < 0) { nbx += nx; sx = 1; }
        else if (nbx >= nx) { nbx -= nx; sx = -1; }

        int nby = by + (int)st.y, sy = 0;
        if (ny == 1) { nby = 0; sy = -(int)st.y; }
        else if (nby < 0) { nby += ny; sy = 1; }
        else if (nby >= ny) { nby -= ny; sy = -1; }

        int nbz = bz + (int)st.z, sz = 0;
        if (nz == 1) { nbz = 0; sz = -(int)st.z; }
        else if (nbz < 0) { nbz += nz; sz = 1; }
        else if (nbz >= nz) { nbz -= nz; sz = -1; }

        const int sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
        const float4 sv = sSh[sc];
        const int nb = (nbx * ny + nby) * nz + nbz;
        const int p0 = __ldg(bin_off + nb);
        const int p1 = __ldg(bin_off + nb + 1);

        for (int p = p0; p < p1; p += 16) {
            const int idx = p + sub_ln;
            bool hit = false;
            uint32_t eid = 0u;
            if (idx < p1) {
                const int sj = __ldg(bin_si + idx);
                if (sj != si || sc != 13) {
                    const float4 pj = __ldg(bin_pos + idx);
                    const float vx = pi.x - pj.x + sv.x;
                    const float vy = pi.y - pj.y + sv.y;
                    const float vz = pi.z - pj.z + sv.z;
                    const float d2 = vx * vx + vy * vy + vz * vz;
                    if (d2 < r_outer2 && d2 > 1e-12f) {
                        hit = true;
                        eid = ((uint32_t)sj << 5) | (uint32_t)sc;
                    }
                }
            }
            const unsigned bm = __ballot_sync(sub_mask, hit) & sub_mask;
            if (bm) {
                const int cnt = __popc(bm);
                if (hit) {
                    const int rk = __popc(bm & lo_mask);
                    if (deg + rk < outer_stride) dst[deg + rk] = eid;
                }
                deg += cnt;
            }
        }
    }
    if (sub_ln == 0) {
        outer_deg[si] = deg;
        if (deg > outer_stride) atomicMax(overflow_max, deg);
    }
}

// -----------------------------------------------------------------------------
// 3. Fast 16-Lane Filter Kernels from outer_eid -> CSR (L2/L0/tail) and Warp-Striped (L1/B2V)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_md_count_csr(
    int Np, float r_cut2, int outer_stride,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ sh_in,
    const uint32_t* __restrict__ outer_eid,
    const int* __restrict__ outer_deg,
    int* __restrict__ csr_deg
) {
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int sub_id = threadIdx.x >> 4;
    const int sub_ln = threadIdx.x & 15;
    const int si = blockIdx.x * 8 + sub_id;
    if (si >= Np) return;

    const int deg = __ldg(outer_deg + si);
    if (deg == 0) { if (sub_ln == 0) csr_deg[si] = 0; return; }
    const float4 pi = __ldg(pos_s + si);
    const uint32_t* src = outer_eid + (size_t)si * outer_stride;
    int cnt = 0;
    for (int k = sub_ln; k < deg; k += 16) {
        const uint32_t eid = __ldg(src + k);
        const float4 pj = __ldg(pos_s + (eid >> 5));
        const float4 sv = sSh[eid & 31u];
        const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
        if (vx * vx + vy * vy + vz * vz < r_cut2) ++cnt;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
    if (sub_ln == 0) csr_deg[si] = cnt;
}

__global__ void __launch_bounds__(128) k_md_fill_csr(
    int Np, float r_cut2, int outer_stride, int max_edges,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ sh_in,
    const uint32_t* __restrict__ outer_eid,
    const int* __restrict__ outer_deg,
    const int* __restrict__ csr_row,
    uint32_t* __restrict__ csr_il
) {
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int sub_id = threadIdx.x >> 4;
    const int sub_ln = threadIdx.x & 15;
    const int si = blockIdx.x * 8 + sub_id;
    if (si >= Np) return;

    const int deg = __ldg(outer_deg + si);
    if (deg == 0) return;
    const float4 pi = __ldg(pos_s + si);
    const uint32_t* src = outer_eid + (size_t)si * outer_stride;
    int dst_off = __ldg(csr_row + si);
    const bool hi_half = ((threadIdx.x & 16) != 0);
    const unsigned sub_mask = hi_half ? 0xffff0000u : 0x0000ffffu;
    const unsigned lo_mask  = ((1u << sub_ln) - 1u) << (hi_half ? 16 : 0);

    for (int k0 = 0; k0 < deg; k0 += 16) {
        const int k = k0 + sub_ln;
        bool hit = false;
        uint32_t eid = 0u;
        if (k < deg) {
            eid = __ldg(src + k);
            const float4 pj = __ldg(pos_s + (eid >> 5));
            const float4 sv = sSh[eid & 31u];
            const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            hit = (vx * vx + vy * vy + vz * vz < r_cut2);
        }
        const unsigned bm = __ballot_sync(sub_mask, hit) & sub_mask;
        if (bm) {
            if (hit) {
                const int idx = dst_off + __popc(bm & lo_mask);
                if (idx < max_edges) csr_il[idx] = eid;
            }
            dst_off += __popc(bm);
        }
    }
}

// Fast 1-pass filter from outer_eid into species-bucketed tmp buffer [Np, nr, tmp_stride]
// (nr = S if by_sp else 1) — 16 lanes per atom, 100% coalesced reads & writes!
__global__ void __launch_bounds__(128) k_md_filter_to_tmp(
    int Np, int nr, bool by_sp, float r_cut2, int outer_stride, int tmp_stride,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ sh_in,
    const uint32_t* __restrict__ outer_eid,
    const int* __restrict__ outer_deg,
    uint32_t* __restrict__ tmp_eid,
    int* __restrict__ tmp_deg,       // [Np * nr]
    int* __restrict__ overflow_max
) {
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int sub_id = threadIdx.x >> 4;
    const int sub_ln = threadIdx.x & 15;
    const int si = blockIdx.x * 8 + sub_id;
    if (si >= Np) return;

    const int deg = __ldg(outer_deg + si);
    if (deg == 0) {
        if (sub_ln < nr) tmp_deg[si * nr + sub_ln] = 0;
        return;
    }
    const float4 pi = __ldg(pos_s + si);
    const uint32_t* src = outer_eid + (size_t)si * outer_stride;
    const bool hi_half = ((threadIdx.x & 16) != 0);
    const unsigned sub_mask = hi_half ? 0xffff0000u : 0x0000ffffu;
    const unsigned lo_mask  = ((1u << sub_ln) - 1u) << (hi_half ? 16 : 0);

    int cnt_s[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < deg; k0 += 16) {
        const int k = k0 + sub_ln;
        int sp_hit = -1;
        uint32_t eid = 0u;
        if (k < deg) {
            eid = __ldg(src + k);
            const float4 pj = __ldg(pos_s + (eid >> 5));
            const float4 sv = sSh[eid & 31u];
            const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            if (vx * vx + vy * vy + vz * vz < r_cut2) {
                sp_hit = by_sp ? (int)__float_as_uint(pj.w) : 0;
            }
        }
        for (int s = 0; s < nr; ++s) {
            const bool hit = (sp_hit == s);
            const unsigned bm = __ballot_sync(sub_mask, hit) & sub_mask;
            if (bm) {
                if (hit) {
                    const int pos = cnt_s[s] + __popc(bm & lo_mask);
                    if (pos < tmp_stride)
                        tmp_eid[((size_t)si * nr + s) * tmp_stride + pos] = eid;
                }
                cnt_s[s] += __popc(bm);
            }
        }
    }
    if (sub_ln == 0) {
        for (int s = 0; s < nr; ++s) {
            tmp_deg[si * nr + s] = cnt_s[s];
            if (cnt_s[s] > tmp_stride) atomicMax(overflow_max, cnt_s[s]);
        }
    }
}

// Compute per-warp max degree per species slot: wmax[w * nr + s]
__global__ void k_md_warp_max(int nw, int nr, const int* __restrict__ tmp_deg, int* __restrict__ wmax) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int ln = threadIdx.x & 31;
    if (w >= nw) return;
    const int si = w * 32 + ln;
    for (int s = 0; s < nr; ++s) {
        int v = tmp_deg[si * nr + s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (ln == 0) wmax[w * nr + s] = v;
    }
}

// Pack tmp_eid into warp-striped wo[w*(nr+1)+s] and ew[(row0 + k)*32 + ln] (100% coalesced writes!)
__global__ void k_md_pack_warp(
    int nw, int nr, int tmp_stride, int max_rows,
    const int* __restrict__ woff,    // [nw * nr + 1] exclusive scan of wmax
    const int* __restrict__ tmp_deg, // [Np * nr]
    const uint32_t* __restrict__ tmp_eid,
    int* __restrict__ wo,            // [nw * (nr + 1)]
    uint32_t* __restrict__ ew        // [max_rows * 32]
) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int ln = threadIdx.x & 31;
    if (w >= nw) return;
    const int si = w * 32 + ln;
    for (int s = 0; s < nr; ++s) {
        const int r0 = woff[w * nr + s];
        const int r1 = woff[w * nr + s + 1];
        if (ln == 0) wo[w * (nr + 1) + s] = r0;
        const int deg = tmp_deg[si * nr + s];
        const uint32_t* src = tmp_eid + ((size_t)si * nr + s) * tmp_stride;
        const int md = r1 - r0;
        for (int k = 0; k < md; ++k) {
            const int row = r0 + k;
            if (row < max_rows) {
                ew[(size_t)row * 32 + ln] = (k < deg) ? src[k] : 0xffffffffu;
            }
        }
    }
    if (ln == 0) wo[w * (nr + 1) + nr] = woff[(w + 1) * nr];
}

// Refresh float4 warp-striped edge vectors (ONLY used when !kWsE4; zero-cost when kWsE4==true!)
__global__ void k_md_refresh_vec(
    int nw, int nr,
    const int* __restrict__ wo,
    const uint32_t* __restrict__ ew,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ sh_in,
    float4* __restrict__ vw
) {
    __shared__ float4 sSh[32];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int ln = threadIdx.x & 31;
    if (w >= nw) return;
    const int si = w * 32 + ln;
    const float4 pi = __ldg(pos_s + si);
    const int r0 = wo[w * (nr + 1)];
    const int r1 = wo[w * (nr + 1) + nr];
    const float pad_w = __uint_as_float(0xffffffffu);
    const float4 pad_v = make_float4(0.0f, 0.0f, 0.0f, pad_w);
    for (int r = r0; r < r1; ++r) {
        const size_t off = (size_t)r * 32 + ln;
        const uint32_t eid = __ldg(ew + off);
        if (eid == 0xffffffffu) {
            vw[off] = pad_v;
        } else {
            const uint32_t sj = eid >> 5;
            const float4 pj = __ldg(pos_s + sj);
            const float4 sv = sSh[eid & 31u];
            const uint32_t wb = (sj << 3) | __float_as_uint(pj.w);
            vw[off] = make_float4(pi.x - pj.x + sv.x, pi.y - pj.y + sv.y, pi.z - pj.z + sv.z, __uint_as_float(wb));
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Whole-MD Driver: runs live NVE MD, checks step-0 parity + E_tot drift,
//    times genuine whole-MD step time (ns/atom-step) + detailed component breakdown!
// -----------------------------------------------------------------------------
template <typename RunKFn, typename RunZblFn>
void run_ws_md_bench(
    const char* name, int N, int Np, int S, int Sp, int C0,
    bool two_l, bool b2p, bool b2r, bool b2p_same_r0, bool b2r_same_r0, bool sep_tail,
    double rc1, double rc2, double r0, double tail_rc,
    const double cell_h[9], const std::vector<double>& pos_init, const std::vector<int>& Z_atom,
    const WsLists& wl,
    const std::vector<float>& Fs_init_host,
    WsLaunchCtx& ctx,
    RunKFn&& run_k, RunZblFn&& run_zbl_red
) {
    const int nsteps = std::getenv("LOUPT_WS_MD_STEPS") ? std::atoi(std::getenv("LOUPT_WS_MD_STEPS")) : 500;
    const int nwarm  = std::getenv("LOUPT_WS_MD_WARM")  ? std::atoi(std::getenv("LOUPT_WS_MD_WARM"))  : 50;
    const double dt  = std::getenv("LOUPT_WS_MD_DT")    ? std::atof(std::getenv("LOUPT_WS_MD_DT"))    : 1.0;
    const double T0  = std::getenv("LOUPT_WS_MD_TEMP")  ? std::atof(std::getenv("LOUPT_WS_MD_TEMP"))  : (S == 3 ? 600.0 : 300.0);
    const double skin_out = std::getenv("LOUPT_WS_MD_SKIN")   ? std::atof(std::getenv("LOUPT_WS_MD_SKIN"))   : 0.60;
    const double skin_l1  = std::getenv("LOUPT_WS_MD_L1SKIN") ? std::atof(std::getenv("LOUPT_WS_MD_L1SKIN")) : 0.20;
    const bool two_level = (skin_l1 > 1e-6 && skin_l1 < skin_out - 1e-6);

    const bool need_l0   = (C0 > 0);
    const bool need_b2v  = two_l;
    const bool need_csr2 = (b2p && !b2p_same_r0) || (b2r && !b2r_same_r0);
    const bool need_tail = sep_tail;
    double rc_max = rc1;
    if (need_l0)   rc_max = std::max(rc_max, r0);
    if (need_b2v || need_csr2) rc_max = std::max(rc_max, rc2);
    if (need_tail) rc_max = std::max(rc_max, tail_rc);

    const double r_l1_list = rc1 + (two_level ? skin_l1 : skin_out);
    const double r_l2_list = rc2 + skin_out;
    const double r_l0_list = r0 + skin_out;
    const double r_tl_list = tail_rc + skin_out;
    const double r_outer   = std::max(rc_max + skin_out, two_level ? (rc1 + skin_l1 + skin_out) : (rc1 + skin_out));

    // Cell matrix & plane spacings
    WsMdCell cell{};
    for (int k = 0; k < 9; ++k) cell.c[k] = cell_h[k];
    inv3(cell.c, cell.inv);
    double vol = std::fabs(
        cell.c[0] * (cell.c[4] * cell.c[8] - cell.c[5] * cell.c[7]) -
        cell.c[1] * (cell.c[3] * cell.c[8] - cell.c[5] * cell.c[6]) +
        cell.c[2] * (cell.c[3] * cell.c[7] - cell.c[4] * cell.c[6]));
    double h_plane[3];
    for (int k = 0; k < 3; ++k) {
        const double* a = cell.c + 3 * ((k + 1) % 3);
        const double* b = cell.c + 3 * ((k + 2) % 3);
        const double cx = a[1] * b[2] - a[2] * b[1], cy = a[2] * b[0] - a[0] * b[2], cz = a[0] * b[1] - a[1] * b[0];
        h_plane[k] = vol / std::sqrt(cx * cx + cy * cy + cz * cz);
    }
    const bool is_ortho = (std::fabs(cell.c[1]) + std::fabs(cell.c[2]) + std::fabs(cell.c[3]) +
                           std::fabs(cell.c[5]) + std::fabs(cell.c[6]) + std::fabs(cell.c[7])) < 1e-5;

    // Small bins with sphere-trimmed stencil (exact conservative triclinic + orthorhombic trimming!)
    const double bw_env = std::getenv("LOUPT_WS_MD_BW") ? std::atof(std::getenv("LOUPT_WS_MD_BW")) : 0.0;
    const double target_bw = (bw_env > 0.5) ? bw_env : std::max(2.0, r_outer / 2.55);
    int nbin_dim[3], rad_dim[3];
    for (int k = 0; k < 3; ++k) {
        int nb = std::max(1, (int)std::floor(h_plane[k] / target_bw));
        int rx = (int)std::ceil(r_outer / (h_plane[k] / nb));
        while (nb > 1 && 2 * rx + 1 > nb) {
            --nb;
            rx = (int)std::ceil(r_outer / (h_plane[k] / nb));
        }
        if (nb == 1) rx = 1;  // visits -1, 0, +1 images once each
        nbin_dim[k] = nb;
        rad_dim[k] = rx;
    }
    while ((int64_t)nbin_dim[0] * nbin_dim[1] * nbin_dim[2] > (1 << 20)) {
        int mx = (nbin_dim[0] >= nbin_dim[1] && nbin_dim[0] >= nbin_dim[2]) ? 0 : (nbin_dim[1] >= nbin_dim[2] ? 1 : 2);
        nbin_dim[mx] = std::max(1, nbin_dim[mx] / 2);
        rad_dim[mx] = nbin_dim[mx] == 1 ? 1 : (int)std::ceil(r_outer / (h_plane[mx] / nbin_dim[mx]));
    }
    const int nx = nbin_dim[0], ny = nbin_dim[1], nz = nbin_dim[2];
    const int n_bins = nx * ny * nz;
    const double bw[3] = { h_plane[0] / nx, h_plane[1] / ny, h_plane[2] / nz };

    // Build sphere-trimmed stencil offsets (exact for orthorhombic, conservative triangle-inequality bound for triclinic)
    double bv[3][3];
    for (int c = 0; c < 3; ++c) {
        bv[0][c] = cell.c[0 + c] / nx;
        bv[1][c] = cell.c[3 + c] / ny;
        bv[2][c] = cell.c[6 + c] / nz;
    }
    double max_bin_diag = 0.0;
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2) {
            double dx = bv[0][0] + s1 * bv[1][0] + s2 * bv[2][0];
            double dy = bv[0][1] + s1 * bv[1][1] + s2 * bv[2][1];
            double dz = bv[0][2] + s1 * bv[1][2] + s2 * bv[2][2];
            max_bin_diag = std::max(max_bin_diag, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    std::vector<char4> h_stencil;
    const double r_st = r_outer + 0.05;
    const double r_st2 = r_st * r_st;
    for (int ox = -rad_dim[0]; ox <= rad_dim[0]; ++ox)
        for (int oy = -rad_dim[1]; oy <= rad_dim[1]; ++oy)
            for (int oz = -rad_dim[2]; oz <= rad_dim[2]; ++oz) {
                if (nx > 1 && ny > 1 && nz > 1) {
                    if (is_ortho) {
                        const double dx = std::max(0, std::abs(ox) - 1) * bw[0];
                        const double dy = std::max(0, std::abs(oy) - 1) * bw[1];
                        const double dz = std::max(0, std::abs(oz) - 1) * bw[2];
                        if (dx * dx + dy * dy + dz * dz >= r_st2) continue;
                    } else {
                        const double cx = ox * bv[0][0] + oy * bv[1][0] + oz * bv[2][0];
                        const double cy = ox * bv[0][1] + oy * bv[1][1] + oz * bv[2][1];
                        const double cz = ox * bv[0][2] + oy * bv[1][2] + oz * bv[2][2];
                        const double dist_lb = std::sqrt(cx * cx + cy * cy + cz * cz) - max_bin_diag;
                        if (dist_lb >= r_st) continue;
                    }
                }
                h_stencil.push_back(make_char4((signed char)ox, (signed char)oy, (signed char)oz, 0));
            }
    const int n_st = (int)h_stencil.size();

    // Static 27 periodic shifts: code = (sx+1)*9 + (sy+1)*3 + (sz+1)
    std::vector<float4> h_sh(32, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    for (int sx = -1; sx <= 1; ++sx)
        for (int sy = -1; sy <= 1; ++sy)
            for (int sz = -1; sz <= 1; ++sz) {
                const int sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
                h_sh[sc] = make_float4(
                    (float)(sx * cell.c[0] + sy * cell.c[3] + sz * cell.c[6]),
                    (float)(sx * cell.c[1] + sy * cell.c[4] + sz * cell.c[7]),
                    (float)(sx * cell.c[2] + sy * cell.c[5] + sz * cell.c[8]),
                    0.0f);
            }

    // Initialize species-sorted FP64 pos, Maxwell-Boltzmann vel (COM zeroed), masses
    std::vector<double> h_pos64(3 * (size_t)Np, 0.0), h_vel64(3 * (size_t)Np, 0.0);
    std::vector<double> h_mass((size_t)Np, 1.0), h_invm((size_t)Np, 0.0);
    std::mt19937_64 rng(20261204ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    double p_com[3] = {0.0, 0.0, 0.0}, m_tot = 0.0;
    for (int si = 0; si < Np; ++si) {
        const int oi = wl.perm[si];
        if (oi < 0) continue;
        h_pos64[3 * (size_t)si + 0] = pos_init[3 * (size_t)oi + 0];
        h_pos64[3 * (size_t)si + 1] = pos_init[3 * (size_t)oi + 1];
        h_pos64[3 * (size_t)si + 2] = pos_init[3 * (size_t)oi + 2];
        const int Z = Z_atom[oi];
        const double m = (Z >= 0 && Z < 87 && kMass[Z] > 0.0) ? kMass[Z] : 16.0;
        h_mass[si] = m;
        h_invm[si] = 1.0 / m;
        const double sig = std::sqrt(kMdKb * T0 * kMdConv / m);
        for (int c = 0; c < 3; ++c) {
            const double v = sig * nd(rng);
            h_vel64[3 * (size_t)si + c] = v;
            p_com[c] += m * v;
        }
        m_tot += m;
    }
    double ekin0 = 0.0;
    for (int si = 0; si < Np; ++si) {
        if (wl.perm[si] < 0) continue;
        for (int c = 0; c < 3; ++c) h_vel64[3 * (size_t)si + c] -= p_com[c] / m_tot;
        const double vx = h_vel64[3 * (size_t)si + 0], vy = h_vel64[3 * (size_t)si + 1], vz = h_vel64[3 * (size_t)si + 2];
        ekin0 += 0.5 * h_mass[si] * (vx * vx + vy * vy + vz * vz) / kMdConv;
    }
    // Exact temperature rescale to T0
    const double T_init = (ekin0 > 0.0) ? (2.0 * ekin0 / (3.0 * N * kMdKb)) : T0;
    const double vsc = (T_init > 1e-12 && T0 > 0.0) ? std::sqrt(T0 / T_init) : 0.0;
    for (double& v : h_vel64) v *= vsc;

    // Device buffers
    cudaStream_t st = ctx.st;
    const int nw = Np / 32;
    const int nr1 = (Sp > 0) ? S : 1;
    // Density estimate -> generous initial strides (auto-grows on overflow!)
    const double rho = (double)N / std::max(vol, 1.0);
    int outer_stride = std::max(64, (int)std::ceil(1.65 * rho * (4.0 / 3.0) * 3.14159265 * r_outer * r_outer * r_outer) + 32);
    outer_stride = (outer_stride + 15) & ~15;
    int tmp1_stride  = std::max(24, (int)std::ceil(1.8 * rho * (4.0 / 3.0) * 3.14159265 * r_l1_list * r_l1_list * r_l1_list) + 16);
    int tmp2_stride  = std::max(32, (int)std::ceil(1.8 * rho * (4.0 / 3.0) * 3.14159265 * r_l2_list * r_l2_list * r_l2_list) + 16);

    Buf<double> d_pos64, d_vel64, d_ref_out, d_ref_l1, d_mass, d_invm, d_ekin;
    Buf<float4> d_pos_s, d_sh, d_bin_pos, d_v1, d_v2;
    Buf<char4>  d_stencil;
    Buf<int>    d_atom_bin, d_bin_cnt, d_bin_off, d_bin_cur, d_bin_si, d_outer_deg, d_flags, d_ovf;
    Buf<int>    d_tmp1_deg, d_wmax1, d_woff1, d_wo1;
    Buf<int>    d_tmp2_deg, d_wmax2, d_woff2, d_wo2;
    Buf<int>    d_csr_deg, d_row0, d_row2, d_rowt;
    Buf<uint32_t> d_outer_eid, d_tmp1_eid, d_e1, d_tmp2_eid, d_e2, d_il0, d_il2, d_ilt;
    Buf<unsigned char> d_cub_tmp;

    d_pos64.up(h_pos64); d_vel64.up(h_vel64); d_ref_out.up(h_pos64); d_ref_l1.up(h_pos64);
    d_mass.up(h_mass); d_invm.up(h_invm); d_ekin.alloc(1);
    d_pos_s.up(wl.pos_s); d_sh.up(h_sh); d_stencil.up(h_stencil);
    d_atom_bin.alloc((size_t)Np); d_bin_cnt.alloc((size_t)n_bins + 1); d_bin_off.alloc((size_t)n_bins + 1);
    d_bin_cur.alloc((size_t)n_bins); d_bin_si.alloc((size_t)Np); d_bin_pos.alloc((size_t)Np);
    d_outer_deg.alloc((size_t)Np); d_flags.alloc(2); d_ovf.alloc(1);
    d_outer_eid.alloc((size_t)Np * outer_stride);
    d_tmp1_deg.alloc((size_t)Np * nr1); d_tmp1_eid.alloc((size_t)Np * nr1 * tmp1_stride);
    d_wmax1.alloc((size_t)nw * nr1 + 1); d_woff1.alloc((size_t)nw * nr1 + 1); d_wo1.alloc((size_t)nw * (nr1 + 1));
    int e1_rows_cap = nw * nr1 * std::max(8, tmp1_stride / 2);
    d_e1.alloc((size_t)e1_rows_cap * 32);
    if constexpr (!kWsE4) d_v1.alloc((size_t)e1_rows_cap * 32);

    int e2_rows_cap = 0;
    if (need_b2v) {
        d_tmp2_deg.alloc((size_t)Np); d_tmp2_eid.alloc((size_t)Np * tmp2_stride);
        d_wmax2.alloc((size_t)nw + 1); d_woff2.alloc((size_t)nw + 1); d_wo2.alloc((size_t)nw * 2);
        e2_rows_cap = nw * std::max(8, tmp2_stride / 2);
        d_e2.alloc((size_t)e2_rows_cap * 32);
        if constexpr (!kWsE4) d_v2.alloc((size_t)e2_rows_cap * 32);
    }
    d_csr_deg.alloc((size_t)Np + 1);
    int il0_cap = 0, il2_cap = 0, ilt_cap = 0;
    if (need_l0)   { d_row0.alloc((size_t)Np + 1); il0_cap = std::max(1024, (int)(Np * (wl.e0_pa * 2.0 + 16))); d_il0.alloc((size_t)il0_cap); }
    if (need_csr2) { d_row2.alloc((size_t)Np + 1); il2_cap = std::max(1024, (int)(Np * (wl.e2_pa * 2.0 + 16))); d_il2.alloc((size_t)il2_cap); }
    if (need_tail) { d_rowt.alloc((size_t)Np + 1); ilt_cap = std::max(1024, (int)(Np * (outer_stride + 16)));    d_ilt.alloc((size_t)ilt_cap); }

    // CUB scan workspace
    size_t cb1 = 0, cb2 = 0, cb3 = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, cb1, d_bin_cnt.p, d_bin_off.p, n_bins + 1, st);
    cub::DeviceScan::ExclusiveSum(nullptr, cb2, d_csr_deg.p, d_row0.p ? d_row0.p : d_csr_deg.p, Np + 1, st);
    cub::DeviceScan::ExclusiveSum(nullptr, cb3, d_wmax1.p, d_woff1.p, nw * nr1 + 1, st);
    size_t cub_bytes = std::max({cb1, cb2, cb3, (size_t)1024});
    d_cub_tmp.alloc(cub_bytes);

    // Pinned host scalars for fast flag & cap readbacks
    int* h_flags = nullptr;
    CK(cudaMallocHost(&h_flags, 4 * sizeof(int)));

    // Bind MD context (save original pointers to restore cleanly at exit)
    const WsLaunchCtx saved_ctx = ctx;
    auto bind_ctx = [&]() {
        ctx.W.pos_s = d_pos_s.p;
        ctx.W.sh    = d_sh.p;
        ctx.wo1     = d_wo1.p;
        ctx.W.eid1  = d_e1.p;
        if constexpr (!kWsE4) ctx.v1 = d_v1.p;
        if (need_b2v)  { ctx.wo2 = d_wo2.p; ctx.W.eid2 = d_e2.p; if constexpr (!kWsE4) ctx.v2 = d_v2.p; }
        if (need_l0)   { ctx.row0 = d_row0.p; ctx.il0 = d_il0.p; }
        if (need_csr2) { ctx.b2p_row = d_row2.p; ctx.b2p_il = d_il2.p; }
        else if (b2p_same_r0 || b2r_same_r0) { ctx.b2p_row = d_row0.p; ctx.b2p_il = d_il0.p; }
        if (need_tail) { ctx.rowt = d_rowt.p; ctx.ilt = d_ilt.p; }
    };
    bind_ctx();

    // Helper: filter outer_eid -> warp-striped list (L1 or B2-V)
    auto rebuild_warp_list = [&](int nr, bool by_sp, double r_cut, int& tmp_stride,
                                 Buf<uint32_t>& d_tmp_eid, Buf<int>& d_tmp_deg,
                                 Buf<int>& d_wmax, Buf<int>& d_woff, Buf<int>& d_wo,
                                 Buf<uint32_t>& d_ew, Buf<float4>& d_vw, int& rows_cap, int& out_rows) {
        const float r2 = (float)(r_cut * r_cut);
        while (true) {
            d_ovf.zero(1, st);
            k_md_filter_to_tmp<<<(Np + 7) / 8, 128, 0, st>>>(
                Np, nr, by_sp, r2, outer_stride, tmp_stride,
                d_pos_s.p, d_sh.p, d_outer_eid.p, d_outer_deg.p,
                d_tmp_eid.p, d_tmp_deg.p, d_ovf.p);
            k_md_warp_max<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, nr, d_tmp_deg.p, d_wmax.p);
            size_t cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_wmax.p, d_woff.p, nw * nr + 1, st);
            CK(cudaMemcpyAsync(h_flags + 2, d_ovf.p, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_flags + 3, d_woff.p + nw * nr, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (h_flags[2] > tmp_stride) {
                tmp_stride = (h_flags[2] + 15) & ~7;
                d_tmp_eid.alloc((size_t)Np * nr * tmp_stride);
                continue;
            }
            out_rows = h_flags[3];
            if (out_rows > rows_cap) {
                rows_cap = (int)(out_rows * 1.25) + 1024;
                d_ew.alloc((size_t)rows_cap * 32);
                if constexpr (!kWsE4) d_vw.alloc((size_t)rows_cap * 32);
                bind_ctx();
            }
            k_md_pack_warp<<<(nw * 32 + 255) / 256, 256, 0, st>>>(
                nw, nr, tmp_stride, rows_cap, d_woff.p, d_tmp_deg.p, d_tmp_eid.p, d_wo.p, d_ew.p);
            break;
        }
    };

    // Helper: filter outer_eid -> CSR list
    auto rebuild_csr_list = [&](double r_cut, Buf<int>& d_row, Buf<uint32_t>& d_il, int& cap, int& out_edges) {
        const float r2 = (float)(r_cut * r_cut);
        k_md_count_csr<<<(Np + 7) / 8, 128, 0, st>>>(
            Np, r2, outer_stride, d_pos_s.p, d_sh.p, d_outer_eid.p, d_outer_deg.p, d_csr_deg.p);
        size_t cb = cub_bytes;
        cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_csr_deg.p, d_row.p, Np + 1, st);
        CK(cudaMemcpyAsync(h_flags + 3, d_row.p + Np, sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        out_edges = h_flags[3];
        if (out_edges > cap) {
            cap = (int)(out_edges * 1.25) + 4096;
            d_il.alloc((size_t)cap);
            bind_ctx();
        }
        k_md_fill_csr<<<(Np + 7) / 8, 128, 0, st>>>(
            Np, r2, outer_stride, cap, d_pos_s.p, d_sh.p, d_outer_eid.p, d_outer_deg.p, d_row.p, d_il.p);
    };

    int last_e1_rows = 0, last_e2_rows = 0, last_il0 = 0, last_il2 = 0, last_ilt = 0;

    auto refresh_vecs = [&]() {
        if constexpr (!kWsE4) {
            k_md_refresh_vec<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, nr1, d_wo1.p, d_e1.p, d_pos_s.p, d_sh.p, d_v1.p);
            if (need_b2v) k_md_refresh_vec<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, 1, d_wo2.p, d_e2.p, d_pos_s.p, d_sh.p, d_v2.p);
        }
    };

    auto do_outer_rebuild = [&]() {
        while (true) {
            d_bin_cnt.zero((size_t)n_bins + 1, st);
            d_ovf.zero(1, st);
            k_md_wrap_and_bin<<<(Np + 255) / 256, 256, 0, st>>>(
                Np, cell, nx, ny, nz, ctx.perm, ctx.zs,
                d_pos64.p, d_ref_out.p, d_ref_l1.p, d_pos_s.p, d_atom_bin.p, d_bin_cnt.p);
            size_t cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_bin_cnt.p, d_bin_off.p, n_bins + 1, st);
            CK(cudaMemcpyAsync(d_bin_cur.p, d_bin_off.p, (size_t)n_bins * sizeof(int), cudaMemcpyDeviceToDevice, st));
            k_md_scatter_bins<<<(Np + 255) / 256, 256, 0, st>>>(
                Np, d_atom_bin.p, d_pos_s.p, d_bin_cur.p, d_bin_pos.p, d_bin_si.p);
            k_md_fill_outer<<<(Np + 7) / 8, 128, 0, st>>>(
                Np, nx, ny, nz, n_st, (float)(r_outer * r_outer), outer_stride,
                d_stencil.p, d_sh.p, d_atom_bin.p, d_pos_s.p, d_bin_off.p, d_bin_pos.p, d_bin_si.p,
                d_outer_eid.p, d_outer_deg.p, d_ovf.p);
            CK(cudaMemcpyAsync(h_flags + 2, d_ovf.p, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (h_flags[2] > outer_stride) {
                outer_stride = (h_flags[2] + 31) & ~15;
                d_outer_eid.alloc((size_t)Np * outer_stride);
                continue;
            }
            break;
        }
        rebuild_warp_list(nr1, Sp > 0, r_l1_list, tmp1_stride, d_tmp1_eid, d_tmp1_deg, d_wmax1, d_woff1, d_wo1, d_e1, d_v1, e1_rows_cap, last_e1_rows);
        if (need_b2v)  rebuild_warp_list(1, false, r_l2_list, tmp2_stride, d_tmp2_eid, d_tmp2_deg, d_wmax2, d_woff2, d_wo2, d_e2, d_v2, e2_rows_cap, last_e2_rows);
        if (need_l0)   rebuild_csr_list(r_l0_list, d_row0, d_il0, il0_cap, last_il0);
        if (need_csr2) rebuild_csr_list(r_l2_list, d_row2, d_il2, il2_cap, last_il2);
        if (need_tail) rebuild_csr_list(r_tl_list, d_rowt, d_ilt, ilt_cap, last_ilt);
        bind_ctx();
    };

    auto do_inner_l1_rebuild = [&]() {
        k_md_save_ref_l1<<<((size_t)Np * 3 + 255) / 256, 256, 0, st>>>(Np, d_pos64.p, d_ref_l1.p);
        rebuild_warp_list(nr1, Sp > 0, r_l1_list, tmp1_stride, d_tmp1_eid, d_tmp1_deg, d_wmax1, d_woff1, d_wo1, d_e1, d_v1, e1_rows_cap, last_e1_rows);
        bind_ctx();
    };

    // -------------------------------------------------------------------------
    // Step-0 exact parity check: GPU-built skin neighbor lists vs host build_ws_lists!
    // -------------------------------------------------------------------------
    do_outer_rebuild();
    refresh_vecs();
    run_k(false); run_zbl_red();
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    std::vector<float> Fs_gpu;
    Fs_gpu.resize(3 * (size_t)Np);
    CK(cudaMemcpy(Fs_gpu.data(), ctx.Fs, 3 * (size_t)Np * sizeof(float), cudaMemcpyDeviceToHost));
    double max_df = 0.0, ss_df = 0.0;
    for (int si = 0; si < Np; ++si) {
        if (wl.perm[si] < 0) continue;
        for (int c = 0; c < 3; ++c) {
            const double d = (double)Fs_gpu[3 * (size_t)si + c] - (double)Fs_init_host[3 * (size_t)si + c];
            max_df = std::max(max_df, std::fabs(d));
            ss_df += d * d;
        }
    }
    const double rms_df_mev = 1000.0 * std::sqrt(ss_df / (3.0 * N));
    std::printf("ws_md init: N=%d bins=%dx%dx%d (n_st=%d ortho=%d) r_out=%.2f r_l1=%.2f (2lvl=%d) | step0 parity: rms %.4f meV/A max %.3e eV/A\n",
                N, nx, ny, nz, n_st, is_ortho ? 1 : 0, r_outer, r_l1_list, two_level ? 1 : 0, rms_df_mev, max_df);

    // Measure live skin edge ratios
    const double e1_live_pa = (double)last_e1_rows * 32.0 / N;
    const double e2_live_pa = need_csr2 ? ((double)last_il2 / N) : (need_b2v ? ((double)last_e2_rows * 32.0 / N) : ((double)last_il0 / N));
    const double l1_skin_ratio = (wl.e1_pa > 0.0) ? (e1_live_pa / (wl.e1_pa * wl.pad1)) : 1.0;

    // -------------------------------------------------------------------------
    // Component microbenchmarks (cleanly separated from main whole-MD loop!)
    // -------------------------------------------------------------------------
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    const double ns_per_atom = 1e6 / (double)N;

    // 1. Live-skin force step time (median of 30 calls, including refresh_vecs when !kWsE4)
    std::vector<double> t_fskin;
    for (int k = 0; k < 5; ++k) { refresh_vecs(); run_k(false); run_zbl_red(); }
    CK(cudaStreamSynchronize(st));
    for (int k = 0; k < 30; ++k) {
        CK(cudaEventRecord(ev0, st));
        refresh_vecs(); run_k(false); run_zbl_red();
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_fskin.push_back((double)ms * ns_per_atom);
    }
    std::sort(t_fskin.begin(), t_fskin.end());
    const double force_skin_ns = t_fskin[t_fskin.size() / 2];

    // 2. Single outer rebuild & inner L1 rebuild cost (median of 5 calls each)
    std::vector<double> t_oreb, t_ireb;
    for (int k = 0; k < 5; ++k) {
        CK(cudaEventRecord(ev0, st));
        do_outer_rebuild();
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_oreb.push_back((double)ms * ns_per_atom);
    }
    if (two_level) {
        for (int k = 0; k < 5; ++k) {
            CK(cudaEventRecord(ev0, st));
            do_inner_l1_rebuild();
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_ireb.push_back((double)ms * ns_per_atom);
        }
    }
    std::sort(t_oreb.begin(), t_oreb.end());
    const double outer_reb_ns = t_oreb[t_oreb.size() / 2];
    double inner_reb_ns = 0.0;
    if (!t_ireb.empty()) { std::sort(t_ireb.begin(), t_ireb.end()); inner_reb_ns = t_ireb[t_ireb.size() / 2]; }

    // 3. Fused Verlet+pos_s+disp_check cost (median of 30 calls with dt=0 so state unchanged)
    std::vector<double> t_integ;
    const double thresh_out2 = (0.5 * skin_out) * (0.5 * skin_out);
    const double thresh_l1_2 = (0.5 * skin_l1)  * (0.5 * skin_l1);
    for (int k = 0; k < 30; ++k) {
        d_flags.zero(2, st);
        CK(cudaEventRecord(ev0, st));
        k_md_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, 0.0, thresh_out2, thresh_l1_2, two_level,
            ctx.perm, ctx.zs, ctx.Fs, d_invm.p, d_pos64.p, d_vel64.p, d_ref_out.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_integ.push_back((double)ms * ns_per_atom);
    }
    std::sort(t_integ.begin(), t_integ.end());
    const double integ_ns = t_integ[t_integ.size() / 2];

    // -------------------------------------------------------------------------
    // Real Whole-MD Velocity-Verlet NVE Trajectory!
    // -------------------------------------------------------------------------
    auto eval_etot = [&](double& epot, double& ekin, double& temp) {
        // After one_md_step, x=x(t), F=F(t), v=v(t-dt/2); add +0.5*dt*a(t) to get synchronous v(t) for exact E_kin
        k_md_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, +0.5 * dt, ctx.perm, ctx.Fs, d_invm.p, d_vel64.p);
        d_ekin.zero(1, st);
        k_md_ekin<<<128, 256, 0, st>>>(Np, ctx.perm, d_mass.p, d_vel64.p, d_ekin.p);
        float eg_f = 0.0f;
        CK(cudaMemcpyAsync(&eg_f, ctx.Eg, sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&ekin, d_ekin.p, sizeof(double), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        epot = (double)eg_f;
        temp = 2.0 * ekin / (3.0 * N * kMdKb);
        // restore v(t-dt/2)
        k_md_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, -0.5 * dt, ctx.perm, ctx.Fs, d_invm.p, d_vel64.p);
    };

    // Start leapfrog: forces at t=0 already computed; pull v(0) back to v(-dt/2) so step 0 computes v(+dt/2) = v(0) + 0.5*dt*a(0)!
    k_md_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, -0.5 * dt, ctx.perm, ctx.Fs, d_invm.p, d_vel64.p);
    d_flags.zero(2, st);

    auto one_md_step = [&](int& cnt_outer, int& cnt_inner) {
        k_md_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, dt, thresh_out2, thresh_l1_2, two_level,
            ctx.perm, ctx.zs, ctx.Fs, d_invm.p, d_pos64.p, d_vel64.p, d_ref_out.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
        CK(cudaMemcpyAsync(h_flags, d_flags.p, 2 * sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (h_flags[0]) {
            do_outer_rebuild();
            d_flags.zero(2, st);
            ++cnt_outer;
        } else if (two_level && h_flags[1]) {
            do_inner_l1_rebuild();
            d_flags.zero(2, st);
            ++cnt_inner;
        }
        refresh_vecs();
        run_k(false);
        run_zbl_red();
    };

    int warm_o = 0, warm_i = 0;
    for (int s = 0; s < nwarm; ++s) one_md_step(warm_o, warm_i);
    CK(cudaStreamSynchronize(st));

    double epot0 = 0.0, ekin_s = 0.0, T_start = 0.0;
    eval_etot(epot0, ekin_s, T_start);
    const double etot0 = epot0 + ekin_s;

    int n_outer = 0, n_inner = 0;
    CK(cudaStreamSynchronize(st));
    const auto wall0 = Clock::now();
    for (int s = 0; s < nsteps; ++s) one_md_step(n_outer, n_inner);
    CK(cudaStreamSynchronize(st));
    const double wall_s = secs(wall0);
    const double whole_md_ns = wall_s * 1e9 / ((double)N * nsteps);

    double epot1 = 0.0, ekin_e = 0.0, T_end = 0.0;
    eval_etot(epot1, ekin_e, T_end);
    const double etot1 = epot1 + ekin_e;
    const double dE_mev_pa = 1000.0 * (etot1 - etot0) / N;

    const double out_int = n_outer > 0 ? ((double)nsteps / n_outer) : (double)nsteps;
    const double in_int  = n_inner > 0 ? ((double)nsteps / n_inner) : (double)nsteps;
    const double reb_amort_ns = (n_outer * outer_reb_ns + n_inner * inner_reb_ns) / std::max(1, nsteps);

    std::printf("ws_md (%d steps, dt=%.2ffs, skin=%.2f/%.2f): whole_md %.3f ns/atom-step | force_skin %.3f integ %.3f reb_amort %.3f (outer %.2f x%d [every %.1f], inner %.2f x%d [every %.1f]) | l1_skin %.2fx | T %.1f->%.1fK dE %+.3f meV/at\n",
                nsteps, dt, skin_out, two_level ? skin_l1 : skin_out, whole_md_ns, force_skin_ns, integ_ns, reb_amort_ns,
                outer_reb_ns, n_outer, out_int, inner_reb_ns, n_inner, in_int, l1_skin_ratio, T_start, T_end, dE_mev_pa);
    std::printf("RESULT_WS_MD {\"name\": \"%s\", \"N\": %d, \"steps\": %d, \"dt\": %.3f, \"T0\": %.1f, \"skin_out\": %.3f, \"skin_l1\": %.3f, "
                "\"whole_md_ns\": %.4f, \"force_skin_ns\": %.4f, \"integ_ns\": %.4f, \"reb_amort_ns\": %.4f, "
                "\"outer_reb_ns\": %.4f, \"inner_reb_ns\": %.4f, \"n_outer\": %d, \"n_inner\": %d, "
                "\"e1_live_pa\": %.3f, \"e2_live_pa\": %.3f, \"l1_skin_ratio\": %.4f, "
                "\"step0_rms_mev\": %.4f, \"T_start\": %.2f, \"T_end\": %.2f, \"dE_mev_pa\": %.4f}\n",
                name, N, nsteps, dt, T0, skin_out, two_level ? skin_l1 : skin_out,
                whole_md_ns, force_skin_ns, integ_ns, reb_amort_ns,
                outer_reb_ns, inner_reb_ns, n_outer, n_inner,
                e1_live_pa, e2_live_pa, l1_skin_ratio,
                rms_df_mev, T_start, T_end, dE_mev_pa);

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFreeHost(h_flags));
    ctx = saved_ctx;
}

}  // namespace ws
