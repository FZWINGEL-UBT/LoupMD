#pragma once
// Real GPU Whole-MD Step Harness & True Two-Level Neighbor-List Engine (V21-MD) for LOUPT_WS (4 Dec 2026).
// Upgrades in V21-MD (on top of V20-MD):
//   1. V21-MD1: 100%-coalesced bin-sorted k_md_fill_outer<LANES=4> + templated k_md_filter_multi + 16x33 shared-mem
//      transpose k_md_pack_warp (eliminates fused-outer random si scatter writes: -0.5..1.3 ns B200 / -2.3..3.0 ns A100!).
//   2. V21-MD2: Zero-overhead single-branch GPU-resident CUDA 13.0 conditional graph: fuses k_md_cond_pre + step++ +
//      h_while directly into last block of k_md_verlet_step_cond, collapses 3 parallel IF nodes into ONE IF(h_reb) on
//      the hot path, and eliminates k_md_cond_post on non-rebuild steps!
//   3. V21-MD3: Vectorized 128-bit double2 SoA (pxy, pzv, vyz: 3 LDG.128/STG.128 streams vs 6 scalar streams) for both
//      A100-80GB and B200 integration speed.

// Included inside `namespace loupt` in loupt.cu (after Buf, CK, Clock, secs);
// <cub/cub.cuh> is included at global scope in loupt.cu.
namespace ws {

constexpr double kMdConv = 9.648533212e-3;   // (eV/A) / amu -> A / fs^2
constexpr double kMdKb   = 8.617333262e-5;   // eV / K

struct WsMdCell {
    double c[9];    // rows a0, a1, a2
    double inv[9];  // inv(c): frac[k] = x*inv[k] + y*inv[3+k] + z*inv[6+k]
};

struct WsMdMass {
    double inv_m[4]; // [0..S-1] = 1/mass, [3] = 0.0 (padding sentinel)
    double m[4];
};

// -----------------------------------------------------------------------------
// 1. Fused Velocity-Verlet mid-step + pos_s update + 3-tier displacement check (V21-MD3: 3x double2 128-bit!)
// -----------------------------------------------------------------------------
__global__ void k_md_verlet_step(
    int Np, int S, double dt,
    float thresh_out2, float thresh_l2_2, float thresh_l1_2,
    bool check_l2, bool check_l1,
    WsMdMass mass_sp,
    const float* __restrict__ Fs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64, double2* __restrict__ vyz64,
    const float4* __restrict__ ref_out,
    const float4* __restrict__ ref_l2,
    const float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s,
    int* __restrict__ flags  // [0]=need_outer, [1]=need_l2, [2]=need_l1
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    bool trig_out = false, trig_l2 = false, trig_l1 = false;
    if (si < Np) {
        const float4 ro = __ldg(ref_out + si);
        const uint32_t sp = __float_as_uint(ro.w);
        if ((int)sp < S) {
            const size_t i3 = (size_t)si * 3;
            const double fx = (double)Fs[i3 + 0], fy = (double)Fs[i3 + 1], fz = (double)Fs[i3 + 2];
            const double k  = dt * kMdConv * mass_sp.inv_m[sp];
            const double2 pxy = pxy64[si];
            const double2 pzv = pzv64[si];
            const double2 vyz = vyz64[si];
            const double vx = pzv.y + k * fx;
            const double vy = vyz.x + k * fy;
            const double vz = vyz.y + k * fz;
            const double x  = pxy.x + dt * vx;
            const double y  = pxy.y + dt * vy;
            const double z  = pzv.x + dt * vz;

            pxy64[si] = make_double2(x, y);
            pzv64[si] = make_double2(z, vx);
            vyz64[si] = make_double2(vy, vz);
            const float xf = (float)x, yf = (float)y, zf = (float)z;
            pos_s[si] = make_float4(xf, yf, zf, ro.w);

            const float dox = xf - ro.x, doy = yf - ro.y, doz = zf - ro.z;
            if (dox * dox + doy * doy + doz * doz >= thresh_out2) trig_out = true;
            if (check_l2) {
                const float4 r2 = __ldg(ref_l2 + si);
                const float dl2x = xf - r2.x, dl2y = yf - r2.y, dl2z = zf - r2.z;
                if (dl2x * dl2x + dl2y * dl2y + dl2z * dl2z >= thresh_l2_2) trig_l2 = true;
            }
            if (check_l1) {
                const float4 r1 = __ldg(ref_l1 + si);
                const float dl1x = xf - r1.x, dl1y = yf - r1.y, dl1z = zf - r1.z;
                if (dl1x * dl1x + dl1y * dl1y + dl1z * dl1z >= thresh_l1_2) trig_l1 = true;
            }
        }
    }
    const unsigned m_out = __ballot_sync(0xffffffffu, trig_out);
    const unsigned m_l2  = check_l2 ? __ballot_sync(0xffffffffu, trig_l2) : 0u;
    const unsigned m_l1  = check_l1 ? __ballot_sync(0xffffffffu, trig_l1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (m_out) atomicOr(flags + 0, 1);
        if (m_l2)  atomicOr(flags + 1, 1);
        if (m_l1)  atomicOr(flags + 2, 1);
    }
}

#if CUDART_VERSION >= 12040
// V21-MD2: Fused Verlet + single-branch conditional gate in last finishing block!
// Eliminates separate k_md_cond_pre, k_md_cond_post, and 2 extra IF nodes on every non-rebuild step!
__global__ void k_md_verlet_step_cond(
    int Np, int S, double dt,
    float thresh_out2, float thresh_l2_2, float thresh_l1_2,
    bool check_l2, bool check_l1, bool use_gpu_reb,
    WsMdMass mass_sp,
    const float* __restrict__ Fs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64, double2* __restrict__ vyz64,
    const float4* __restrict__ ref_out,
    const float4* __restrict__ ref_l2,
    const float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s,
    int* __restrict__ flags,  // [0..2]=need_o/2/1, [3]=step, [4]=n_run, [5]=ovf_exit, [6..8]=cnts, [9]=kind, [10]=blk_done
    cudaGraphConditionalHandle h_reb,
    cudaGraphConditionalHandle h_force,
    cudaGraphConditionalHandle h_while
) {
    __shared__ int s_trig[3];
    if (threadIdx.x < 3) s_trig[threadIdx.x] = 0;
    __syncthreads();

    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    bool trig_out = false, trig_l2 = false, trig_l1 = false;
    if (si < Np) {
        const float4 ro = __ldg(ref_out + si);
        const uint32_t sp = __float_as_uint(ro.w);
        if ((int)sp < S) {
            const size_t i3 = (size_t)si * 3;
            const double fx = (double)Fs[i3 + 0], fy = (double)Fs[i3 + 1], fz = (double)Fs[i3 + 2];
            const double k  = dt * kMdConv * mass_sp.inv_m[sp];
            const double2 pxy = pxy64[si];
            const double2 pzv = pzv64[si];
            const double2 vyz = vyz64[si];
            const double vx = pzv.y + k * fx;
            const double vy = vyz.x + k * fy;
            const double vz = vyz.y + k * fz;
            const double x  = pxy.x + dt * vx;
            const double y  = pxy.y + dt * vy;
            const double z  = pzv.x + dt * vz;

            pxy64[si] = make_double2(x, y);
            pzv64[si] = make_double2(z, vx);
            vyz64[si] = make_double2(vy, vz);
            const float xf = (float)x, yf = (float)y, zf = (float)z;
            pos_s[si] = make_float4(xf, yf, zf, ro.w);

            const float dox = xf - ro.x, doy = yf - ro.y, doz = zf - ro.z;
            if (dox * dox + doy * doy + doz * doz >= thresh_out2) trig_out = true;
            if (check_l2) {
                const float4 r2 = __ldg(ref_l2 + si);
                const float dl2x = xf - r2.x, dl2y = yf - r2.y, dl2z = zf - r2.z;
                if (dl2x * dl2x + dl2y * dl2y + dl2z * dl2z >= thresh_l2_2) trig_l2 = true;
            }
            if (check_l1) {
                const float4 r1 = __ldg(ref_l1 + si);
                const float dl1x = xf - r1.x, dl1y = yf - r1.y, dl1z = zf - r1.z;
                if (dl1x * dl1x + dl1y * dl1y + dl1z * dl1z >= thresh_l1_2) trig_l1 = true;
            }
        }
    }
    const unsigned m_out = __ballot_sync(0xffffffffu, trig_out);
    const unsigned m_l2  = check_l2 ? __ballot_sync(0xffffffffu, trig_l2) : 0u;
    const unsigned m_l1  = check_l1 ? __ballot_sync(0xffffffffu, trig_l1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (m_out) atomicOr(&s_trig[0], 1);
        if (m_l2)  atomicOr(&s_trig[1], 1);
        if (m_l1)  atomicOr(&s_trig[2], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int blk_any = s_trig[0] | (check_l2 ? s_trig[1] : 0) | (check_l1 ? s_trig[2] : 0);
        if (blk_any) {
            if (s_trig[0]) atomicOr(flags + 0, 1);
            if (check_l2 && s_trig[1]) atomicOr(flags + 1, 1);
            if (check_l1 && s_trig[2]) atomicOr(flags + 2, 1);
            __threadfence();
        }
        if (atomicAdd(flags + 10, 1) == (int)gridDim.x - 1) {
            __threadfence();
            flags[10] = 0;
            const int f0 = atomicAdd(flags + 0, 0);
            const int f1 = check_l2 ? atomicAdd(flags + 1, 0) : 0;
            const int f2 = check_l1 ? atomicAdd(flags + 2, 0) : 0;
            const int any = f0 | f1 | f2;
            if (use_gpu_reb) {
                cudaGraphSetConditional(h_reb, any ? 1u : 0u);
                if (!any) {
                    const int step = flags[3] + 1;
                    flags[3] = step;
                    cudaGraphSetConditional(h_while, (step < flags[4]) ? 1u : 0u);
                }
            } else {
                if (any) {
                    flags[5] = 1;
                    flags[9] = f0 ? 1 : (f1 ? 2 : 3);
                    cudaGraphSetConditional(h_force, 0u);
                    cudaGraphSetConditional(h_while, 0u);
                } else {
                    const int step = flags[3] + 1;
                    flags[3] = step;
                    cudaGraphSetConditional(h_while, (step < flags[4]) ? 1u : 0u);
                }
            }
        }
    }
}

// V21-MD2: Runs ONLY inside IF(h_reb) on actual rebuild steps!
__global__ void k_md_reb_dispatch(
    bool check_l2, bool check_l1,
    int* __restrict__ flags,
    cudaGraphConditionalHandle h_outer,
    cudaGraphConditionalHandle h_l2,
    cudaGraphConditionalHandle h_l1
) {
    const int f0 = flags[0];
    const int f1 = check_l2 ? flags[1] : 0;
    const int f2 = check_l1 ? flags[2] : 0;
    flags[5] = 0;
    if (f0) {
        flags[9] = 1;
        cudaGraphSetConditional(h_outer, 1u);
        if (check_l2) cudaGraphSetConditional(h_l2, 0u);
        if (check_l1) cudaGraphSetConditional(h_l1, 0u);
    } else if (f1) {
        flags[9] = 2;
        cudaGraphSetConditional(h_outer, 0u);
        cudaGraphSetConditional(h_l2, 1u);
        if (check_l1) cudaGraphSetConditional(h_l1, 0u);
    } else if (f2) {
        flags[9] = 3;
        cudaGraphSetConditional(h_outer, 0u);
        if (check_l2) cudaGraphSetConditional(h_l2, 0u);
        cudaGraphSetConditional(h_l1, 1u);
    } else {
        flags[9] = 0;
        cudaGraphSetConditional(h_outer, 0u);
        if (check_l2) cudaGraphSetConditional(h_l2, 0u);
        if (check_l1) cudaGraphSetConditional(h_l1, 0u);
    }
}

// V21-MD2 + V25-MD2b: Single-thread overflow validator inside IF(h_reb); advances step & conditionals!
// ovf_mode: 0 = no extra handle (fused Step B / unfused NO_HFORCE), 1 = unfused h_force (0 on bad),
//           2 = fused Step A h_stepb (0 on bad, more ? 1 : 0 on ok).
__global__ void k_md_check_ovf(
    int kind,  // 1=outer, 2=l2, 3=l1
    int outer_stride, int tmp1_stride, int tmp2_stride, int tmp3_stride,
    int e1_cap, int s2_cap, int s3_cap,
    const int* __restrict__ ovf,     // [0]=outer, [1]=tmp1, [2]=tmp2, [3]=tmp3
    const int* __restrict__ tot1_p,  // &woff1[nw*nr1]
    const int* __restrict__ tot2_p,  // &woff2[nw] or &row_s2[Np] or nullptr
    const int* __restrict__ tot3_p,  // &row_s3[Np] or nullptr
    int* __restrict__ flags,
    int ovf_mode,
    cudaGraphConditionalHandle h_aux,
    cudaGraphConditionalHandle h_while
) {
    bool bad = false;
    if (kind == 1) {
        if (ovf[0] > outer_stride) bad = true;
        if (ovf[1] > tmp1_stride)  bad = true;
        if (tot2_p && ovf[2] > tmp2_stride) bad = true;
        if (tot3_p && ovf[3] > tmp3_stride) bad = true;
        if (*tot1_p > e1_cap) bad = true;
        if (tot2_p && *tot2_p > s2_cap) bad = true;
        if (tot3_p && *tot3_p > s3_cap) bad = true;
    } else if (kind == 2) {
        if (ovf[1] > tmp1_stride) bad = true;
        if (tot2_p && ovf[2] > tmp2_stride) bad = true;
        if (tot3_p && ovf[3] > tmp3_stride) bad = true;
        if (*tot1_p > e1_cap) bad = true;
        if (tot2_p && *tot2_p > s2_cap) bad = true;
        if (tot3_p && *tot3_p > s3_cap) bad = true;
    } else {
        if (ovf[1] > tmp1_stride) bad = true;
        if (*tot1_p > e1_cap) bad = true;
    }
    if (bad) {
        flags[5] = 1;  // exit to host for realloc BEFORE next force/step!
        if (ovf_mode >= 1) cudaGraphSetConditional(h_aux, 0u);
        cudaGraphSetConditional(h_while, 0u);
    } else {
        if (kind == 1)      { flags[0] = 0; flags[1] = 0; flags[2] = 0; flags[6] += 1; }
        else if (kind == 2) { flags[1] = 0; flags[2] = 0; flags[7] += 1; }
        else                { flags[2] = 0; flags[8] += 1; }
        const int step = flags[3] + 1;
        flags[3] = step;
        const bool more = (step < flags[4]);
        if (ovf_mode == 2) {
            cudaGraphSetConditional(h_aux, more ? 1u : 0u);
            if (!more) cudaGraphSetConditional(h_while, 0u);
        } else {
            cudaGraphSetConditional(h_while, more ? 1u : 0u);
        }
    }
}
#endif

// Half-kick only (leapfrog startup & synchronous E_kin check)
__global__ void k_md_half_kick(
    int Np, int S, double half_dt, WsMdMass mass_sp,
    const int* __restrict__ orig_of,
    const int* __restrict__ z_sort,
    const float* __restrict__ Fs,
    double2* __restrict__ pzv64, double2* __restrict__ vyz64
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np || orig_of[si] < 0) return;
    const int sp = z_sort[si];
    if (sp < 0 || sp >= S) return;
    const size_t i3 = (size_t)si * 3;
    const double k = half_dt * kMdConv * mass_sp.inv_m[sp];
    double2 pzv = pzv64[si], vyz = vyz64[si];
    pzv.y += k * (double)Fs[i3 + 0];
    vyz.x += k * (double)Fs[i3 + 1];
    vyz.y += k * (double)Fs[i3 + 2];
    pzv64[si] = pzv;
    vyz64[si] = vyz;
}

// Compute total kinetic energy (eV) in double precision
__global__ void k_md_ekin(
    int Np, int S, WsMdMass mass_sp,
    const int* __restrict__ orig_of,
    const int* __restrict__ z_sort,
    const double2* __restrict__ pzv64, const double2* __restrict__ vyz64,
    double* __restrict__ out_ekin
) {
    __shared__ double sh[256];
    double s = 0.0;
    const int stride = gridDim.x * 256;
    for (int si = blockIdx.x * 256 + threadIdx.x; si < Np; si += stride) {
        if (orig_of[si] >= 0) {
            const int sp = z_sort[si];
            const double vx = pzv64[si].y;
            const double2 vyz = vyz64[si];
            s += 0.5 * mass_sp.m[sp] * (vx * vx + vyz.x * vyz.x + vyz.y * vyz.y) / kMdConv;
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

// -----------------------------------------------------------------------------
// U1-Water Analytic Intramolecular Potential (10-term Morse O-H + anharmonic H-O-H angle)
// Used for symplectic exact-NVE r-RESPA (`LOUPT_WS_U1_RESPA=k`, outer dt = k * inner_dt).
// -----------------------------------------------------------------------------
__device__ __host__ __forceinline__ void u1_mol_ef(
    double ox, double oy, double oz,
    double h1x, double h1y, double h1z,
    double h2x, double h2y, double h2z,
    const WsMdCell& cell,
    double& e_mol,
    double& fox, double& foy, double& foz,
    double& fh1x, double& fh1y, double& fh1z,
    double& fh2x, double& fh2y, double& fh2z
) {
    static constexpr double c_in[10] = {
        -0.17698778, 5.00087438, 0.01309023, -0.09031104, 1.86813977,
        -0.51445465, -0.05347808, 0.46195207, -1.0548385, 0.34314409
    };
    const double r0 = 0.96, a = 2.2, th0 = 104.5 * 3.14159265358979323846 / 180.0;
    auto mic = [&](double px, double py, double pz, double& dx, double& dy, double& dz) {
        const double rx = px - ox, ry = py - oy, rz = pz - oz;
        double f0 = rx * cell.inv[0] + ry * cell.inv[3] + rz * cell.inv[6];
        double f1 = rx * cell.inv[1] + ry * cell.inv[4] + rz * cell.inv[7];
        double f2 = rx * cell.inv[2] + ry * cell.inv[5] + rz * cell.inv[8];
        f0 -= nearbyint(f0); f1 -= nearbyint(f1); f2 -= nearbyint(f2);
        dx = f0 * cell.c[0] + f1 * cell.c[3] + f2 * cell.c[6];
        dy = f0 * cell.c[1] + f1 * cell.c[4] + f2 * cell.c[7];
        dz = f0 * cell.c[2] + f1 * cell.c[5] + f2 * cell.c[8];
    };
    double d1x, d1y, d1z, d2x, d2y, d2z;
    mic(h1x, h1y, h1z, d1x, d1y, d1z);
    mic(h2x, h2y, h2z, d2x, d2y, d2z);
    const double r1 = sqrt(d1x*d1x + d1y*d1y + d1z*d1z), ir1 = 1.0 / r1;
    const double r2 = sqrt(d2x*d2x + d2y*d2y + d2z*d2z), ir2 = 1.0 / r2;
    const double u1x = d1x*ir1, u1y = d1y*ir1, u1z = d1z*ir1;
    const double u2x = d2x*ir2, u2y = d2y*ir2, u2z = d2z*ir2;
    const double e1 = exp(-a * (r1 - r0)), y1 = 1.0 - e1, dy1 = a * e1;
    const double e2 = exp(-a * (r2 - r0)), y2 = 1.0 - e2, dy2 = a * e2;
    double cs = u1x*u2x + u1y*u2y + u1z*u2z;
    if (cs > 0.999999) cs = 0.999999; else if (cs < -0.999999) cs = -0.999999;
    const double dt_ang = acos(cs) - th0;
    const double sn = sqrt(cs * cs < 1.0 - 1e-12 ? (1.0 - cs * cs) : 1e-12);
    const double k1 = -ir1 / sn, k2 = -ir2 / sn;
    const double gth1x = k1 * (u2x - cs * u1x), gth1y = k1 * (u2y - cs * u1y), gth1z = k1 * (u2z - cs * u1z);
    const double gth2x = k2 * (u1x - cs * u2x), gth2y = k2 * (u1y - cs * u2y), gth2z = k2 * (u1z - cs * u2z);

    const double ys = y1 + y2, y2sum = y1*y1 + y2*y2, y12 = y1 * y2, dt2 = dt_ang * dt_ang;
    e_mol = c_in[0]*ys + c_in[1]*y2sum + c_in[2]*y12 + c_in[3]*dt_ang + c_in[4]*dt2
          + c_in[5]*dt2*dt_ang + c_in[6]*dt2*dt2 + c_in[7]*ys*dt_ang
          + c_in[8]*(y1*y1*y1 + y2*y2*y2) + c_in[9]*y12*ys;

    const double py1 = c_in[0] + 2.0*c_in[1]*y1 + c_in[2]*y2 + c_in[7]*dt_ang + 3.0*c_in[8]*y1*y1 + c_in[9]*(2.0*y12 + y2*y2);
    const double py2 = c_in[0] + 2.0*c_in[1]*y2 + c_in[2]*y1 + c_in[7]*dt_ang + 3.0*c_in[8]*y2*y2 + c_in[9]*(2.0*y12 + y1*y1);
    const double pt  = c_in[3] + 2.0*c_in[4]*dt_ang + 3.0*c_in[5]*dt2 + 4.0*c_in[6]*dt2*dt_ang + c_in[7]*ys;

    const double gh1x = py1 * dy1 * u1x + pt * gth1x;
    const double gh1y = py1 * dy1 * u1y + pt * gth1y;
    const double gh1z = py1 * dy1 * u1z + pt * gth1z;
    const double gh2x = py2 * dy2 * u2x + pt * gth2x;
    const double gh2y = py2 * dy2 * u2y + pt * gth2y;
    const double gh2z = py2 * dy2 * u2z + pt * gth2z;
    fh1x = -gh1x; fh1y = -gh1y; fh1z = -gh1z;
    fh2x = -gh2x; fh2y = -gh2y; fh2z = -gh2z;
    fox  = gh1x + gh2x; foy = gh1y + gh2y; foz = gh1z + gh2z;
}

__global__ void k_md_u1_epot64(
    int Nm, WsMdCell cell,
    const int3* __restrict__ mols,
    const double2* __restrict__ pxy64, const double2* __restrict__ pzv64,
    double* __restrict__ out_epot
) {
    __shared__ double sh[256];
    double s = 0.0;
    const int stride = gridDim.x * 256;
    for (int mi = blockIdx.x * 256 + threadIdx.x; mi < Nm; mi += stride) {
        const int3 m = mols[mi];
        const double2 o_xy = pxy64[m.x],  h1_xy = pxy64[m.y], h2_xy = pxy64[m.z];
        double e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z;
        u1_mol_ef(o_xy.x, o_xy.y, pzv64[m.x].x, h1_xy.x, h1_xy.y, pzv64[m.y].x, h2_xy.x, h2_xy.y, pzv64[m.z].x,
                  cell, e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z);
        s += e_mol;
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_epot, sh[0]);
}

// Per-molecule symplectic Velocity-Verlet r-RESPA inner step (1 thread = 1 H2O molecule)
__global__ void k_md_u1_respa_step(
    int Nm, int k_sub, double dt_in, double dt_out,
    float thresh_out2, float thresh_l2_2, float thresh_l1_2,
    bool check_l2, bool check_l1,
    double inv_m_o, double inv_m_h, WsMdCell cell,
    const int3* __restrict__ mols,
    const float* __restrict__ Fs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64, double2* __restrict__ vyz64,
    const float4* __restrict__ ref_out, const float4* __restrict__ ref_l2, const float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s, int* __restrict__ flags
) {
    const int mi = blockIdx.x * blockDim.x + threadIdx.x;
    bool trig_out = false, trig_l2 = false, trig_l1 = false;
    if (mi < Nm) {
        const int3 m = mols[mi];
        const int io = m.x, ih1 = m.y, ih2 = m.z;
        const float4 roo = __ldg(ref_out + io), roh1 = __ldg(ref_out + ih1), roh2 = __ldg(ref_out + ih2);
        double2 oxy = pxy64[io],  ozv = pzv64[io],  ovyz = vyz64[io];
        double2 h1xy = pxy64[ih1], h1zv = pzv64[ih1], h1vyz = vyz64[ih1];
        double2 h2xy = pxy64[ih2], h2zv = pzv64[ih2], h2vyz = vyz64[ih2];

        double ox = oxy.x, oy = oxy.y, oz = ozv.x, ovx = ozv.y, ovy = ovyz.x, ovz = ovyz.y;
        double h1x = h1xy.x, h1y = h1xy.y, h1z = h1zv.x, h1vx = h1zv.y, h1vy = h1vyz.x, h1vz = h1vyz.y;
        double h2x = h2xy.x, h2y = h2xy.y, h2z = h2zv.x, h2vx = h2zv.y, h2vy = h2vyz.x, h2vz = h2vyz.y;

        // Full outer kick (handles merged post-half-kick + pre-half-kick across macro-steps)
        const double ko_out = dt_out * kMdConv * inv_m_o, kh_out = dt_out * kMdConv * inv_m_h;
        ovx  += ko_out * (double)Fs[3*(size_t)io + 0];  ovy  += ko_out * (double)Fs[3*(size_t)io + 1];  ovz  += ko_out * (double)Fs[3*(size_t)io + 2];
        h1vx += kh_out * (double)Fs[3*(size_t)ih1 + 0]; h1vy += kh_out * (double)Fs[3*(size_t)ih1 + 1]; h1vz += kh_out * (double)Fs[3*(size_t)ih1 + 2];
        h2vx += kh_out * (double)Fs[3*(size_t)ih2 + 0]; h2vy += kh_out * (double)Fs[3*(size_t)ih2 + 1]; h2vz += kh_out * (double)Fs[3*(size_t)ih2 + 2];

        const double ko_h = 0.5 * dt_in * kMdConv * inv_m_o, kh_h = 0.5 * dt_in * kMdConv * inv_m_h;
        double e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z;
        u1_mol_ef(ox, oy, oz, h1x, h1y, h1z, h2x, h2y, h2z, cell, e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z);

        for (int sub = 0; sub < k_sub; ++sub) {
            ovx += ko_h * fox; ovy += ko_h * foy; ovz += ko_h * foz;
            h1vx += kh_h * fh1x; h1vy += kh_h * fh1y; h1vz += kh_h * fh1z;
            h2vx += kh_h * fh2x; h2vy += kh_h * fh2y; h2vz += kh_h * fh2z;
            ox  += dt_in * ovx;  oy  += dt_in * ovy;  oz  += dt_in * ovz;
            h1x += dt_in * h1vx; h1y += dt_in * h1vy; h1z += dt_in * h1vz;
            h2x += dt_in * h2vx; h2y += dt_in * h2vy; h2z += dt_in * h2vz;
            u1_mol_ef(ox, oy, oz, h1x, h1y, h1z, h2x, h2y, h2z, cell, e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z);
            ovx += ko_h * fox; ovy += ko_h * foy; ovz += ko_h * foz;
            h1vx += kh_h * fh1x; h1vy += kh_h * fh1y; h1vz += kh_h * fh1z;
            h2vx += kh_h * fh2x; h2vy += kh_h * fh2y; h2vz += kh_h * fh2z;
        }

        pxy64[io] = make_double2(ox, oy);   pzv64[io] = make_double2(oz, ovx);   vyz64[io] = make_double2(ovy, ovz);
        pxy64[ih1] = make_double2(h1x, h1y); pzv64[ih1] = make_double2(h1z, h1vx); vyz64[ih1] = make_double2(h1vy, h1vz);
        pxy64[ih2] = make_double2(h2x, h2y); pzv64[ih2] = make_double2(h2z, h2vx); vyz64[ih2] = make_double2(h2vy, h2vz);

        auto wr_chk = [&](int si, float xf, float yf, float zf, const float4& ro) {
            pos_s[si] = make_float4(xf, yf, zf, ro.w);
            float dx = xf - ro.x, dy = yf - ro.y, dz = zf - ro.z;
            if (dx*dx + dy*dy + dz*dz >= thresh_out2) trig_out = true;
            if (check_l2) { float4 r2 = __ldg(ref_l2 + si); dx = xf-r2.x; dy = yf-r2.y; dz = zf-r2.z; if (dx*dx+dy*dy+dz*dz >= thresh_l2_2) trig_l2 = true; }
            if (check_l1) { float4 r1 = __ldg(ref_l1 + si); dx = xf-r1.x; dy = yf-r1.y; dz = zf-r1.z; if (dx*dx+dy*dy+dz*dz >= thresh_l1_2) trig_l1 = true; }
        };
        wr_chk(io,  (float)ox,  (float)oy,  (float)oz,  roo);
        wr_chk(ih1, (float)h1x, (float)h1y, (float)h1z, roh1);
        wr_chk(ih2, (float)h2x, (float)h2y, (float)h2z, roh2);
    }
    const unsigned m_out = __ballot_sync(0xffffffffu, trig_out);
    const unsigned m_l2  = check_l2 ? __ballot_sync(0xffffffffu, trig_l2) : 0u;
    const unsigned m_l1  = check_l1 ? __ballot_sync(0xffffffffu, trig_l1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (m_out) atomicOr(flags + 0, 1);
        if (m_l2)  atomicOr(flags + 1, 1);
        if (m_l1)  atomicOr(flags + 2, 1);
    }
}

#if CUDART_VERSION >= 12040
__global__ void k_md_u1_respa_step_cond(
    int Nm, int k_sub, double dt_in, double dt_out,
    float thresh_out2, float thresh_l2_2, float thresh_l1_2,
    bool check_l2, bool check_l1, bool use_gpu_reb,
    double inv_m_o, double inv_m_h, WsMdCell cell,
    const int3* __restrict__ mols,
    const float* __restrict__ Fs,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64, double2* __restrict__ vyz64,
    const float4* __restrict__ ref_out, const float4* __restrict__ ref_l2, const float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s, int* __restrict__ flags,
    cudaGraphConditionalHandle h_reb, cudaGraphConditionalHandle h_force, cudaGraphConditionalHandle h_while
) {
    __shared__ int s_trig[3];
    if (threadIdx.x < 3) s_trig[threadIdx.x] = 0;
    __syncthreads();
    const int mi = blockIdx.x * blockDim.x + threadIdx.x;
    bool trig_out = false, trig_l2 = false, trig_l1 = false;
    if (mi < Nm) {
        const int3 m = mols[mi];
        const int io = m.x, ih1 = m.y, ih2 = m.z;
        const float4 roo = __ldg(ref_out + io), roh1 = __ldg(ref_out + ih1), roh2 = __ldg(ref_out + ih2);
        double2 oxy = pxy64[io],  ozv = pzv64[io],  ovyz = vyz64[io];
        double2 h1xy = pxy64[ih1], h1zv = pzv64[ih1], h1vyz = vyz64[ih1];
        double2 h2xy = pxy64[ih2], h2zv = pzv64[ih2], h2vyz = vyz64[ih2];

        double ox = oxy.x, oy = oxy.y, oz = ozv.x, ovx = ozv.y, ovy = ovyz.x, ovz = ovyz.y;
        double h1x = h1xy.x, h1y = h1xy.y, h1z = h1zv.x, h1vx = h1zv.y, h1vy = h1vyz.x, h1vz = h1vyz.y;
        double h2x = h2xy.x, h2y = h2xy.y, h2z = h2zv.x, h2vx = h2zv.y, h2vy = h2vyz.x, h2vz = h2vyz.y;

        const double ko_out = dt_out * kMdConv * inv_m_o, kh_out = dt_out * kMdConv * inv_m_h;
        ovx  += ko_out * (double)Fs[3*(size_t)io + 0];  ovy  += ko_out * (double)Fs[3*(size_t)io + 1];  ovz  += ko_out * (double)Fs[3*(size_t)io + 2];
        h1vx += kh_out * (double)Fs[3*(size_t)ih1 + 0]; h1vy += kh_out * (double)Fs[3*(size_t)ih1 + 1]; h1vz += kh_out * (double)Fs[3*(size_t)ih1 + 2];
        h2vx += kh_out * (double)Fs[3*(size_t)ih2 + 0]; h2vy += kh_out * (double)Fs[3*(size_t)ih2 + 1]; h2vz += kh_out * (double)Fs[3*(size_t)ih2 + 2];

        const double ko_h = 0.5 * dt_in * kMdConv * inv_m_o, kh_h = 0.5 * dt_in * kMdConv * inv_m_h;
        double e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z;
        u1_mol_ef(ox, oy, oz, h1x, h1y, h1z, h2x, h2y, h2z, cell, e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z);

        for (int sub = 0; sub < k_sub; ++sub) {
            ovx += ko_h * fox; ovy += ko_h * foy; ovz += ko_h * foz;
            h1vx += kh_h * fh1x; h1vy += kh_h * fh1y; h1vz += kh_h * fh1z;
            h2vx += kh_h * fh2x; h2vy += kh_h * fh2y; h2vz += kh_h * fh2z;
            ox  += dt_in * ovx;  oy  += dt_in * ovy;  oz  += dt_in * ovz;
            h1x += dt_in * h1vx; h1y += dt_in * h1vy; h1z += dt_in * h1vz;
            h2x += dt_in * h2vx; h2y += dt_in * h2vy; h2z += dt_in * h2vz;
            u1_mol_ef(ox, oy, oz, h1x, h1y, h1z, h2x, h2y, h2z, cell, e_mol, fox, foy, foz, fh1x, fh1y, fh1z, fh2x, fh2y, fh2z);
            ovx += ko_h * fox; ovy += ko_h * foy; ovz += ko_h * foz;
            h1vx += kh_h * fh1x; h1vy += kh_h * fh1y; h1vz += kh_h * fh1z;
            h2vx += kh_h * fh2x; h2vy += kh_h * fh2y; h2vz += kh_h * fh2z;
        }

        pxy64[io] = make_double2(ox, oy);   pzv64[io] = make_double2(oz, ovx);   vyz64[io] = make_double2(ovy, ovz);
        pxy64[ih1] = make_double2(h1x, h1y); pzv64[ih1] = make_double2(h1z, h1vx); vyz64[ih1] = make_double2(h1vy, h1vz);
        pxy64[ih2] = make_double2(h2x, h2y); pzv64[ih2] = make_double2(h2z, h2vx); vyz64[ih2] = make_double2(h2vy, h2vz);

        auto wr_chk = [&](int si, float xf, float yf, float zf, const float4& ro) {
            pos_s[si] = make_float4(xf, yf, zf, ro.w);
            float dx = xf - ro.x, dy = yf - ro.y, dz = zf - ro.z;
            if (dx*dx + dy*dy + dz*dz >= thresh_out2) trig_out = true;
            if (check_l2) { float4 r2 = __ldg(ref_l2 + si); dx = xf-r2.x; dy = yf-r2.y; dz = zf-r2.z; if (dx*dx+dy*dy+dz*dz >= thresh_l2_2) trig_l2 = true; }
            if (check_l1) { float4 r1 = __ldg(ref_l1 + si); dx = xf-r1.x; dy = yf-r1.y; dz = zf-r1.z; if (dx*dx+dy*dy+dz*dz >= thresh_l1_2) trig_l1 = true; }
        };
        wr_chk(io,  (float)ox,  (float)oy,  (float)oz,  roo);
        wr_chk(ih1, (float)h1x, (float)h1y, (float)h1z, roh1);
        wr_chk(ih2, (float)h2x, (float)h2y, (float)h2z, roh2);
    }
    const unsigned m_out = __ballot_sync(0xffffffffu, trig_out);
    const unsigned m_l2  = check_l2 ? __ballot_sync(0xffffffffu, trig_l2) : 0u;
    const unsigned m_l1  = check_l1 ? __ballot_sync(0xffffffffu, trig_l1) : 0u;
    if ((threadIdx.x & 31) == 0) {
        if (m_out) atomicOr(&s_trig[0], 1);
        if (m_l2)  atomicOr(&s_trig[1], 1);
        if (m_l1)  atomicOr(&s_trig[2], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int blk_any = s_trig[0] | (check_l2 ? s_trig[1] : 0) | (check_l1 ? s_trig[2] : 0);
        if (blk_any) {
            if (s_trig[0]) atomicOr(flags + 0, 1);
            if (check_l2 && s_trig[1]) atomicOr(flags + 1, 1);
            if (check_l1 && s_trig[2]) atomicOr(flags + 2, 1);
            __threadfence();
        }
        if (atomicAdd(flags + 10, 1) == (int)gridDim.x - 1) {
            __threadfence();
            flags[10] = 0;
            const int f0 = atomicAdd(flags + 0, 0);
            const int f1 = check_l2 ? atomicAdd(flags + 1, 0) : 0;
            const int f2 = check_l1 ? atomicAdd(flags + 2, 0) : 0;
            const int any = f0 | f1 | f2;
            if (use_gpu_reb) {
                cudaGraphSetConditional(h_reb, any ? 1u : 0u);
                if (!any) {
                    const int step = flags[3] + 1;
                    flags[3] = step;
                    cudaGraphSetConditional(h_while, (step < flags[4]) ? 1u : 0u);
                }
            } else {
                if (any) {
                    flags[5] = 1;
                    flags[9] = f0 ? 1 : (f1 ? 2 : 3);
                    cudaGraphSetConditional(h_force, 0u);
                    cudaGraphSetConditional(h_while, 0u);
                } else {
                    const int step = flags[3] + 1;
                    flags[3] = step;
                    cudaGraphSetConditional(h_while, (step < flags[4]) ? 1u : 0u);
                }
            }
        }
    }
}
#endif

// Exact FP64 potential energy reduction (immune to FP32 atomicAdd ULP loss at |E| ~ 2e8 eV!)
__global__ void k_md_epot64(
    int Np, bool has_sw, bool tail_on,
    const int* __restrict__ orig_of,
    const int* __restrict__ z_sort,
    const float* __restrict__ sws,
    const float* __restrict__ Eml,
    const float* __restrict__ ezs,
    const float* __restrict__ e0z,
    const float* __restrict__ et,
    double* __restrict__ out_epot
) {
    __shared__ double sh[256];
    double s = 0.0;
    const int stride = gridDim.x * 256;
    for (int si = blockIdx.x * 256 + threadIdx.x; si < Np; si += stride) {
        if (orig_of[si] >= 0) {
            double ei = has_sw ? ((double)sws[si] * (double)Eml[si] + (double)ezs[si]) : (double)Eml[si];
            ei += (double)e0z[z_sort[si]];
            if (tail_on) ei += (double)et[si];
            s += ei;
        }
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out_epot, sh[0]);
}

// Save float4 reference positions on inner rebuild (no wrapping so outer shift codes stay exact!)
__global__ void k_md_save_ref(int Np, const float4* __restrict__ pos_s, float4* __restrict__ ref_a, float4* __restrict__ ref_b) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si < Np) {
        const float4 v = __ldg(pos_s + si);
        ref_a[si] = v;
        if (ref_b) ref_b[si] = v;
    }
}

// -----------------------------------------------------------------------------
// 2. Spatial Cell-List Binning + Coalesced Bin-Sorted Outer Fill (V21-MD1)
// -----------------------------------------------------------------------------
__global__ void k_md_wrap_and_bin(
    int Np, WsMdCell cell, int nx, int ny, int nz,
    const int* __restrict__ orig_of,
    const int* __restrict__ z_sort,
    double2* __restrict__ pxy64, double2* __restrict__ pzv64,
    float4* __restrict__ ref_out,
    float4* __restrict__ ref_l2,
    float4* __restrict__ ref_l1,
    float4* __restrict__ pos_s,
    int* __restrict__ atom_bin,
    int* __restrict__ bin_cnt
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np) return;
    if (orig_of[si] < 0) {
        atom_bin[si] = -1;
        ref_out[si] = make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(3u));
        return;
    }
    const double2 pxy = pxy64[si];
    double2 pzv = pzv64[si];
    const double x0 = pxy.x, y0 = pxy.y, z0 = pzv.x;
    double f0 = x0 * cell.inv[0] + y0 * cell.inv[3] + z0 * cell.inv[6];
    double f1 = x0 * cell.inv[1] + y0 * cell.inv[4] + z0 * cell.inv[7];
    double f2 = x0 * cell.inv[2] + y0 * cell.inv[5] + z0 * cell.inv[8];
    f0 -= floor(f0); if (f0 >= 1.0) f0 = 0.0;
    f1 -= floor(f1); if (f1 >= 1.0) f1 = 0.0;
    f2 -= floor(f2); if (f2 >= 1.0) f2 = 0.0;

    const double x = f0 * cell.c[0] + f1 * cell.c[3] + f2 * cell.c[6];
    const double y = f0 * cell.c[1] + f1 * cell.c[4] + f2 * cell.c[7];
    const double z = f0 * cell.c[2] + f1 * cell.c[5] + f2 * cell.c[8];
    pxy64[si] = make_double2(x, y);
    pzv.x = z; pzv64[si] = pzv;
    const float4 pf = make_float4((float)x, (float)y, (float)z, __uint_as_float((uint32_t)z_sort[si]));
    pos_s[si]   = pf;
    ref_out[si] = pf;
    ref_l2[si]  = pf;
    ref_l1[si]  = pf;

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
    int* __restrict__ bin_si,
    int* __restrict__ bin_b,
    int* __restrict__ si_p
) {
    const int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= Np) return;
    const int b = atom_bin[si];
    if (b < 0) { si_p[si] = 0; return; }
    const int dst = atomicAdd(bin_cur + b, 1);
    const float4 p = pos_s[si];
    bin_pos[dst] = make_float4(p.x, p.y, p.z, __int_as_float(si));
    bin_si[dst] = si;
    bin_b[dst] = b;
    si_p[si] = dst;
}

constexpr int kMaxStSmem = 343;

// V23-MD1: 100%-coalesced bin-sorted outer builder with packed sj in bin_pos.w (0 bin_si loads!) + hoisted pi+sv (-33% inner FP ops!)
template <int LANES>
__global__ void __launch_bounds__(128) k_md_fill_outer(
    int N, int nx, int ny, int nz, int n_st,
    float r_outer2, int outer_stride,
    const char4* __restrict__ stencil,
    const float4* __restrict__ sh_in,
    const int* __restrict__ bin_off,
    const float4* __restrict__ bin_pos,
    const int* __restrict__ bin_b,
    uint32_t* __restrict__ outer_eid, int* __restrict__ outer_deg,
    int* __restrict__ ovf0
) {
    __shared__ float4 sSh[32];
    __shared__ char4  sSt[kMaxStSmem];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    const int n_st_sm = (n_st <= kMaxStSmem) ? n_st : 0;
    for (int k = threadIdx.x; k < n_st_sm; k += 128) sSt[k] = stencil[k];
    __syncthreads();

    constexpr int ATOMS_PER_BLK = 128 / LANES;
    const int sub_id = threadIdx.x / LANES;
    const int sub_ln = threadIdx.x & (LANES - 1);
    const int p_atom = blockIdx.x * ATOMS_PER_BLK + sub_id;
    if (p_atom >= N) return;

    const int b  = __ldg(bin_b + p_atom);
    const float4 pi = __ldg(bin_pos + p_atom);

    const int bz = b % nz;
    const int tmp = b / nz;
    const int by = tmp % ny;
    const int bx = tmp / ny;

    const int sub_in_warp = (threadIdx.x & 31) / LANES;
    const unsigned sub_mask = (((1u << LANES) - 1u) << (sub_in_warp * LANES));
    const unsigned lo_mask  = (((1u << sub_ln) - 1u) << (sub_in_warp * LANES));

    uint32_t* dst_o = outer_eid + (size_t)p_atom * outer_stride;
    int deg = 0;

    for (int s = 0; s < n_st; ++s) {
        const char4 st = n_st_sm ? sSt[s] : __ldg(stencil + s);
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
        const float pix = pi.x + sv.x, piy = pi.y + sv.y, piz = pi.z + sv.z;
        const int nb = (nbx * ny + nby) * nz + nbz;
        const int p0 = __ldg(bin_off + nb);
        const int p1 = __ldg(bin_off + nb + 1);

        for (int p = p0; p < p1; p += LANES) {
            const int idx = p + sub_ln;
            bool hit_o = false;
            uint32_t eid = 0u;
            if (idx < p1 && (idx != p_atom || sc != 13)) {
                const float4 pj = __ldg(bin_pos + idx);
                const float vx = pix - pj.x;
                const float vy = piy - pj.y;
                const float vz = piz - pj.z;
                const float d2 = vx * vx + vy * vy + vz * vz;
                if (d2 < r_outer2 && d2 > 1e-12f) {
                    hit_o = true;
                    const uint32_t sj = (uint32_t)__float_as_int(pj.w);
                    eid = (sj << 5) | (uint32_t)sc;
                }
            }
            const unsigned bmo = __ballot_sync(sub_mask, hit_o) & sub_mask;
            if (bmo) {
                if (hit_o) {
                    const int rk = __popc(bmo & lo_mask);
                    if (deg + rk < outer_stride) dst_o[deg + rk] = eid;
                }
                deg += __popc(bmo);
            }
        }
    }
    if (sub_ln == 0) {
        outer_deg[p_atom] = deg;
        if (deg > outer_stride) atomicMax(ovf0, deg);
    }
}

// V25-MD1 v2: Parallel 8-bin-in-flight 1-warp-per-home-bin outer builder (ZERO sNbr smem buffer, 8x MLP, 4.3x fewer bin_pos/bin_off loads!)
template <int NB_W = 8>
__global__ void __launch_bounds__(128) k_md_fill_outer_bin(
    int n_bins, int nx, int ny, int nz, int n_st,
    float r_outer2, int outer_stride,
    const char4* __restrict__ stencil,
    const float4* __restrict__ sh_in,
    const int* __restrict__ bin_off,
    const float4* __restrict__ bin_pos,
    uint32_t* __restrict__ outer_eid, int* __restrict__ outer_deg,
    int* __restrict__ ovf0
) {
    constexpr int LPB = 32 / NB_W;  // lanes per neighbor bin (4 for NB_W=8, 8 for NB_W=4)
    __shared__ float4 sSh[32];
    __shared__ char4  sSt[kMaxStSmem];
    __shared__ float4 sHPos[4][8];

    const int tid = threadIdx.x;
    if (tid < 32) sSh[tid] = sh_in[tid];
    const int n_st_sm = (n_st <= kMaxStSmem) ? n_st : 0;
    for (int k = tid; k < n_st_sm; k += 128) sSt[k] = stencil[k];
    __syncthreads();

    const int wid = tid >> 5;
    const int ln  = tid & 31;
    const int b   = blockIdx.x * 4 + wid;
    if (b >= n_bins) return;

    const int h0 = __ldg(bin_off + b);
    const int h1 = __ldg(bin_off + b + 1);
    if (h0 >= h1) return;

    const int bz  = b % nz;
    const int tmp = b / nz;
    const int by  = tmp % ny;
    const int bx  = tmp / ny;
    const int sub_b = ln / LPB;
    const int sub_l = ln & (LPB - 1);
    const unsigned lo_mask = (1u << ln) - 1u;

    for (int hb = h0; hb < h1; hb += 8) {
        const int nh = min(8, h1 - hb);
        if (ln < nh) sHPos[wid][ln] = __ldg(bin_pos + hb + ln);
        __syncwarp();

        int deg[8] = {};
        for (int s0 = 0; s0 < n_st; s0 += NB_W) {
            const int s = s0 + sub_b;
            int p0 = 0, p1 = 0, sc = 13;
            if (s < n_st) {
                const char4 st = n_st_sm ? sSt[s] : __ldg(stencil + s);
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

                sc = (sx + 1) * 9 + (sy + 1) * 3 + (sz + 1);
                const int nb = (nbx * ny + nby) * nz + nbz;
                p0 = __ldg(bin_off + nb);
                p1 = __ldg(bin_off + nb + 1);
            }
            int cnt = p1 - p0;
            int max_cnt = cnt;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) max_cnt = max(max_cnt, __shfl_xor_sync(0xffffffffu, max_cnt, off));
            if (max_cnt <= 0) continue;

            const float4 sv = sSh[sc];
            for (int off = 0; off < max_cnt; off += LPB) {
                const int idx = p0 + off + sub_l;
                const bool valid = (off + sub_l < cnt);
                float nx_j = 0.0f, ny_j = 0.0f, nz_j = 0.0f;
                uint32_t eid_j = 0u;
                if (valid) {
                    const float4 pj = __ldg(bin_pos + idx);
                    nx_j = pj.x - sv.x;
                    ny_j = pj.y - sv.y;
                    nz_j = pj.z - sv.z;
                    const uint32_t sj = (uint32_t)__float_as_int(pj.w);
                    eid_j = (sj << 5) | (uint32_t)sc;
                }
                for (int h = 0; h < nh; ++h) {
                    const float4 pi = sHPos[wid][h];
                    bool hit = false;
                    if (valid && (idx != hb + h || sc != 13)) {
                        const float vx = pi.x - nx_j;
                        const float vy = pi.y - ny_j;
                        const float vz = pi.z - nz_j;
                        const float d2 = vx * vx + vy * vy + vz * vz;
                        if (d2 < r_outer2 && d2 > 1e-12f) hit = true;
                    }
                    const unsigned bm = __ballot_sync(0xffffffffu, hit);
                    if (bm) {
                        if (hit) {
                            const int rk = __popc(bm & lo_mask);
                            if (deg[h] + rk < outer_stride) {
                                outer_eid[(size_t)(hb + h) * outer_stride + deg[h] + rk] = eid_j;
                            }
                        }
                        deg[h] += __popc(bm);
                    }
                }
            }
        }
        if (ln == 0) {
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h < nh) {
                    outer_deg[hb + h] = deg[h];
                    if (deg[h] > outer_stride) atomicMax(ovf0, deg[h]);
                }
            }
        }
        __syncwarp();
    }
}

// -----------------------------------------------------------------------------
// 3. Fast 1-Pass Bin-Sorted Filter & Coalesced Pack Kernels (V20-MD1 + V20-MD2)
// -----------------------------------------------------------------------------
__global__ void k_md_wo1_to_wo2(int nw, int nr1, const int* __restrict__ wo1, int* __restrict__ wo2) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < nw) {
        wo2[2 * w + 0] = wo1[w * (nr1 + 1)];
        wo2[2 * w + 1] = wo1[w * (nr1 + 1) + nr1];
    }
}

// V33b-MD: 32-lane (1 warp/atom) + 2x MLP double-fetch + 100%-coalesced 128B smem-buffered multi-list filter!
template <int NR1, bool DO_L2, bool DO_L3, bool PART_L2>
__global__ void __launch_bounds__(128) k_md_filter_multi(
    int N, bool by_sp1, float r1_sq, int outer_stride, int tmp1_stride,
    float r2_sq, float r2_core2, int tmp2_stride,
    float r3_sq, int tmp3_stride,
    const int* __restrict__ bin_si,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ sh_in,
    const uint32_t* __restrict__ outer_eid,
    const int* __restrict__ outer_deg,
    uint32_t* __restrict__ tmp1_eid, int* __restrict__ tmp1_deg,
    uint32_t* __restrict__ tmp2_eid, int* __restrict__ tmp2_deg, int* __restrict__ tmp2_live,
    uint32_t* __restrict__ tmp3_eid, int* __restrict__ tmp3_deg,
    float4* __restrict__ ref_l2_dst, float4* __restrict__ ref_l1_dst,
    int* __restrict__ ovf4  // writes [1]=tmp1, [2]=tmp2, [3]=tmp3
) {
    __shared__ float4   sSh[32];
    __shared__ uint32_t sB1[4][NR1][64];
    __shared__ uint32_t sB2L[DO_L2 ? 4 : 1][DO_L2 ? 64 : 1];
    __shared__ uint32_t sB2S[(DO_L2 && PART_L2) ? 4 : 1][(DO_L2 && PART_L2) ? 64 : 1];
    __shared__ uint32_t sB3[DO_L3 ? 4 : 1][DO_L3 ? 64 : 1];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int ln  = threadIdx.x & 31;
    const int p_atom = blockIdx.x * 4 + wid;
    if (p_atom >= N) return;

    const int si  = __ldg(bin_si + p_atom);
    const float4 pi = __ldg(pos_s + si);
    if (ln == 0) {
        if (ref_l2_dst) ref_l2_dst[si] = pi;
        if (ref_l1_dst) ref_l1_dst[si] = pi;
    }
    const int deg = min(__ldg(outer_deg + p_atom), outer_stride);
    if (deg <= 0) {
        if (ln < NR1) tmp1_deg[si * NR1 + ln] = 0;
        if (ln == 0) {
            if constexpr (DO_L2) { tmp2_deg[si] = 0; if constexpr (PART_L2) tmp2_live[si] = 0; }
            if constexpr (DO_L3) tmp3_deg[si] = 0;
        }
        return;
    }
    const uint32_t* src = outer_eid + (size_t)p_atom * outer_stride;
    uint32_t* row2 = DO_L2 ? (tmp2_eid + (size_t)p_atom * tmp2_stride) : nullptr;
    uint32_t* row3 = DO_L3 ? (tmp3_eid + (size_t)p_atom * tmp3_stride) : nullptr;
    const unsigned lo_mask = (1u << ln) - 1u;

    int out1[NR1], buf1[NR1];
#pragma unroll
    for (int s = 0; s < NR1; ++s) { out1[s] = 0; buf1[s] = 0; }
    int out2 = 0, buf2 = 0, out2s = 0, buf2s = 0, out3 = 0, buf3 = 0;

    auto push_fwd = [&](uint32_t* sb, int& bn, int& on, uint32_t* dst, int stride, bool hit, uint32_t val) {
        const unsigned bm = __ballot_sync(0xffffffffu, hit);
        if (!bm) return;
        if (hit) sb[bn + __popc(bm & lo_mask)] = val;
        bn += __popc(bm);
        if (bn >= 32) {
            __syncwarp();
            if (on + ln < stride) dst[on + ln] = sb[ln];
            on += 32;
            bn -= 32;
            const uint32_t rem = (ln < bn) ? sb[32 + ln] : 0u;
            __syncwarp();
            if (ln < bn) sb[ln] = rem;
            __syncwarp();
        }
    };
    auto flush_fwd = [&](uint32_t* sb, int bn, int on, uint32_t* dst, int stride) {
        if (bn > 0) {
            __syncwarp();
            if (ln < bn && on + ln < stride) dst[on + ln] = sb[ln];
        }
    };
    auto push_bwd = [&](uint32_t* sb, int& bn, int& on, uint32_t* dst, int stride, int min_pos, bool hit, uint32_t val) {
        const unsigned bm = __ballot_sync(0xffffffffu, hit);
        if (!bm) return;
        if (hit) sb[bn + __popc(bm & lo_mask)] = val;
        bn += __popc(bm);
        if (bn >= 32) {
            __syncwarp();
            const int pos = stride - on - 32 + ln;
            if (pos >= min_pos && pos < stride) dst[pos] = sb[31 - ln];
            on += 32;
            bn -= 32;
            const uint32_t rem = (ln < bn) ? sb[32 + ln] : 0u;
            __syncwarp();
            if (ln < bn) sb[ln] = rem;
            __syncwarp();
        }
    };

    auto eval_edge = [&](uint32_t eid, int& sp1, bool& h2l, bool& h2s, bool& h3, float4 pj) {
        const float4 sv = sSh[eid & 31u];
        const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
        const float d2 = vx * vx + vy * vy + vz * vz;
        if (d2 < r1_sq) sp1 = by_sp1 ? (int)__float_as_uint(pj.w) : 0;
        if constexpr (DO_L2) {
            if (d2 < r2_sq) {
                if constexpr (PART_L2) { if (d2 < r2_core2) h2l = true; else h2s = true; }
                else h2l = true;
            }
        }
        if constexpr (DO_L3) { if (d2 < r3_sq) h3 = true; }
    };
    auto emit_chunk = [&](uint32_t eid, int sp1, bool h2l, bool h2s, bool h3) {
#pragma unroll
        for (int s = 0; s < NR1; ++s) {
            push_fwd(sB1[wid][s], buf1[s], out1[s],
                     tmp1_eid + ((size_t)p_atom * NR1 + s) * tmp1_stride, tmp1_stride, sp1 == s, eid);
        }
        if constexpr (DO_L2) {
            push_fwd(sB2L[wid], buf2, out2, row2, tmp2_stride, h2l, eid);
            if constexpr (PART_L2) {
                push_bwd(sB2S[wid], buf2s, out2s, row2, tmp2_stride, out2 + buf2, h2s, eid);
            }
        }
        if constexpr (DO_L3) {
            push_fwd(sB3[wid], buf3, out3, row3, tmp3_stride, h3, eid);
        }
    };

    for (int k0 = 0; k0 < deg; k0 += 64) {
        const int ka = k0 + ln, kb = k0 + 32 + ln;
        const bool va = (ka < deg), vb = (kb < deg);
        const uint32_t eid0 = va ? __ldg(src + ka) : 0u;
        const uint32_t eid1 = vb ? __ldg(src + kb) : 0u;
        const float4 pj0 = va ? __ldg(pos_s + (eid0 >> 5)) : make_float4(0,0,0,0);
        const float4 pj1 = vb ? __ldg(pos_s + (eid1 >> 5)) : make_float4(0,0,0,0);

        int sp1_0 = -1, sp1_1 = -1;
        bool h2l_0 = false, h2s_0 = false, h3_0 = false;
        bool h2l_1 = false, h2s_1 = false, h3_1 = false;
        if (va) eval_edge(eid0, sp1_0, h2l_0, h2s_0, h3_0, pj0);
        if (vb) eval_edge(eid1, sp1_1, h2l_1, h2s_1, h3_1, pj1);

        emit_chunk(eid0, sp1_0, h2l_0, h2s_0, h3_0);
        if (k0 + 32 < deg) emit_chunk(eid1, sp1_1, h2l_1, h2s_1, h3_1);
    }

#pragma unroll
    for (int s = 0; s < NR1; ++s) {
        flush_fwd(sB1[wid][s], buf1[s], out1[s],
                  tmp1_eid + ((size_t)p_atom * NR1 + s) * tmp1_stride, tmp1_stride);
    }
    if constexpr (DO_L2) {
        flush_fwd(sB2L[wid], buf2, out2, row2, tmp2_stride);
        if constexpr (PART_L2) {
            if (buf2s > 0) {
                __syncwarp();
                const int tot_live = out2 + buf2;
                const int pos = tmp2_stride - 1 - (out2s + ln);
                if (ln < buf2s && pos >= tot_live && pos < tmp2_stride) row2[pos] = sB2S[wid][ln];
            }
        }
    }
    if constexpr (DO_L3) {
        flush_fwd(sB3[wid], buf3, out3, row3, tmp3_stride);
    }

    if (ln == 0) {
        int mx1 = 0;
#pragma unroll
        for (int s = 0; s < NR1; ++s) {
            const int c1 = out1[s] + buf1[s];
            tmp1_deg[si * NR1 + s] = c1;
            if (c1 > mx1) mx1 = c1;
        }
        if (mx1 > tmp1_stride) atomicMax(ovf4 + 1, mx1);
        if constexpr (DO_L2) {
            const int live2 = out2 + buf2;
            const int tot2 = PART_L2 ? (live2 + out2s + buf2s) : live2;
            tmp2_deg[si] = tot2;
            if constexpr (PART_L2) tmp2_live[si] = live2;
            if (tot2 > tmp2_stride) atomicMax(ovf4 + 2, tot2);
        }
        if constexpr (DO_L3) {
            const int tot3 = out3 + buf3;
            tmp3_deg[si] = tot3;
            if (tot3 > tmp3_stride) atomicMax(ovf4 + 3, tot3);
        }
    }
}

// V33b-MD: 32-lane (1 warp/atom) + 2x MLP double-fetch + coalesced 128B smem-buffered filter (outer_eid, tmp2_eid, or tmp3_eid -> tmp_eid!)
template <int NR, bool DEG_BY_SI, bool PART_SRC>
__global__ void __launch_bounds__(128) k_md_filter_to_tmp(
    int N, bool by_sp, float r_cut2, int src_stride, int tmp_stride,
    const int* __restrict__ bin_si,
    const float4* __restrict__ pos_s,
    const float4* __restrict__ sh_in,
    const uint32_t* __restrict__ src_eid,
    const int* __restrict__ src_deg,
    const int* __restrict__ src_live,
    uint32_t* __restrict__ tmp_eid,
    int* __restrict__ tmp_deg,
    float4* __restrict__ ref_dst,
    int* __restrict__ overflow_max
) {
    __shared__ float4   sSh[32];
    __shared__ uint32_t sB1[4][NR][64];
    if (threadIdx.x < 32) sSh[threadIdx.x] = sh_in[threadIdx.x];
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int ln  = threadIdx.x & 31;
    const int p_atom = blockIdx.x * 4 + wid;
    if (p_atom >= N) return;

    const int si  = __ldg(bin_si + p_atom);
    const float4 pi = __ldg(pos_s + si);
    if (ref_dst && ln == 0) ref_dst[si] = pi;
    const int raw_deg = DEG_BY_SI ? __ldg(src_deg + si) : __ldg(src_deg + p_atom);
    const int deg = min(raw_deg, src_stride);
    if (deg <= 0) {
        if (ln < NR) tmp_deg[si * NR + ln] = 0;
        return;
    }
    const int live = PART_SRC ? min(__ldg(src_live + si), deg) : deg;
    const uint32_t* src = src_eid + (size_t)p_atom * src_stride;
    const unsigned lo_mask = (1u << ln) - 1u;

    int out_s[NR], buf_s[NR];
#pragma unroll
    for (int s = 0; s < NR; ++s) { out_s[s] = 0; buf_s[s] = 0; }

    auto push_sp = [&](uint32_t eid, int sp) {
#pragma unroll
        for (int s = 0; s < NR; ++s) {
            const bool hit = (sp == s);
            const unsigned bm = __ballot_sync(0xffffffffu, hit);
            if (!bm) continue;
            uint32_t* sb = sB1[wid][s];
            if (hit) sb[buf_s[s] + __popc(bm & lo_mask)] = eid;
            buf_s[s] += __popc(bm);
            if (buf_s[s] >= 32) {
                __syncwarp();
                if (out_s[s] + ln < tmp_stride)
                    tmp_eid[((size_t)p_atom * NR + s) * tmp_stride + out_s[s] + ln] = sb[ln];
                out_s[s] += 32;
                buf_s[s] -= 32;
                const uint32_t rem = (ln < buf_s[s]) ? sb[32 + ln] : 0u;
                __syncwarp();
                if (ln < buf_s[s]) sb[ln] = rem;
                __syncwarp();
            }
        }
    };
    auto eval_sp = [&](uint32_t eid, float4 pj) -> int {
        const float4 sv = sSh[eid & 31u];
        const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
        return (vx * vx + vy * vy + vz * vz < r_cut2) ? (by_sp ? (int)__float_as_uint(pj.w) : 0) : -1;
    };

    for (int k0 = 0; k0 < deg; k0 += 64) {
        const int ka = k0 + ln, kb = k0 + 32 + ln;
        const bool va = (ka < deg), vb = (kb < deg);
        const int ska = (PART_SRC && ka >= live) ? (src_stride - 1 - (ka - live)) : ka;
        const int skb = (PART_SRC && kb >= live) ? (src_stride - 1 - (kb - live)) : kb;
        const uint32_t eid0 = va ? __ldg(src + ska) : 0u;
        const uint32_t eid1 = vb ? __ldg(src + skb) : 0u;
        const float4 pj0 = va ? __ldg(pos_s + (eid0 >> 5)) : make_float4(0,0,0,0);
        const float4 pj1 = vb ? __ldg(pos_s + (eid1 >> 5)) : make_float4(0,0,0,0);

        const int sp0 = va ? eval_sp(eid0, pj0) : -1;
        const int sp1 = vb ? eval_sp(eid1, pj1) : -1;
        push_sp(eid0, sp0);
        if (k0 + 32 < deg) push_sp(eid1, sp1);
    }

#pragma unroll
    for (int s = 0; s < NR; ++s) {
        if (buf_s[s] > 0) {
            __syncwarp();
            if (ln < buf_s[s] && out_s[s] + ln < tmp_stride)
                tmp_eid[((size_t)p_atom * NR + s) * tmp_stride + out_s[s] + ln] = sB1[wid][s][ln];
        }
    }
    if (ln == 0) {
        int mx = 0;
#pragma unroll
        for (int s = 0; s < NR; ++s) {
            const int c = out_s[s] + buf_s[s];
            tmp_deg[si * NR + s] = c;
            if (c > mx) mx = c;
        }
        if (mx > tmp_stride) atomicMax(overflow_max, mx);
    }
}

// V22-MD1 + V23-MD1 + V26-MD1: Zero-memmove CSR packer reading contiguous p_atom-ordered tmp_eid via si_p!
__global__ void __launch_bounds__(128) k_md_pack_csr(
    int Np, int tmp_stride, int max_edges,
    const int* __restrict__ si_p,
    const int* __restrict__ tmp_deg,
    const int* __restrict__ tmp_live,
    const uint32_t* __restrict__ tmp_eid,
    const int* __restrict__ csr_row,
    uint32_t* __restrict__ csr_il
) {
    const int sub_id = threadIdx.x >> 4;
    const int sub_ln = threadIdx.x & 15;
    const int si = blockIdx.x * 8 + sub_id;
    if (si >= Np) return;
    const int deg = min(__ldg(tmp_deg + si), tmp_stride);
    if (deg <= 0) return;
    const int live = tmp_live ? min(__ldg(tmp_live + si), deg) : deg;
    const int off = __ldg(csr_row + si);
    const int pid = __ldg(si_p + si);
    const uint32_t* src = tmp_eid + (size_t)pid * tmp_stride;
    for (int k = sub_ln; k < deg; k += 16) {
        const int dst = off + k;
        if (dst < max_edges) {
            const int sk = (k < live) ? k : (tmp_stride - 1 - (k - live));
            csr_il[dst] = __ldg(src + sk);
        }
    }
}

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

// V20-MD1 + V26-MD1: 100% coalesced 16x33 shared-memory transpose warp packer (p_atom-ordered tmp_eid via si_p!)
__global__ void __launch_bounds__(128) k_md_pack_warp(
    int nw, int nr, int tmp_stride, int rows_cap,
    const int* __restrict__ si_p,
    const int* __restrict__ woff,
    const int* __restrict__ tmp_deg,
    const uint32_t* __restrict__ tmp_eid,
    int* __restrict__ wo,
    uint32_t* __restrict__ ew
) {
    __shared__ uint32_t sTile[4][16][33];
    __shared__ int      sDeg[4][32];
    __shared__ int      sPid[4][32];
    const int wid = threadIdx.x >> 5;
    const int ln  = threadIdx.x & 31;
    const int w   = blockIdx.x * 4 + wid;
    if (w >= nw) return;
    const int si0 = w * 32;
    if (ln <= nr) wo[w * (nr + 1) + ln] = min(woff[w * nr + ln], rows_cap);
    sPid[wid][ln] = __ldg(si_p + si0 + ln);
    const int sub    = ln >> 4;   // 0 or 1 (2 atoms loaded in parallel per warp)
    const int lane16 = ln & 15;
    for (int s = 0; s < nr; ++s) {
        const int r0 = woff[w * nr + s];
        const int r1 = woff[w * nr + s + 1];
        const int n_rows = r1 - r0;
        if (n_rows <= 0) continue;
        sDeg[wid][ln] = min(tmp_deg[(si0 + ln) * nr + s], tmp_stride);
        __syncwarp();
        for (int k0 = 0; k0 < n_rows; k0 += 16) {
            const int rem = min(16, n_rows - k0);
            for (int a = sub; a < 32; a += 2) {
                const int da = sDeg[wid][a];
                const int kk = k0 + lane16;
                const int pa = sPid[wid][a];
                sTile[wid][lane16][a] = (kk < da) ? __ldg(tmp_eid + ((size_t)pa * nr + s) * tmp_stride + kk) : 0xffffffffu;
            }
            __syncwarp();
            for (int kk = 0; kk < rem; ++kk) {
                const int r = r0 + k0 + kk;
                if (r < rows_cap) ew[(size_t)r * 32 + ln] = sTile[wid][kk][ln];
            }
            __syncwarp();
        }
    }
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

// Dispatch helpers for compile-time <LANES> and <NR1, DO_L2, DO_L3, PART_L2>
inline void launch_fill_outer(
    int lanes, bool use_bin_outer, cudaStream_t st,
    int N, int n_bins, int nx, int ny, int nz, int n_st,
    float r_outer2, int outer_stride,
    const char4* stencil, const float4* sh_in, const int* bin_off,
    const float4* bin_pos, const int* bin_b,
    uint32_t* outer_eid, int* outer_deg, int* ovf0
) {
    if (use_bin_outer && n_bins >= 64) {
        const int g = (n_bins + 3) / 4;
        if (lanes == 8) k_md_fill_outer_bin<4><<<g, 128, 0, st>>>(n_bins, nx, ny, nz, n_st, r_outer2, outer_stride, stencil, sh_in, bin_off, bin_pos, outer_eid, outer_deg, ovf0);
        else            k_md_fill_outer_bin<8><<<g, 128, 0, st>>>(n_bins, nx, ny, nz, n_st, r_outer2, outer_stride, stencil, sh_in, bin_off, bin_pos, outer_eid, outer_deg, ovf0);
        return;
    }
    auto go = [&](auto Lc) {
        constexpr int L = decltype(Lc)::value;
        const int ab = 128 / L;
        const int g = (N + ab - 1) / ab;
        k_md_fill_outer<L><<<g, 128, 0, st>>>(N, nx, ny, nz, n_st, r_outer2, outer_stride, stencil, sh_in, bin_off, bin_pos, bin_b, outer_eid, outer_deg, ovf0);
    };
    if (lanes == 16)     go(std::integral_constant<int, 16>{});
    else if (lanes == 8) go(std::integral_constant<int, 8>{});
    else                 go(std::integral_constant<int, 4>{});
}

inline void launch_filter_multi(
    int nr1, bool do_l2, bool do_l3, bool part_l2, cudaStream_t st,
    int N, bool by_sp1, float r1_sq, int outer_stride, int tmp1_stride,
    float r2_sq, float r2_core2, int tmp2_stride, float r3_sq, int tmp3_stride,
    const int* bin_si, const float4* pos_s, const float4* sh_in,
    const uint32_t* outer_eid, const int* outer_deg,
    uint32_t* tmp1_eid, int* tmp1_deg,
    uint32_t* tmp2_eid, int* tmp2_deg, int* tmp2_live,
    uint32_t* tmp3_eid, int* tmp3_deg,
    float4* ref_l2_dst, float4* ref_l1_dst,
    int* ovf4
) {
    const int g = (N + 3) / 4;
    auto go_p = [&](auto Nrc, auto P2c) {
        constexpr int NR = decltype(Nrc)::value;
        constexpr bool P2 = decltype(P2c)::value;
        if (!do_l2 && !do_l3)
            k_md_filter_multi<NR, false, false, false><<<g, 128, 0, st>>>(N, by_sp1, r1_sq, outer_stride, tmp1_stride, r2_sq, r2_core2, tmp2_stride, r3_sq, tmp3_stride, bin_si, pos_s, sh_in, outer_eid, outer_deg, tmp1_eid, tmp1_deg, tmp2_eid, tmp2_deg, tmp2_live, tmp3_eid, tmp3_deg, ref_l2_dst, ref_l1_dst, ovf4);
        else if (do_l2 && !do_l3)
            k_md_filter_multi<NR, true, false, P2><<<g, 128, 0, st>>>(N, by_sp1, r1_sq, outer_stride, tmp1_stride, r2_sq, r2_core2, tmp2_stride, r3_sq, tmp3_stride, bin_si, pos_s, sh_in, outer_eid, outer_deg, tmp1_eid, tmp1_deg, tmp2_eid, tmp2_deg, tmp2_live, tmp3_eid, tmp3_deg, ref_l2_dst, ref_l1_dst, ovf4);
        else if (!do_l2 && do_l3)
            k_md_filter_multi<NR, false, true, false><<<g, 128, 0, st>>>(N, by_sp1, r1_sq, outer_stride, tmp1_stride, r2_sq, r2_core2, tmp2_stride, r3_sq, tmp3_stride, bin_si, pos_s, sh_in, outer_eid, outer_deg, tmp1_eid, tmp1_deg, tmp2_eid, tmp2_deg, tmp2_live, tmp3_eid, tmp3_deg, ref_l2_dst, ref_l1_dst, ovf4);
        else
            k_md_filter_multi<NR, true, true, P2><<<g, 128, 0, st>>>(N, by_sp1, r1_sq, outer_stride, tmp1_stride, r2_sq, r2_core2, tmp2_stride, r3_sq, tmp3_stride, bin_si, pos_s, sh_in, outer_eid, outer_deg, tmp1_eid, tmp1_deg, tmp2_eid, tmp2_deg, tmp2_live, tmp3_eid, tmp3_deg, ref_l2_dst, ref_l1_dst, ovf4);
    };
    auto go = [&](auto Nrc) {
        if (part_l2) go_p(Nrc, std::true_type{});
        else         go_p(Nrc, std::false_type{});
    };
    if (nr1 == 1)      go(std::integral_constant<int, 1>{});
    else if (nr1 == 2) go(std::integral_constant<int, 2>{});
    else               go(std::integral_constant<int, 3>{});
}

inline void launch_filter_to_tmp(
    int nr, bool deg_by_si, bool part_src, cudaStream_t st,
    int N, bool by_sp, float r2, int src_stride, int tmp_stride,
    const int* bin_si, const float4* pos_s, const float4* sh_in,
    const uint32_t* src_eid, const int* src_deg, const int* src_live,
    uint32_t* tmp_eid, int* tmp_deg, float4* ref_dst, int* ovf_p
) {
    const int g = (N + 3) / 4;
    auto go = [&](auto Nrc) {
        constexpr int NR = decltype(Nrc)::value;
        if (!deg_by_si)
            k_md_filter_to_tmp<NR, false, false><<<g, 128, 0, st>>>(N, by_sp, r2, src_stride, tmp_stride, bin_si, pos_s, sh_in, src_eid, src_deg, nullptr, tmp_eid, tmp_deg, ref_dst, ovf_p);
        else if (part_src)
            k_md_filter_to_tmp<NR, true, true><<<g, 128, 0, st>>>(N, by_sp, r2, src_stride, tmp_stride, bin_si, pos_s, sh_in, src_eid, src_deg, src_live, tmp_eid, tmp_deg, ref_dst, ovf_p);
        else
            k_md_filter_to_tmp<NR, true, false><<<g, 128, 0, st>>>(N, by_sp, r2, src_stride, tmp_stride, bin_si, pos_s, sh_in, src_eid, src_deg, nullptr, tmp_eid, tmp_deg, ref_dst, ovf_p);
    };
    if (nr == 1)      go(std::integral_constant<int, 1>{});
    else if (nr == 2) go(std::integral_constant<int, 2>{});
    else              go(std::integral_constant<int, 3>{});
}

// -----------------------------------------------------------------------------
// 4. Whole-MD Driver (V20-MD): 100% GPU-resident conditional graph NVE MD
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
    RunKFn&& run_k, RunZblFn&& run_zbl_red,
    double b2r_rband = 0.0, bool b2r_band_split = false
) {
    const int nsteps = std::getenv("LOUPT_WS_MD_STEPS") ? std::atoi(std::getenv("LOUPT_WS_MD_STEPS")) : 500;
    const int nwarm  = std::getenv("LOUPT_WS_MD_WARM")  ? std::atoi(std::getenv("LOUPT_WS_MD_WARM"))  : 50;
    const double dt  = std::getenv("LOUPT_WS_MD_DT")    ? std::atof(std::getenv("LOUPT_WS_MD_DT"))    : 1.0;
    const double T0  = std::getenv("LOUPT_WS_MD_TEMP")  ? std::atof(std::getenv("LOUPT_WS_MD_TEMP"))  : (S == 3 ? 600.0 : 300.0);
    const double skin_out   = std::getenv("LOUPT_WS_MD_SKIN")   ? std::atof(std::getenv("LOUPT_WS_MD_SKIN"))   : (S == 3 ? 2.00 : 2.50);
    const double skin_l2_in = std::getenv("LOUPT_WS_MD_L2SKIN") ? std::atof(std::getenv("LOUPT_WS_MD_L2SKIN")) : (S == 3 ? 0.50 : 0.85);
    const bool need_l0   = (C0 > 0);
    const bool need_b2v  = two_l;
    const bool share_l1_a3 = need_b2v && (rc2 <= rc1 + 1e-6) &&
                             (!std::getenv("LOUPT_WS_MD_SHARE_L1A3") || std::atoi(std::getenv("LOUPT_WS_MD_SHARE_L1A3")) != 0);
    const bool need_b2v_sep = need_b2v && !share_l1_a3;
    const bool need_csr2 = (b2p && !b2p_same_r0) || (b2r && !b2r_same_r0);
    const bool need_tail = sep_tail;
    const bool need_l2_any = need_b2v_sep || need_csr2 || need_l0 || need_tail;

    // V24b-MD1: 0.25A STO L1 skin beat 0.45A on both B200 (-0.047 ns) and A100 (-0.097 ns) by avoiding the 3.905A lattice shell!
    const double skin_l1_def = (S == 3) ? 0.25 : 0.40;
    const double skin_l1_in = std::getenv("LOUPT_WS_MD_L1SKIN") ? std::atof(std::getenv("LOUPT_WS_MD_L1SKIN")) : skin_l1_def;
    const int lanes_outer = std::getenv("LOUPT_WS_MD_LANES") ? std::atoi(std::getenv("LOUPT_WS_MD_LANES")) : 4;
    const bool use_bin_outer = (!std::getenv("LOUPT_WS_MD_BINOUTER") || std::atoi(std::getenv("LOUPT_WS_MD_BINOUTER")) != 0);
    const int use_graph = std::getenv("LOUPT_WS_MD_GRAPH") ? std::atoi(std::getenv("LOUPT_WS_MD_GRAPH")) : 1;
    const int gpu_reb_env = std::getenv("LOUPT_WS_MD_GPUREB") ? std::atoi(std::getenv("LOUPT_WS_MD_GPUREB")) : 1;

    double rc_max = rc1;
    if (need_l0)   rc_max = std::max(rc_max, r0);
    if (need_b2v_sep || need_csr2) rc_max = std::max(rc_max, rc2);
    if (need_tail) rc_max = std::max(rc_max, tail_rc);

    // Effective 3-tier skins: skin_out >= skin_l2 >= skin_l1
    const double skin_l2 = (need_l2_any && skin_l2_in > 1e-6 && skin_l2_in < skin_out - 1e-6) ? skin_l2_in : skin_out;
    const bool check_l2  = (need_l2_any && skin_l2 < skin_out - 1e-6);
    const double skin_l1 = (skin_l1_in > 1e-6 && skin_l1_in < skin_l2 - 1e-6) ? skin_l1_in : skin_l2;
    const bool check_l1  = (skin_l1 < skin_l2 - 1e-6) || (!need_l2_any && skin_l1 < skin_out - 1e-6);

    const double r_l1_list = rc1 + skin_l1;
    const double r_l2_list = share_l1_a3 ? r_l1_list : (rc2 + skin_l2);
    const double r_l0_list = r0 + skin_l2;
    const double r_tl_list = tail_rc + skin_l2;
    const double r_outer   = rc_max + skin_out;

    // Pick smallest valid CSR list (rc_src >= rc1) as L1 inner-filter source (2.5-3.5x fewer edges than outer!)
    int l1_src_kind = 0; // 0=outer_eid, 1=d_il2, 2=d_il0, 3=d_ilt
    if (check_l2) {
        double best_rc = 1e9;
        if (need_csr2 && rc2 >= rc1 - 1e-6 && rc2 < best_rc) { best_rc = rc2; l1_src_kind = 1; }
        if (need_l0   && r0  >= rc1 - 1e-6 && r0  < best_rc) { best_rc = r0;  l1_src_kind = 2; }
        if (need_tail && tail_rc >= rc1 - 1e-6 && tail_rc < best_rc) { best_rc = tail_rc; l1_src_kind = 3; }
    }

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

    // V23-MD1: Fine r_outer/2.0 spatial bins (~3.6A, sphere-trimmed stencil) preserve tight L1/L2 cache locality!
    const double bw_env = std::getenv("LOUPT_WS_MD_BW") ? std::atof(std::getenv("LOUPT_WS_MD_BW")) : 0.0;
    const double target_bw = (bw_env > 0.5) ? bw_env : (r_outer / 2.0);
    int nbin_dim[3], rad_dim[3];
    for (int k = 0; k < 3; ++k) {
        int nb = std::max(1, (int)std::floor(h_plane[k] / target_bw));
        int rx = (int)std::ceil(r_outer / (h_plane[k] / nb));
        while (nb > 1 && 2 * rx + 1 > nb) {
            --nb;
            rx = (int)std::ceil(r_outer / (h_plane[k] / nb));
        }
        if (nb == 1) rx = 1;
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

    // Initialize species-sorted SoA FP64 pos, Maxwell-Boltzmann vel (COM zeroed), and species masses
    std::vector<double> h_px((size_t)Np, 0.0), h_py((size_t)Np, 0.0), h_pz((size_t)Np, 0.0);
    std::vector<double> h_vx((size_t)Np, 0.0), h_vy((size_t)Np, 0.0), h_vz((size_t)Np, 0.0);
    WsMdMass mass_sp{};
    for (int k = 0; k < 4; ++k) { mass_sp.inv_m[k] = 0.0; mass_sp.m[k] = 1.0; }
    std::mt19937_64 rng(20261204ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    double p_com[3] = {0.0, 0.0, 0.0}, m_tot = 0.0;
    for (int si = 0; si < Np; ++si) {
        const int oi = wl.perm[si];
        if (oi < 0) continue;
        h_px[si] = pos_init[3 * (size_t)oi + 0];
        h_py[si] = pos_init[3 * (size_t)oi + 1];
        h_pz[si] = pos_init[3 * (size_t)oi + 2];
        const int Z = Z_atom[oi];
        const int sp = wl.z_sort[si];
        const double m = (Z >= 0 && Z < 87 && kMass[Z] > 0.0) ? kMass[Z] : 16.0;
        if (sp >= 0 && sp < 3) { mass_sp.m[sp] = m; mass_sp.inv_m[sp] = 1.0 / m; }
        const double sig = std::sqrt(kMdKb * T0 * kMdConv / m);
        const double vx = sig * nd(rng), vy = sig * nd(rng), vz = sig * nd(rng);
        h_vx[si] = vx; h_vy[si] = vy; h_vz[si] = vz;
        p_com[0] += m * vx; p_com[1] += m * vy; p_com[2] += m * vz;
        m_tot += m;
    }
    double ekin0 = 0.0;
    for (int si = 0; si < Np; ++si) {
        if (wl.perm[si] < 0) continue;
        const int sp = wl.z_sort[si];
        h_vx[si] -= p_com[0] / m_tot;
        h_vy[si] -= p_com[1] / m_tot;
        h_vz[si] -= p_com[2] / m_tot;
        ekin0 += 0.5 * mass_sp.m[sp] * (h_vx[si]*h_vx[si] + h_vy[si]*h_vy[si] + h_vz[si]*h_vz[si]) / kMdConv;
    }
    const double T_init = (ekin0 > 0.0) ? (2.0 * ekin0 / (3.0 * N * kMdKb)) : T0;
    const double vsc = (T_init > 1e-12 && T0 > 0.0) ? std::sqrt(T0 / T_init) : 0.0;
    for (int si = 0; si < Np; ++si) { h_vx[si] *= vsc; h_vy[si] *= vsc; h_vz[si] *= vsc; }

    // Device buffers (generous initial capacities so in-graph rebuilds never overflow!)
    cudaStream_t st = ctx.st;
    const int nw = Np / 32;
    const int nr1 = (Sp > 0) ? S : 1;
    const double rho = (double)N / std::max(vol, 1.0);
    int outer_stride = std::max(64, (int)std::ceil(1.85 * rho * (4.0 / 3.0) * 3.14159265 * r_outer * r_outer * r_outer) + 48);
    outer_stride = (outer_stride + 15) & ~15;
    int tmp1_stride  = std::max(24, (int)std::ceil(2.1 * rho * (4.0 / 3.0) * 3.14159265 * r_l1_list * r_l1_list * r_l1_list) + 24);
    tmp1_stride = (tmp1_stride + 7) & ~7;
    const double r_l2_max = std::max({need_b2v_sep || need_csr2 ? r_l2_list : 0.0, need_l0 ? r_l0_list : 0.0, need_tail ? r_tl_list : 0.0, 2.0});
    int tmp2_stride  = std::max(32, (int)std::ceil(2.1 * rho * (4.0 / 3.0) * 3.14159265 * r_l2_max * r_l2_max * r_l2_max) + 32);
    tmp2_stride = (tmp2_stride + 15) & ~15;

    Buf<double2> d_pxy, d_pzv, d_vyz;
    Buf<double>  d_ekin, d_epot64;
    Buf<float4> d_pos_s, d_pos_s2, d_ref_out, d_ref_l2, d_ref_l1, d_sh, d_bin_pos, d_v1, d_v2;
    Buf<char4>  d_stencil;
    Buf<int>    d_atom_bin, d_bin_cnt, d_bin_off, d_bin_cur, d_bin_si, d_bin_b, d_si_p, d_outer_deg, d_flags, d_ovf;
    Buf<int>    d_tmp1_deg, d_wmax1, d_woff1, d_wo1;
    Buf<int>    d_tmp2_deg, d_tmp2_live, d_wmax2, d_woff2, d_wo2, d_tmp3_deg;
    Buf<int>    d_row0, d_row2, d_rowt;
    Buf<uint32_t> d_outer_eid, d_tmp1_eid, d_e1, d_tmp2_eid, d_e2, d_tmp3_eid, d_il0, d_il2, d_ilt;
    Buf<unsigned char> d_cub_tmp;

    // Assign fused multi-list filter slots: Slot 1 = L1, Slot 2 = B2V / CSR2 / L0, Slot 3 = tail / L0
    const int slot2_kind = need_b2v_sep ? 1 : (need_csr2 ? 2 : (need_l0 ? 3 : 0));
    const double slot2_r = (slot2_kind == 1 || slot2_kind == 2) ? r_l2_list : (slot2_kind == 3 ? r_l0_list : 0.0);
    const double slot2_base = (slot2_kind == 1 || slot2_kind == 2) ? rc2 : (slot2_kind == 3 ? r0 : 0.0);
    const int slot3_kind = need_tail ? 1 : ((need_l0 && slot2_kind != 3) ? 2 : 0);
    const double slot3_r = (slot3_kind == 1) ? r_tl_list : (slot3_kind == 2 ? r_l0_list : 0.0);
    const bool need_slot4_l0 = (need_l0 && slot2_kind != 3 && slot3_kind != 2);
    const int do_part = std::getenv("LOUPT_WS_MD_PART") ? std::atoi(std::getenv("LOUPT_WS_MD_PART")) : 2;
    const double cpad = std::getenv("LOUPT_WS_MD_CPAD") ? std::atof(std::getenv("LOUPT_WS_MD_CPAD")) : 0.06;
    const bool part_l2 = (slot2_kind == 2) && (b2r_band_split || (do_part >= 1));
    const double r2_core = !part_l2 ? slot2_r
                         : (b2r_band_split ? std::min(slot2_r, b2r_rband + skin_l2)
                                           : std::min(slot2_r, slot2_base + cpad));
    int tmp3_stride = tmp2_stride;

    std::vector<double2> h_pxy((size_t)Np), h_pzv((size_t)Np), h_vyz((size_t)Np);
    for (int si = 0; si < Np; ++si) {
        h_pxy[si] = make_double2(h_px[si], h_py[si]);
        h_pzv[si] = make_double2(h_pz[si], h_vx[si]);
        h_vyz[si] = make_double2(h_vy[si], h_vz[si]);
    }
    d_pxy.up(h_pxy); d_pzv.up(h_pzv); d_vyz.up(h_vyz);
    std::vector<float4> h_ref_init = wl.pos_s;
    float pad_w3 = 0.0f; { const uint32_t u3 = 3u; std::memcpy(&pad_w3, &u3, 4); }
    for (int si = 0; si < Np; ++si) if (wl.perm[si] < 0) h_ref_init[si] = make_float4(0.0f, 0.0f, 0.0f, pad_w3);
    d_pos_s.up(h_ref_init); d_pos_s2.up(h_ref_init); d_ref_out.up(h_ref_init); d_ref_l2.up(h_ref_init); d_ref_l1.up(h_ref_init);
    d_ekin.alloc(1); d_epot64.alloc(1);
    d_sh.up(h_sh); d_stencil.up(h_stencil);
    d_atom_bin.alloc((size_t)Np); d_bin_cnt.alloc((size_t)n_bins + 1); d_bin_off.alloc((size_t)n_bins + 1);
    d_bin_cur.alloc((size_t)n_bins); d_bin_si.alloc((size_t)Np); d_bin_b.alloc((size_t)Np); d_si_p.alloc((size_t)Np); d_bin_pos.alloc((size_t)Np);
    d_outer_deg.alloc((size_t)Np); d_flags.alloc(16); d_ovf.alloc(4);
    d_outer_eid.alloc((size_t)Np * outer_stride);
    d_tmp1_deg.alloc((size_t)Np * nr1); d_tmp1_eid.alloc((size_t)Np * nr1 * tmp1_stride);
    d_wmax1.alloc((size_t)nw * nr1 + 1); d_woff1.alloc((size_t)nw * nr1 + 1); d_wo1.alloc((size_t)nw * (nr1 + 1));
    int e1_rows_cap = nw * nr1 * std::max(8, (int)(tmp1_stride * 0.75));
    d_e1.alloc((size_t)e1_rows_cap * 32);
    if constexpr (!kWsE4) d_v1.alloc((size_t)e1_rows_cap * 32);

    if (slot2_kind > 0 || need_slot4_l0) {
        d_tmp2_deg.alloc((size_t)Np + 1);
        if (part_l2) d_tmp2_live.alloc((size_t)Np + 1);
        d_tmp2_eid.alloc((size_t)Np * tmp2_stride);
    }
    if (slot3_kind > 0) {
        d_tmp3_deg.alloc((size_t)Np + 1);
        d_tmp3_eid.alloc((size_t)Np * tmp3_stride);
    }
    int e2_rows_cap = 0;
    if (need_b2v) d_wo2.alloc((size_t)nw * 2);
    if (need_b2v_sep) {
        d_wmax2.alloc((size_t)nw + 1); d_woff2.alloc((size_t)nw + 1);
        e2_rows_cap = nw * std::max(8, (int)(tmp2_stride * 0.75));
        d_e2.alloc((size_t)e2_rows_cap * 32);
        if constexpr (!kWsE4) d_v2.alloc((size_t)e2_rows_cap * 32);
    }
    int il0_cap = 0, il2_cap = 0, ilt_cap = 0;
    if (need_l0)   { d_row0.alloc((size_t)Np + 1); il0_cap = std::max(1024, (int)(Np * (wl.e0_pa * 2.5 + 24))); d_il0.alloc((size_t)il0_cap); }
    if (need_csr2) { d_row2.alloc((size_t)Np + 1); il2_cap = std::max(1024, (int)(Np * (wl.e2_pa * 2.5 + 24))); d_il2.alloc((size_t)il2_cap); }
    if (need_tail) { d_rowt.alloc((size_t)Np + 1); ilt_cap = std::max(1024, (int)(Np * (tmp2_stride + 24)));     d_ilt.alloc((size_t)ilt_cap); }

    size_t cb1 = 0, cb2 = 0, cb3 = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, cb1, d_bin_cnt.p, d_bin_off.p, n_bins + 1, st);
    cub::DeviceScan::ExclusiveSum(nullptr, cb2, d_tmp2_deg.p ? d_tmp2_deg.p : d_outer_deg.p, d_row0.p ? d_row0.p : d_outer_deg.p, Np + 1, st);
    cub::DeviceScan::ExclusiveSum(nullptr, cb3, d_wmax1.p, d_woff1.p, nw * nr1 + 1, st);
    size_t cub_bytes = std::max({cb1, cb2, cb3, (size_t)1024});
    d_cub_tmp.alloc(cub_bytes);

    int* h_flags = nullptr;
    CK(cudaMallocHost(&h_flags, 16 * sizeof(int)));

    const WsLaunchCtx saved_ctx = ctx;
    bool graph_dirty = true;
    auto bind_ctx = [&]() {
        ctx.W.pos_s = d_pos_s.p;
        ctx.W.sh    = d_sh.p;
        ctx.wo1     = d_wo1.p;
        ctx.W.eid1  = d_e1.p;
        if constexpr (!kWsE4) ctx.v1 = d_v1.p;
        if (share_l1_a3)       { ctx.wo2 = d_wo2.p; ctx.W.eid2 = d_e1.p; if constexpr (!kWsE4) ctx.v2 = d_v1.p; }
        else if (need_b2v_sep) { ctx.wo2 = d_wo2.p; ctx.W.eid2 = d_e2.p; if constexpr (!kWsE4) ctx.v2 = d_v2.p; }
        if (need_l0)   { ctx.row0 = d_row0.p; ctx.il0 = d_il0.p; }
        if (need_csr2) { ctx.b2p_row = d_row2.p; ctx.b2p_il = d_il2.p; ctx.b2r_near = b2r_band_split ? d_tmp2_live.p : nullptr; }
        else if (b2p_same_r0 || b2r_same_r0) { ctx.b2p_row = d_row0.p; ctx.b2p_il = d_il0.p; ctx.b2r_near = nullptr; }
        if (need_tail) { ctx.rowt = d_rowt.p; ctx.ilt = d_ilt.p; }
    };
    bind_ctx();

    int* const row_s2 = (slot2_kind == 2) ? d_row2.p : ((slot2_kind == 3) ? d_row0.p : nullptr);
    int* const row_s3 = (slot3_kind == 1) ? d_rowt.p : ((slot3_kind == 2) ? d_row0.p : nullptr);
    const int* const tot2_p = (slot2_kind == 1) ? (d_woff2.p + nw) : ((slot2_kind >= 2) ? (row_s2 + Np) : nullptr);
    const int* const tot3_p = (slot3_kind > 0)  ? (row_s3 + Np) : nullptr;
    auto get_s2_cap = [&]() -> int { return (slot2_kind == 1) ? e2_rows_cap : ((slot2_kind == 2) ? il2_cap : ((slot2_kind == 3) ? il0_cap : 0)); };
    auto get_s3_cap = [&]() -> int { return (slot3_kind == 1) ? ilt_cap : ((slot3_kind == 2) ? il0_cap : 0); };

    int last_e1_rows = 0, last_e2_rows = 0, last_il0 = 0, last_il2 = 0, last_ilt = 0;

    auto refresh_vecs = [&]() {
        if constexpr (!kWsE4) {
            k_md_refresh_vec<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, nr1, d_wo1.p, d_e1.p, d_pos_s.p, d_sh.p, d_v1.p);
            if (need_b2v_sep) k_md_refresh_vec<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, 1, d_wo2.p, d_e2.p, d_pos_s.p, d_sh.p, d_v2.p);
        }
    };

    // Pure-GPU (graph-capturable!) scan + pack tail shared by both host rebuilds and in-graph rebuilds
    auto emit_scan_and_pack_all = [&]() {
        k_md_warp_max<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, nr1, d_tmp1_deg.p, d_wmax1.p);
        size_t cb = cub_bytes;
        cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_wmax1.p, d_woff1.p, nw * nr1 + 1, st);
        k_md_pack_warp<<<(nw + 3) / 4, 128, 0, st>>>(nw, nr1, tmp1_stride, e1_rows_cap, d_si_p.p, d_woff1.p, d_tmp1_deg.p, d_tmp1_eid.p, d_wo1.p, d_e1.p);
        if (share_l1_a3) k_md_wo1_to_wo2<<<(nw + 255) / 256, 256, 0, st>>>(nw, nr1, d_wo1.p, d_wo2.p);

        if (slot2_kind == 1) {
            k_md_warp_max<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, 1, d_tmp2_deg.p, d_wmax2.p);
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_wmax2.p, d_woff2.p, nw + 1, st);
            k_md_pack_warp<<<(nw + 3) / 4, 128, 0, st>>>(nw, 1, tmp2_stride, e2_rows_cap, d_si_p.p, d_woff2.p, d_tmp2_deg.p, d_tmp2_eid.p, d_wo2.p, d_e2.p);
        } else if (slot2_kind == 2) {
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_tmp2_deg.p, d_row2.p, Np + 1, st);
            k_md_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, tmp2_stride, il2_cap, d_si_p.p, d_tmp2_deg.p, part_l2 ? d_tmp2_live.p : nullptr, d_tmp2_eid.p, d_row2.p, d_il2.p);
        } else if (slot2_kind == 3) {
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_tmp2_deg.p, d_row0.p, Np + 1, st);
            k_md_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, tmp2_stride, il0_cap, d_si_p.p, d_tmp2_deg.p, nullptr, d_tmp2_eid.p, d_row0.p, d_il0.p);
        }

        if (slot3_kind == 1) {
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_tmp3_deg.p, d_rowt.p, Np + 1, st);
            k_md_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, tmp3_stride, ilt_cap, d_si_p.p, d_tmp3_deg.p, nullptr, d_tmp3_eid.p, d_rowt.p, d_ilt.p);
        } else if (slot3_kind == 2) {
            cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_tmp3_deg.p, d_row0.p, Np + 1, st);
            k_md_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, tmp3_stride, il0_cap, d_si_p.p, d_tmp3_deg.p, nullptr, d_tmp3_eid.p, d_row0.p, d_il0.p);
        }
    };

    // Pure-GPU (graph-capturable!) L1-only rebuild emitter (V33b-MD: 32-lane 2x MLP + coalesced 128B smem flush!)
    auto emit_inner_l1_gpu = [&](float4* pos_cur) {
        const float r1_sq = (float)(r_l1_list * r_l1_list);
        d_ovf.zero(4, st);
        if (Np > N) d_tmp1_deg.zero((size_t)Np * nr1, st);
        if (!need_slot4_l0 && l1_src_kind == 1 && slot2_kind == 2) {
            launch_filter_to_tmp(nr1, true, part_l2, st, N, Sp > 0, r1_sq, tmp2_stride, tmp1_stride,
                                 d_bin_si.p, pos_cur, d_sh.p, d_tmp2_eid.p, d_tmp2_deg.p, part_l2 ? d_tmp2_live.p : nullptr,
                                 d_tmp1_eid.p, d_tmp1_deg.p, d_ref_l1.p, d_ovf.p + 1);
        } else if (!need_slot4_l0 && l1_src_kind == 2 && slot2_kind == 3) {
            launch_filter_to_tmp(nr1, true, false, st, N, Sp > 0, r1_sq, tmp2_stride, tmp1_stride,
                                 d_bin_si.p, pos_cur, d_sh.p, d_tmp2_eid.p, d_tmp2_deg.p, nullptr,
                                 d_tmp1_eid.p, d_tmp1_deg.p, d_ref_l1.p, d_ovf.p + 1);
        } else if (!need_slot4_l0 && ((l1_src_kind == 2 && slot3_kind == 2) || (l1_src_kind == 3 && slot3_kind == 1))) {
            launch_filter_to_tmp(nr1, true, false, st, N, Sp > 0, r1_sq, tmp3_stride, tmp1_stride,
                                 d_bin_si.p, pos_cur, d_sh.p, d_tmp3_eid.p, d_tmp3_deg.p, nullptr,
                                 d_tmp1_eid.p, d_tmp1_deg.p, d_ref_l1.p, d_ovf.p + 1);
        } else {
            launch_filter_to_tmp(nr1, false, false, st, N, Sp > 0, r1_sq, outer_stride, tmp1_stride,
                                 d_bin_si.p, pos_cur, d_sh.p, d_outer_eid.p, d_outer_deg.p, nullptr,
                                 d_tmp1_eid.p, d_tmp1_deg.p, d_ref_l1.p, d_ovf.p + 1);
        }
        k_md_warp_max<<<(nw * 32 + 255) / 256, 256, 0, st>>>(nw, nr1, d_tmp1_deg.p, d_wmax1.p);
        size_t cb = cub_bytes;
        cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_wmax1.p, d_woff1.p, nw * nr1 + 1, st);
        k_md_pack_warp<<<(nw + 3) / 4, 128, 0, st>>>(nw, nr1, tmp1_stride, e1_rows_cap, d_si_p.p, d_woff1.p, d_tmp1_deg.p, d_tmp1_eid.p, d_wo1.p, d_e1.p);
        if (share_l1_a3) k_md_wo1_to_wo2<<<(nw + 255) / 256, 256, 0, st>>>(nw, nr1, d_wo1.p, d_wo2.p);
    };

    // Pure-GPU (graph-capturable!) L2+L1 inner rebuild emitter (V33b-MD: 32-lane 2x MLP + coalesced 128B smem flush!)
    auto emit_inner_l2_gpu = [&](float4* pos_cur) {
        const float r1_sq = (float)(r_l1_list * r_l1_list);
        const float r2_sq = (float)(slot2_r * slot2_r), r2_c2 = (float)(r2_core * r2_core);
        const float r3_sq = (float)(slot3_r * slot3_r);
        d_ovf.zero(4, st);
        if (Np > N) {
            d_tmp1_deg.zero((size_t)Np * nr1, st);
            if (slot2_kind > 0) { d_tmp2_deg.zero((size_t)Np, st); if (part_l2) d_tmp2_live.zero((size_t)Np, st); }
            if (slot3_kind > 0) d_tmp3_deg.zero((size_t)Np, st);
        }
        launch_filter_multi(
            nr1, slot2_kind > 0, slot3_kind > 0, part_l2, st,
            N, Sp > 0, r1_sq, outer_stride, tmp1_stride, r2_sq, r2_c2, tmp2_stride, r3_sq, tmp3_stride,
            d_bin_si.p, pos_cur, d_sh.p, d_outer_eid.p, d_outer_deg.p,
            d_tmp1_eid.p, d_tmp1_deg.p,
            slot2_kind > 0 ? d_tmp2_eid.p : nullptr, slot2_kind > 0 ? d_tmp2_deg.p : nullptr, part_l2 ? d_tmp2_live.p : nullptr,
            slot3_kind > 0 ? d_tmp3_eid.p : nullptr, slot3_kind > 0 ? d_tmp3_deg.p : nullptr,
            d_ref_l2.p, d_ref_l1.p, d_ovf.p);
        emit_scan_and_pack_all();
    };

    // Pure-GPU (graph-capturable!) coalesced 2-pass outer+inner rebuild emitter (V33b-MD)
    auto emit_outer_gpu = [&](float4* pos_cur) {
        const float r_out2 = (float)(r_outer * r_outer);
        const float r1_sq  = (float)(r_l1_list * r_l1_list);
        const float r2_sq  = (float)(slot2_r * slot2_r), r2_c2 = (float)(r2_core * r2_core);
        const float r3_sq  = (float)(slot3_r * slot3_r);
        d_bin_cnt.zero((size_t)n_bins + 1, st);
        if (Np > N) d_outer_deg.zero((size_t)Np, st);
        d_ovf.zero(4, st);
        if (Np > N) {
            d_tmp1_deg.zero((size_t)Np * nr1, st);
            if (slot2_kind > 0) { d_tmp2_deg.zero((size_t)Np, st); if (part_l2) d_tmp2_live.zero((size_t)Np, st); }
            if (slot3_kind > 0) d_tmp3_deg.zero((size_t)Np, st);
        }
        k_md_wrap_and_bin<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, cell, nx, ny, nz, ctx.perm, ctx.zs,
            d_pxy.p, d_pzv.p, d_ref_out.p, d_ref_l2.p, d_ref_l1.p, pos_cur, d_atom_bin.p, d_bin_cnt.p);
        size_t cb = cub_bytes;
        cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_bin_cnt.p, d_bin_off.p, n_bins + 1, st);
        CK(cudaMemcpyAsync(d_bin_cur.p, d_bin_off.p, (size_t)n_bins * sizeof(int), cudaMemcpyDeviceToDevice, st));
        k_md_scatter_bins<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, d_atom_bin.p, pos_cur, d_bin_cur.p, d_bin_pos.p, d_bin_si.p, d_bin_b.p, d_si_p.p);
        launch_fill_outer(
            lanes_outer, use_bin_outer, st, N, n_bins, nx, ny, nz, n_st, r_out2, outer_stride,
            d_stencil.p, d_sh.p, d_bin_off.p, d_bin_pos.p, d_bin_b.p,
            d_outer_eid.p, d_outer_deg.p, d_ovf.p + 0);
        launch_filter_multi(
            nr1, slot2_kind > 0, slot3_kind > 0, part_l2, st,
            N, Sp > 0, r1_sq, outer_stride, tmp1_stride, r2_sq, r2_c2, tmp2_stride, r3_sq, tmp3_stride,
            d_bin_si.p, pos_cur, d_sh.p, d_outer_eid.p, d_outer_deg.p,
            d_tmp1_eid.p, d_tmp1_deg.p,
            slot2_kind > 0 ? d_tmp2_eid.p : nullptr, slot2_kind > 0 ? d_tmp2_deg.p : nullptr, part_l2 ? d_tmp2_live.p : nullptr,
            slot3_kind > 0 ? d_tmp3_eid.p : nullptr, slot3_kind > 0 ? d_tmp3_deg.p : nullptr,
            nullptr, nullptr, d_ovf.p);
        emit_scan_and_pack_all();
    };

    // Helper: 1-pass CSR rebuild for rare 4th slot (need_slot4_l0 only)
    auto rebuild_csr_list = [&](double r_cut, Buf<int>& d_row, Buf<uint32_t>& d_il, int& cap, int& out_edges) {
        const float r2 = (float)(r_cut * r_cut);
        while (true) {
            d_ovf.zero(4, st);
            if (Np > N) d_tmp2_deg.zero((size_t)Np, st);
            launch_filter_to_tmp(1, false, false, st, N, false, r2, outer_stride, tmp2_stride,
                                 d_bin_si.p, d_pos_s.p, d_sh.p, d_outer_eid.p, d_outer_deg.p, nullptr,
                                 d_tmp2_eid.p, d_tmp2_deg.p, nullptr, d_ovf.p + 2);
            size_t cb = cub_bytes;
            cub::DeviceScan::ExclusiveSum(d_cub_tmp.p, cb, d_tmp2_deg.p, d_row.p, Np + 1, st);
            CK(cudaMemcpyAsync(h_flags + 10, d_ovf.p + 2, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_flags + 11, d_row.p + Np, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (h_flags[10] > tmp2_stride) {
                tmp2_stride = (h_flags[10] + 31) & ~15;
                d_tmp2_eid.alloc((size_t)Np * tmp2_stride);
                graph_dirty = true;
                continue;
            }
            out_edges = h_flags[11];
            if (out_edges > cap) {
                cap = (int)(out_edges * 1.45) + 8192;
                d_il.alloc((size_t)cap);
                bind_ctx();
                graph_dirty = true;
            }
            k_md_pack_csr<<<(Np + 7) / 8, 128, 0, st>>>(Np, tmp2_stride, cap, d_si_p.p, d_tmp2_deg.p, nullptr, d_tmp2_eid.p, d_row.p, d_il.p);
            break;
        }
    };

    // Host-side rebuilds (used at step 0, in microbench, non-graph mode, and rare overflow recovery!)
    auto check_and_grow_all = [&](bool check_outer) -> bool {
        CK(cudaMemcpyAsync(h_flags + 10, d_ovf.p, 4 * sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_flags + 14, d_woff1.p + nw * nr1, sizeof(int), cudaMemcpyDeviceToHost, st));
        if (tot2_p) CK(cudaMemcpyAsync(h_flags + 15, tot2_p, sizeof(int), cudaMemcpyDeviceToHost, st));
        else h_flags[15] = 0;
        int h_tot3 = 0;
        if (tot3_p) CK(cudaMemcpyAsync(&h_tot3, tot3_p, sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        bool retry = false;
        if (check_outer && h_flags[10] > outer_stride) { outer_stride = (h_flags[10] + 47) & ~15; d_outer_eid.alloc((size_t)Np * outer_stride); retry = true; }
        if (h_flags[11] > tmp1_stride)                 { tmp1_stride  = (h_flags[11] + 23) & ~7;  d_tmp1_eid.alloc((size_t)Np * nr1 * tmp1_stride); retry = true; }
        if (slot2_kind > 0 && h_flags[12] > tmp2_stride) { tmp2_stride = (h_flags[12] + 31) & ~15; d_tmp2_eid.alloc((size_t)Np * tmp2_stride); retry = true; }
        if (slot3_kind > 0 && h_flags[13] > tmp3_stride) { tmp3_stride = (h_flags[13] + 31) & ~15; d_tmp3_eid.alloc((size_t)Np * tmp3_stride); retry = true; }

        last_e1_rows = h_flags[14];
        if (last_e1_rows > e1_rows_cap) {
            e1_rows_cap = (int)(last_e1_rows * 1.45) + 4096;
            d_e1.alloc((size_t)e1_rows_cap * 32);
            if constexpr (!kWsE4) d_v1.alloc((size_t)e1_rows_cap * 32);
            retry = true;
        }
        if (share_l1_a3) last_e2_rows = last_e1_rows;
        if (slot2_kind == 1) {
            last_e2_rows = h_flags[15];
            if (last_e2_rows > e2_rows_cap) {
                e2_rows_cap = (int)(last_e2_rows * 1.45) + 4096;
                d_e2.alloc((size_t)e2_rows_cap * 32);
                if constexpr (!kWsE4) d_v2.alloc((size_t)e2_rows_cap * 32);
                retry = true;
            }
        } else if (slot2_kind == 2) {
            last_il2 = h_flags[15];
            if (last_il2 > il2_cap) { il2_cap = (int)(last_il2 * 1.45) + 8192; d_il2.alloc((size_t)il2_cap); retry = true; }
        } else if (slot2_kind == 3) {
            last_il0 = h_flags[15];
            if (last_il0 > il0_cap) { il0_cap = (int)(last_il0 * 1.45) + 8192; d_il0.alloc((size_t)il0_cap); retry = true; }
        }
        if (slot3_kind == 1) {
            last_ilt = h_tot3;
            if (last_ilt > ilt_cap) { ilt_cap = (int)(last_ilt * 1.45) + 8192; d_ilt.alloc((size_t)ilt_cap); retry = true; }
        } else if (slot3_kind == 2) {
            last_il0 = h_tot3;
            if (last_il0 > il0_cap) { il0_cap = (int)(last_il0 * 1.45) + 8192; d_il0.alloc((size_t)il0_cap); retry = true; }
        }
        if (retry) { bind_ctx(); graph_dirty = true; }
        return retry;
    };

    auto do_outer_rebuild = [&]() {
        while (true) {
            emit_outer_gpu(d_pos_s.p);
            if (!check_and_grow_all(true)) break;
        }
        if (need_slot4_l0) rebuild_csr_list(r_l0_list, d_row0, d_il0, il0_cap, last_il0);
        bind_ctx();
    };

    auto do_inner_l2_rebuild = [&]() {
        while (true) {
            emit_inner_l2_gpu(d_pos_s.p);
            if (!check_and_grow_all(false)) break;
        }
        if (need_slot4_l0) rebuild_csr_list(r_l0_list, d_row0, d_il0, il0_cap, last_il0);
        bind_ctx();
    };

    auto do_inner_l1_rebuild = [&]() {
        while (true) {
            emit_inner_l1_gpu(d_pos_s.p);
            CK(cudaMemcpyAsync(h_flags + 11, d_ovf.p + 1, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_flags + 14, d_woff1.p + nw * nr1, sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            bool retry = false;
            if (h_flags[11] > tmp1_stride) { tmp1_stride = (h_flags[11] + 23) & ~7; d_tmp1_eid.alloc((size_t)Np * nr1 * tmp1_stride); retry = true; }
            last_e1_rows = h_flags[14];
            if (last_e1_rows > e1_rows_cap) {
                e1_rows_cap = (int)(last_e1_rows * 1.45) + 4096;
                d_e1.alloc((size_t)e1_rows_cap * 32);
                if constexpr (!kWsE4) d_v1.alloc((size_t)e1_rows_cap * 32);
                retry = true;
            }
            if (share_l1_a3) last_e2_rows = last_e1_rows;
            if (retry) { bind_ctx(); graph_dirty = true; continue; }
            break;
        }
    };

    // -------------------------------------------------------------------------
    // Step-0 exact parity check vs host build_ws_lists!
    // -------------------------------------------------------------------------
    do_outer_rebuild();
    refresh_vecs();
    run_k(false); run_zbl_red();
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    std::vector<float> Fs_gpu(3 * (size_t)Np);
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
    const bool use_gpu_reb = (gpu_reb_env != 0) && !need_slot4_l0;
    const int fv_env = std::getenv("LOUPT_WS_MD_FUSE_VERLET") ? std::atoi(std::getenv("LOUPT_WS_MD_FUSE_VERLET")) : 1;
    const bool fv_nol0 = (C0 == 0) && !ctx.l0dir && !ctx.l0quad && !ctx.l0vec && (Sp == 2 || Sp == 3);
    const bool fv_c0   = (fv_env >= 1) && (C0 > 0) && !ctx.sb.on && !ctx.l0vec && (C0 == 1 || C0 == 4) && (S == 2 || S == 3);
    const int u1_respa = std::getenv("LOUPT_WS_U1_RESPA") ? std::max(0, std::atoi(std::getenv("LOUPT_WS_U1_RESPA"))) : 0;
    const double dt_out = (u1_respa > 0) ? (u1_respa * dt) : dt;

    const bool use_fuse_verlet = (u1_respa == 0) && (fv_env != 0) && kWsE4 && use_gpu_reb &&
        (fv_nol0 || fv_c0) && ctx.fuse_eg;

    // Pair Water H2O molecules for U1-Water r-RESPA & verify FD force accuracy on molecule 0
    Buf<int3> d_mols;
    int Nm = 0, mol_sp_o = 1, mol_sp_h = 0;
    double inv_m_o = 1.0 / 15.9994, inv_m_h = 1.0 / 1.00794;
    if (u1_respa > 0) {
        std::vector<int> orig_to_si(N, -1);
        for (int si = 0; si < Np; ++si) if (wl.perm[si] >= 0) orig_to_si[wl.perm[si]] = si;
        int ncx = 1, ncy = 1, ncz = 1;
        for (int r = 0; r < 3; ++r) {
            double hinv_n = std::sqrt(cell.inv[r]*cell.inv[r] + cell.inv[3+r]*cell.inv[3+r] + cell.inv[6+r]*cell.inv[6+r]);
            int nc = std::max(1, std::min(48, (int)std::floor(1.0 / (std::max(1e-6, hinv_n) * 1.8))));
            if (r == 0) ncx = nc; else if (r == 1) ncy = nc; else ncz = nc;
        }
        auto wrap_bin = [&](double x, double y, double z, int& bx, int& by, int& bz) {
            double fx = x*cell.inv[0] + y*cell.inv[3] + z*cell.inv[6]; fx -= std::floor(fx);
            double fy = x*cell.inv[1] + y*cell.inv[4] + z*cell.inv[7]; fy -= std::floor(fy);
            double fz = x*cell.inv[2] + y*cell.inv[5] + z*cell.inv[8]; fz -= std::floor(fz);
            bx = std::min(ncx - 1, std::max(0, (int)(fx * ncx)));
            by = std::min(ncy - 1, std::max(0, (int)(fy * ncy)));
            bz = std::min(ncz - 1, std::max(0, (int)(fz * ncz)));
        };
        std::vector<std::vector<int>> h_bins((size_t)ncx * ncy * ncz);
        for (int hj = 0; hj < N; ++hj) {
            if (Z_atom[hj] != 1) continue;
            int bx, by, bz;
            wrap_bin(pos_init[3*(size_t)hj+0], pos_init[3*(size_t)hj+1], pos_init[3*(size_t)hj+2], bx, by, bz);
            h_bins[((size_t)bx * ncy + by) * ncz + bz].push_back(hj);
        }
        std::vector<int3> h_mols;
        h_mols.reserve(N / 3);
        for (int oi = 0; oi < N; ++oi) {
            if (Z_atom[oi] != 8) continue;
            const double ox = pos_init[3*(size_t)oi+0], oy = pos_init[3*(size_t)oi+1], oz = pos_init[3*(size_t)oi+2];
            int obx, oby, obz;
            wrap_bin(ox, oy, oz, obx, oby, obz);
            int best1 = -1, best2 = -1; double r1 = 1e9, r2 = 1e9;
            for (int dx_b = -1; dx_b <= 1; ++dx_b) {
                int bx = (obx + dx_b + ncx) % ncx;
                for (int dy_b = -1; dy_b <= 1; ++dy_b) {
                    int by = (oby + dy_b + ncy) % ncy;
                    for (int dz_b = -1; dz_b <= 1; ++dz_b) {
                        int bz = (obz + dz_b + ncz) % ncz;
                        for (int hj : h_bins[((size_t)bx * ncy + by) * ncz + bz]) {
                            double rx = pos_init[3*(size_t)hj+0]-ox, ry = pos_init[3*(size_t)hj+1]-oy, rz = pos_init[3*(size_t)hj+2]-oz;
                            double f0 = rx*cell.inv[0]+ry*cell.inv[3]+rz*cell.inv[6]; f0 -= std::nearbyint(f0);
                            double f1 = rx*cell.inv[1]+ry*cell.inv[4]+rz*cell.inv[7]; f1 -= std::nearbyint(f1);
                            double f2 = rx*cell.inv[2]+ry*cell.inv[5]+rz*cell.inv[8]; f2 -= std::nearbyint(f2);
                            double dx = f0*cell.c[0]+f1*cell.c[3]+f2*cell.c[6];
                            double dy = f0*cell.c[1]+f1*cell.c[4]+f2*cell.c[7];
                            double dz = f0*cell.c[2]+f1*cell.c[5]+f2*cell.c[8];
                            double d2 = dx*dx + dy*dy + dz*dz;
                            if (d2 < r1) { r2 = r1; best2 = best1; r1 = d2; best1 = hj; }
                            else if (d2 < r2) { r2 = d2; best2 = hj; }
                        }
                    }
                }
            }
            if (best1 < 0 || best2 < 0 || r2 > 1.35 * 1.35) {
                std::fprintf(stderr, "ws_md u1_respa: failed to pair O=%d (r2=%.4f)\n", oi, std::sqrt(r2));
                std::exit(1);
            }
            int sio = orig_to_si[oi], sih1 = orig_to_si[best1], sih2 = orig_to_si[best2];
            mol_sp_o = wl.z_sort[sio]; mol_sp_h = wl.z_sort[sih1];
            inv_m_o = mass_sp.inv_m[mol_sp_o]; inv_m_h = mass_sp.inv_m[mol_sp_h];
            h_mols.push_back(make_int3(sio, sih1, sih2));
        }
        Nm = (int)h_mols.size();
        d_mols.up(h_mols);
        // Host FP64 FD check on molecule 0
        int3 m0 = h_mols[0];
        double e0, fo[3], fh1[3], fh2[3];
        u1_mol_ef(h_px[m0.x], h_py[m0.x], h_pz[m0.x], h_px[m0.y], h_py[m0.y], h_pz[m0.y], h_px[m0.z], h_py[m0.z], h_pz[m0.z],
                  cell, e0, fo[0], fo[1], fo[2], fh1[0], fh1[1], fh1[2], fh2[0], fh2[1], fh2[2]);
        const double hh = 1e-6; double max_fd_err = 0.0;
        for (int c = 0; c < 3; ++c) {
            double ep, em, d[9] = {};
            double ho[3]={h_px[m0.x],h_py[m0.x],h_pz[m0.x]}, hh1[3]={h_px[m0.y],h_py[m0.y],h_pz[m0.y]}, hh2[3]={h_px[m0.z],h_py[m0.z],h_pz[m0.z]};
            hh1[c] += hh; u1_mol_ef(ho[0],ho[1],ho[2], hh1[0],hh1[1],hh1[2], hh2[0],hh2[1],hh2[2], cell, ep, d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8]);
            hh1[c] -= 2*hh; u1_mol_ef(ho[0],ho[1],ho[2], hh1[0],hh1[1],hh1[2], hh2[0],hh2[1],hh2[2], cell, em, d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8]);
            max_fd_err = std::max(max_fd_err, std::fabs(fh1[c] + (ep - em) / (2.0 * hh)));
        }
        std::printf("ws_md u1_respa: Nm=%d k_sub=%d dt_in=%.3f dt_out=%.3f | FD max|an-fd|=%.3e\n",
                    Nm, u1_respa, dt, dt_out, max_fd_err);
        if (!(max_fd_err < 1e-8)) std::exit(2);
    }
    std::printf("ws_md init: N=%d bins=%dx%dx%d (n_st=%d lanes=%d ortho=%d) r_out=%.2f r_l2=%.2f r_l1=%.2f (gr=%d greb=%d fv=%d sh12=%d l1src=%d) | step0 parity: rms %.4f meV/A max %.3e eV/A\n",
                N, nx, ny, nz, n_st, lanes_outer, is_ortho ? 1 : 0, r_outer, r_l2_list, r_l1_list, use_graph, use_gpu_reb ? 1 : 0, use_fuse_verlet ? 1 : 0, share_l1_a3 ? 1 : 0, l1_src_kind, rms_df_mev, max_df);

    const double e1_live_pa = (double)last_e1_rows * 32.0 / N;
    const double e2_live_pa = need_csr2 ? ((double)last_il2 / N) : (need_b2v ? ((double)last_e2_rows * 32.0 / N) : ((double)last_il0 / N));
    const double l1_skin_ratio = (wl.e1_pa > 0.0) ? (e1_live_pa / (wl.e1_pa * wl.pad1)) : 1.0;

    // -------------------------------------------------------------------------
    // Component microbenchmarks (cleanly separated from main whole-MD loop!)
    // -------------------------------------------------------------------------
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    const double ns_per_atom = 1e6 / (double)N;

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

    std::vector<double> t_oreb, t_l2reb, t_l1reb;
    for (int k = 0; k < 5; ++k) {
        CK(cudaEventRecord(ev0, st));
        emit_outer_gpu(d_pos_s.p);
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_oreb.push_back((double)ms * ns_per_atom);
    }
    if (check_l2) {
        for (int k = 0; k < 5; ++k) {
            CK(cudaEventRecord(ev0, st));
            emit_inner_l2_gpu(d_pos_s.p);
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_l2reb.push_back((double)ms * ns_per_atom);
        }
    }
    if (check_l1) {
        for (int k = 0; k < 5; ++k) {
            CK(cudaEventRecord(ev0, st));
            emit_inner_l1_gpu(d_pos_s.p);
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            t_l1reb.push_back((double)ms * ns_per_atom);
        }
    }
    std::sort(t_oreb.begin(), t_oreb.end());
    const double outer_reb_ns = t_oreb[t_oreb.size() / 2];
    double inner_l2_ns = 0.0, inner_l1_ns = 0.0;
    if (!t_l2reb.empty()) { std::sort(t_l2reb.begin(), t_l2reb.end()); inner_l2_ns = t_l2reb[t_l2reb.size() / 2]; }
    if (!t_l1reb.empty()) { std::sort(t_l1reb.begin(), t_l1reb.end()); inner_l1_ns = t_l1reb[t_l1reb.size() / 2]; }

    std::vector<double> t_integ;
    const double s_out_h = std::max(0.0, 0.5 * skin_out - 1e-4);
    const double s_l2_h  = std::max(0.0, 0.5 * skin_l2  - 1e-4);
    const double s_l1_h  = std::max(0.0, 0.5 * skin_l1  - 1e-4);
    const float thresh_out2 = (float)(s_out_h * s_out_h);
    const float thresh_l2_2 = (float)(s_l2_h  * s_l2_h);
    const float thresh_l1_2 = (float)(s_l1_h  * s_l1_h);
    for (int k = 0; k < 30; ++k) {
        d_flags.zero(3, st);
        CK(cudaEventRecord(ev0, st));
        k_md_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
            Np, S, 0.0, thresh_out2, thresh_l2_2, thresh_l1_2, check_l2, check_l1,
            mass_sp, ctx.Fs, d_pxy.p, d_pzv.p, d_vyz.p,
            d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
        CK(cudaEventRecord(ev1, st));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_integ.push_back((double)ms * ns_per_atom);
    }
    std::sort(t_integ.begin(), t_integ.end());
    const double integ_ns = t_integ[t_integ.size() / 2];

    // -------------------------------------------------------------------------
    // Exact FP64 Total Energy Check (runs only twice: start & end of NVE segment)
    // -------------------------------------------------------------------------
    auto eval_etot = [&](double& epot, double& ekin, double& temp) {
        const bool saved_feg = ctx.fuse_eg;
        ctx.fuse_eg = false;
        refresh_vecs();
        run_k(false);
        run_zbl_red();
        d_epot64.zero(1, st);
        k_md_epot64<<<128, 256, 0, st>>>(Np, ctx.has_sw, ctx.tail_on, ctx.perm, ctx.zs,
                                         ctx.sws, ctx.Eml, ctx.ezs, ctx.e0z, ctx.et, d_epot64.p);
        if (u1_respa > 0) k_md_u1_epot64<<<128, 256, 0, st>>>(Nm, cell, d_mols.p, d_pxy.p, d_pzv.p, d_epot64.p);
        ctx.fuse_eg = saved_feg;

        k_md_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, S, +0.5 * dt_out, mass_sp, ctx.perm, ctx.zs, ctx.Fs, d_pzv.p, d_vyz.p);
        d_ekin.zero(1, st);
        k_md_ekin<<<128, 256, 0, st>>>(Np, S, mass_sp, ctx.perm, ctx.zs, d_pzv.p, d_vyz.p, d_ekin.p);
        CK(cudaMemcpyAsync(&epot, d_epot64.p, sizeof(double), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&ekin, d_ekin.p, sizeof(double), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        temp = 2.0 * ekin / (3.0 * N * kMdKb);
        k_md_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, S, -0.5 * dt_out, mass_sp, ctx.perm, ctx.zs, ctx.Fs, d_pzv.p, d_vyz.p);
    };

    // -------------------------------------------------------------------------
    // V21-MD2: Zero-Overhead Single-Branch GPU-Resident Conditional Graph!
    // Normal step hot path: k_md_verlet_step_cond -> IF(h_reb)[skipped!] -> IF(h_force)[default=1] -> force_g!
    // ZERO k_md_cond_pre, ZERO k_md_cond_post, ZERO outer/l2/l1 IF nodes on normal steps!
    // -------------------------------------------------------------------------
#if CUDART_VERSION >= 12040
    cudaGraph_t md_graph = nullptr;
    cudaGraphExec_t md_exec = nullptr;
    auto destroy_md_graph = [&]() {
        if (md_exec)  { cudaGraphExecDestroy(md_exec); md_exec = nullptr; }
        if (md_graph) { cudaGraphDestroy(md_graph);    md_graph = nullptr; }
    };
    auto add_cond_node = [](cudaGraph_t parent, const std::vector<cudaGraphNode_t>& deps,
                            cudaGraphConditionalHandle h, cudaGraphConditionalNodeType type,
                            cudaGraph_t& out_child) -> cudaGraphNode_t {
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h;
        p.conditional.type   = type;
        p.conditional.size   = 1;
        cudaGraphNode_t nd = nullptr;
#if CUDART_VERSION >= 13000
        CK(cudaGraphAddNode(&nd, parent, deps.empty() ? nullptr : deps.data(), nullptr, deps.size(), &p));
#else
        CK(cudaGraphAddNode(&nd, parent, deps.empty() ? nullptr : deps.data(), deps.size(), &p));
#endif
        out_child = p.conditional.phGraph_out[0];
        return nd;
    };
    auto get_leaves = [](cudaGraph_t g) -> std::vector<cudaGraphNode_t> {
        size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn));
        std::vector<cudaGraphNode_t> nodes(nn), leaves;
        CK(cudaGraphGetNodes(g, nodes.data(), &nn));
        for (auto nd : nodes) {
            size_t nout = 0;
#if CUDART_VERSION >= 13000
            CK(cudaGraphNodeGetDependentNodes(nd, nullptr, nullptr, &nout));
#else
            CK(cudaGraphNodeGetDependentNodes(nd, nullptr, &nout));
#endif
            if (nout == 0) leaves.push_back(nd);
        }
        return leaves;
    };
    auto build_md_graph = [&]() {
        destroy_md_graph();
        CK(cudaGraphCreate(&md_graph, 0));
        cudaGraph_t cap_out = nullptr;
        auto add_reb_branch = [&](cudaGraph_t parent_g, const std::vector<cudaGraphNode_t>& deps,
                                  cudaGraphConditionalHandle h_reb, cudaGraphConditionalHandle h_out,
                                  cudaGraphConditionalHandle h_l2, cudaGraphConditionalHandle h_l1,
                                  float4* pos_cur, int ovf_mode,
                                  cudaGraphConditionalHandle h_aux, cudaGraphConditionalHandle h_while) -> cudaGraphNode_t {
            cudaGraph_t g_reb = nullptr;
            cudaGraphNode_t reb_nd = add_cond_node(parent_g, deps, h_reb, cudaGraphCondTypeIf, g_reb);
            CK(cudaStreamBeginCaptureToGraph(st, g_reb, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            k_md_reb_dispatch<<<1, 1, 0, st>>>(check_l2, check_l1, d_flags.p, h_out, h_l2, h_l1);
            CK(cudaStreamEndCapture(st, &cap_out));

            auto disp_leaves = get_leaves(g_reb);
            {
                cudaGraph_t g_out = nullptr;
                add_cond_node(g_reb, disp_leaves, h_out, cudaGraphCondTypeIf, g_out);
                CK(cudaStreamBeginCaptureToGraph(st, g_out, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                emit_outer_gpu(pos_cur);
                k_md_check_ovf<<<1, 1, 0, st>>>(1, outer_stride, tmp1_stride, tmp2_stride, tmp3_stride,
                                                e1_rows_cap, get_s2_cap(), get_s3_cap(),
                                                d_ovf.p, d_woff1.p + nw * nr1, tot2_p, tot3_p,
                                                d_flags.p, ovf_mode, h_aux, h_while);
                CK(cudaStreamEndCapture(st, &cap_out));
            }
            if (check_l2) {
                cudaGraph_t g_l2 = nullptr;
                add_cond_node(g_reb, disp_leaves, h_l2, cudaGraphCondTypeIf, g_l2);
                CK(cudaStreamBeginCaptureToGraph(st, g_l2, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                emit_inner_l2_gpu(pos_cur);
                k_md_check_ovf<<<1, 1, 0, st>>>(2, outer_stride, tmp1_stride, tmp2_stride, tmp3_stride,
                                                e1_rows_cap, get_s2_cap(), get_s3_cap(),
                                                d_ovf.p, d_woff1.p + nw * nr1, tot2_p, tot3_p,
                                                d_flags.p, ovf_mode, h_aux, h_while);
                CK(cudaStreamEndCapture(st, &cap_out));
            }
            if (check_l1) {
                cudaGraph_t g_l1 = nullptr;
                add_cond_node(g_reb, disp_leaves, h_l1, cudaGraphCondTypeIf, g_l1);
                CK(cudaStreamBeginCaptureToGraph(st, g_l1, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                emit_inner_l1_gpu(pos_cur);
                k_md_check_ovf<<<1, 1, 0, st>>>(3, outer_stride, tmp1_stride, tmp2_stride, tmp3_stride,
                                                e1_rows_cap, 0, 0,
                                                d_ovf.p, d_woff1.p + nw * nr1, nullptr, nullptr,
                                                d_flags.p, ovf_mode, h_aux, h_while);
                CK(cudaStreamEndCapture(st, &cap_out));
            }
            return reb_nd;
        };

        if (use_fuse_verlet) {
            // V25-MD2b: 2-Step Double-Buffered Fused Force+Verlet Graph (0 Verlet launches, 0 Fs write, 2x fewer WHILE!)
            cudaGraphConditionalHandle h_while = 0, h_stepb = 0;
            cudaGraphConditionalHandle h_reb_a = 0, h_out_a = 0, h_l2_a = 0, h_l1_a = 0;
            cudaGraphConditionalHandle h_reb_b = 0, h_out_b = 0, h_l2_b = 0, h_l1_b = 0;
            CK(cudaGraphConditionalHandleCreate(&h_while, md_graph, 1u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_stepb, md_graph, 0u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_reb_a, md_graph, 0u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_out_a, md_graph, 0u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_reb_b, md_graph, 0u, cudaGraphCondAssignDefault));
            CK(cudaGraphConditionalHandleCreate(&h_out_b, md_graph, 0u, cudaGraphCondAssignDefault));
            if (check_l2) {
                CK(cudaGraphConditionalHandleCreate(&h_l2_a, md_graph, 0u, cudaGraphCondAssignDefault));
                CK(cudaGraphConditionalHandleCreate(&h_l2_b, md_graph, 0u, cudaGraphCondAssignDefault));
            }
            if (check_l1) {
                CK(cudaGraphConditionalHandleCreate(&h_l1_a, md_graph, 0u, cudaGraphCondAssignDefault));
                CK(cudaGraphConditionalHandleCreate(&h_l1_b, md_graph, 0u, cudaGraphCondAssignDefault));
            }

            cudaGraph_t body_g = nullptr;
            add_cond_node(md_graph, {}, h_while, cudaGraphCondTypeWhile, body_g);

            WsMdFuse md_base{};
            md_base.on = true;
            md_base.check_l2 = check_l2;
            md_base.check_l1 = check_l1;
            md_base.S = S;
            md_base.dt = dt;
            for (int k = 0; k < 4; ++k) md_base.inv_m[k] = mass_sp.inv_m[k];
            md_base.thresh_out2 = thresh_out2;
            md_base.thresh_l2_2 = thresh_l2_2;
            md_base.thresh_l1_2 = thresh_l1_2;
            md_base.pxy64 = d_pxy.p;
            md_base.pzv64 = d_pzv.p;
            md_base.vyz64 = d_vyz.p;
            md_base.ref_out = d_ref_out.p;
            md_base.ref_l2 = d_ref_l2.p;
            md_base.ref_l1 = d_ref_l1.p;
            md_base.flags = d_flags.p;
            md_base.h_while = h_while;

            // Step A: read pos0 -> write pos1 + IF(h_reb_a) on pos1
            ctx.W.pos_s = d_pos_s.p;
            ctx.md = md_base;
            ctx.md.is_step_a = true;
            ctx.md.pos_out = d_pos_s2.p;
            ctx.md.h_reb = h_reb_a;
            ctx.md.h_next = h_stepb;
            CK(cudaStreamBeginCaptureToGraph(st, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            run_k(false);
            CK(cudaStreamEndCapture(st, &cap_out));
            auto a_leaves = get_leaves(body_g);
            cudaGraphNode_t reb_a_nd = add_reb_branch(body_g, a_leaves, h_reb_a, h_out_a, h_l2_a, h_l1_a,
                                                      d_pos_s2.p, 2, h_stepb, h_while);

            // Step B (inside IF(h_stepb)): read pos1 -> write pos0 + IF(h_reb_b) on pos0
            cudaGraph_t stepb_g = nullptr;
            add_cond_node(body_g, {reb_a_nd}, h_stepb, cudaGraphCondTypeIf, stepb_g);
            ctx.W.pos_s = d_pos_s2.p;
            ctx.md = md_base;
            ctx.md.is_step_a = false;
            ctx.md.pos_out = d_pos_s.p;
            ctx.md.h_reb = h_reb_b;
            ctx.md.h_next = 0;
            CK(cudaStreamBeginCaptureToGraph(st, stepb_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            run_k(false);
            CK(cudaStreamEndCapture(st, &cap_out));
            auto b_leaves = get_leaves(stepb_g);
            add_reb_branch(stepb_g, b_leaves, h_reb_b, h_out_b, h_l2_b, h_l1_b,
                           d_pos_s.p, 0, h_stepb, h_while);

            ctx.W.pos_s = d_pos_s.p;
            ctx.md.on = false;
        } else {
            const bool skip_hforce = use_gpu_reb && (!std::getenv("LOUPT_WS_MD_NO_HFORCE") || std::atoi(std::getenv("LOUPT_WS_MD_NO_HFORCE")) != 0);
            cudaGraphConditionalHandle h_while = 0, h_force = 0, h_reb = 0, h_outer = 0, h_l2 = 0, h_l1 = 0;
            CK(cudaGraphConditionalHandleCreate(&h_while, md_graph, 1u, cudaGraphCondAssignDefault));
            if (!skip_hforce) CK(cudaGraphConditionalHandleCreate(&h_force, md_graph, 1u, cudaGraphCondAssignDefault));
            if (use_gpu_reb) {
                CK(cudaGraphConditionalHandleCreate(&h_reb,   md_graph, 0u, cudaGraphCondAssignDefault));
                CK(cudaGraphConditionalHandleCreate(&h_outer, md_graph, 0u, cudaGraphCondAssignDefault));
                if (check_l2) CK(cudaGraphConditionalHandleCreate(&h_l2, md_graph, 0u, cudaGraphCondAssignDefault));
                if (check_l1) CK(cudaGraphConditionalHandleCreate(&h_l1, md_graph, 0u, cudaGraphCondAssignDefault));
            }

            cudaGraph_t body_g = nullptr;
            add_cond_node(md_graph, {}, h_while, cudaGraphCondTypeWhile, body_g);

            // Stage 1: Fused Verlet (or U1-Water r-RESPA) + disp check + last-block conditional gate (ZERO extra launch!)
            CK(cudaStreamBeginCaptureToGraph(st, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
            if (u1_respa > 0) {
                k_md_u1_respa_step_cond<<<(Nm + 255) / 256, 256, 0, st>>>(
                    Nm, u1_respa, dt, dt_out, thresh_out2, thresh_l2_2, thresh_l1_2, check_l2, check_l1, use_gpu_reb,
                    inv_m_o, inv_m_h, cell, d_mols.p, ctx.Fs, d_pxy.p, d_pzv.p, d_vyz.p,
                    d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p, h_reb, h_force, h_while);
            } else {
                k_md_verlet_step_cond<<<(Np + 255) / 256, 256, 0, st>>>(
                    Np, S, dt, thresh_out2, thresh_l2_2, thresh_l1_2, check_l2, check_l1, use_gpu_reb,
                    mass_sp, ctx.Fs, d_pxy.p, d_pzv.p, d_vyz.p,
                    d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p, h_reb, h_force, h_while);
            }
            CK(cudaStreamEndCapture(st, &cap_out));

            auto stage1_leaves = get_leaves(body_g);
            std::vector<cudaGraphNode_t> force_deps = stage1_leaves;

            // Stage 2: Single IF(h_reb) on hot path (only entered on actual rebuild steps!)
            if (use_gpu_reb) {
                cudaGraphNode_t reb_nd = add_reb_branch(body_g, stage1_leaves, h_reb, h_outer, h_l2, h_l1,
                                                        d_pos_s.p, skip_hforce ? 0 : 1, h_force, h_while);
                force_deps = {reb_nd};
            }

            // Stage 3: Force evaluation (V25-MD2a: direct wiring without IF(h_force) by default when use_gpu_reb!)
            if (skip_hforce) {
                CK(cudaStreamBeginCaptureToGraph(st, body_g, force_deps.data(), nullptr, force_deps.size(), cudaStreamCaptureModeThreadLocal));
                refresh_vecs();
                run_k(false);
                run_zbl_red();
                CK(cudaStreamEndCapture(st, &cap_out));
            } else {
                cudaGraph_t force_g = nullptr;
                add_cond_node(body_g, force_deps, h_force, cudaGraphCondTypeIf, force_g);
                CK(cudaStreamBeginCaptureToGraph(st, force_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                refresh_vecs();
                run_k(false);
                run_zbl_red();
                CK(cudaStreamEndCapture(st, &cap_out));
            }
        }

        CK(cudaGraphInstantiate(&md_exec, md_graph, 0));
        CK(cudaGraphUpload(md_exec, st));
        CK(cudaStreamSynchronize(st));
        graph_dirty = false;
    };
#endif

    // Helper: execute `n_run` NVE steps (100% GPU-resident conditional graph or stream fallback)
    auto run_nve_steps = [&](int n_run, int& cnt_outer, int& cnt_l2, int& cnt_l1) {
        if (n_run <= 0) return;
#if CUDART_VERSION >= 12040
        if (use_graph && use_fuse_verlet && n_run >= 2) {
            // Step 0 initial Verlet: r(0), v(-dt/2), F(0) -> r(1), v(+dt/2) in d_pos_s
            d_flags.zero(12, st);
            k_md_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
                Np, S, dt, thresh_out2, thresh_l2_2, thresh_l1_2, check_l2, check_l1,
                mass_sp, ctx.Fs, d_pxy.p, d_pzv.p, d_vyz.p,
                d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
            CK(cudaMemcpyAsync(h_flags, d_flags.p, 3 * sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (h_flags[0])                   { do_outer_rebuild(); ++cnt_outer; }
            else if (check_l2 && h_flags[1])  { do_inner_l2_rebuild(); ++cnt_l2; }
            else if (check_l1 && h_flags[2])  { do_inner_l1_rebuild(); ++cnt_l1; }

            const int n_fused = n_run - 1;
            for (int k = 0; k < 12; ++k) h_flags[k] = 0;
            h_flags[4] = n_fused;
            CK(cudaMemcpyAsync(d_flags.p, h_flags, 12 * sizeof(int), cudaMemcpyHostToDevice, st));
            if (graph_dirty) build_md_graph();
            while (true) {
                CK(cudaGraphLaunch(md_exec, st));
                CK(cudaMemcpyAsync(h_flags, d_flags.p, 12 * sizeof(int), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (h_flags[5] != 0) {
                    if (h_flags[11] != 0) {
                        CK(cudaMemcpyAsync(d_pos_s.p, d_pos_s2.p, (size_t)Np * sizeof(float4), cudaMemcpyDeviceToDevice, st));
                    }
                    const int kind = h_flags[9];
                    if (kind == 1 || h_flags[0])                   { do_outer_rebuild(); ++cnt_outer; }
                    else if (kind == 2 || (check_l2 && h_flags[1])) { do_inner_l2_rebuild(); ++cnt_l2; }
                    else if (kind == 3 || (check_l1 && h_flags[2])) { do_inner_l1_rebuild(); ++cnt_l1; }
                    h_flags[0] = 0; h_flags[1] = 0; h_flags[2] = 0; h_flags[5] = 0; h_flags[10] = 0; h_flags[11] = 0;
                    h_flags[3] += 1;
                    CK(cudaMemcpyAsync(d_flags.p, h_flags, 12 * sizeof(int), cudaMemcpyHostToDevice, st));
                    if (graph_dirty) build_md_graph();
                }
                if (h_flags[3] >= n_fused) break;
            }
            cnt_outer += h_flags[6];
            cnt_l2    += h_flags[7];
            cnt_l1    += h_flags[8];
            if (h_flags[11] != 0) {
                CK(cudaMemcpyAsync(d_pos_s.p, d_pos_s2.p, (size_t)Np * sizeof(float4), cudaMemcpyDeviceToDevice, st));
            }
            ctx.W.pos_s = d_pos_s.p;
            ctx.md.on = false;
            refresh_vecs();
            run_k(false);
            run_zbl_red();
            return;
        }
        if (use_graph) {
            for (int k = 0; k < 12; ++k) h_flags[k] = 0;
            h_flags[4] = n_run;
            CK(cudaMemcpyAsync(d_flags.p, h_flags, 12 * sizeof(int), cudaMemcpyHostToDevice, st));
            if (graph_dirty) build_md_graph();
            while (true) {
                CK(cudaGraphLaunch(md_exec, st));
                CK(cudaMemcpyAsync(h_flags, d_flags.p, 12 * sizeof(int), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (h_flags[5] != 0) {
                    // Rare capacity overflow (or host-fallback rebuild): grow buffers on host & finish this step
                    const int kind = h_flags[9];
                    if (kind == 1 || h_flags[0]) {
                        do_outer_rebuild();
                        ++cnt_outer;
                    } else if (kind == 2 || (check_l2 && h_flags[1])) {
                        do_inner_l2_rebuild();
                        ++cnt_l2;
                    } else if (kind == 3 || (check_l1 && h_flags[2])) {
                        do_inner_l1_rebuild();
                        ++cnt_l1;
                    }
                    h_flags[0] = 0; h_flags[1] = 0; h_flags[2] = 0; h_flags[5] = 0; h_flags[10] = 0;
                    h_flags[3] += 1;  // complete this step
                    CK(cudaMemcpyAsync(d_flags.p, h_flags, 12 * sizeof(int), cudaMemcpyHostToDevice, st));
                    refresh_vecs();
                    run_k(false);
                    run_zbl_red();
                    if (graph_dirty) build_md_graph();
                }
                if (h_flags[3] >= n_run) break;
            }
            cnt_outer += h_flags[6];
            cnt_l2    += h_flags[7];
            cnt_l1    += h_flags[8];
            return;
        }
#endif
        d_flags.zero(3, st);
        for (int s = 0; s < n_run; ++s) {
            if (u1_respa > 0) {
                k_md_u1_respa_step<<<(Nm + 255) / 256, 256, 0, st>>>(
                    Nm, u1_respa, dt, dt_out, thresh_out2, thresh_l2_2, thresh_l1_2, check_l2, check_l1,
                    inv_m_o, inv_m_h, cell, d_mols.p, ctx.Fs, d_pxy.p, d_pzv.p, d_vyz.p,
                    d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
            } else {
                k_md_verlet_step<<<(Np + 255) / 256, 256, 0, st>>>(
                    Np, S, dt, thresh_out2, thresh_l2_2, thresh_l1_2, check_l2, check_l1,
                    mass_sp, ctx.Fs, d_pxy.p, d_pzv.p, d_vyz.p,
                    d_ref_out.p, d_ref_l2.p, d_ref_l1.p, d_pos_s.p, d_flags.p);
            }
            CK(cudaMemcpyAsync(h_flags, d_flags.p, 3 * sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (h_flags[0]) {
                do_outer_rebuild();
                d_flags.zero(3, st);
                ++cnt_outer;
            } else if (check_l2 && h_flags[1]) {
                do_inner_l2_rebuild();
                d_flags.zero(3, st);
                ++cnt_l2;
            } else if (check_l1 && h_flags[2]) {
                do_inner_l1_rebuild();
                d_flags.zero(3, st);
                ++cnt_l1;
            }
            refresh_vecs();
            run_k(false);
            run_zbl_red();
        }
    };

    // Start leapfrog / r-RESPA: pull v(0) back to v(-dt_out/2)
    k_md_half_kick<<<(Np + 255) / 256, 256, 0, st>>>(Np, S, -0.5 * dt_out, mass_sp, ctx.perm, ctx.zs, ctx.Fs, d_pzv.p, d_vyz.p);

    int warm_o = 0, warm_l2 = 0, warm_l1 = 0;
    run_nve_steps(nwarm, warm_o, warm_l2, warm_l1);
    CK(cudaStreamSynchronize(st));

    double epot0 = 0.0, ekin_s = 0.0, T_start = 0.0;
    eval_etot(epot0, ekin_s, T_start);
    const double etot0 = epot0 + ekin_s;

    int n_outer = 0, n_l2 = 0, n_l1 = 0;
    CK(cudaStreamSynchronize(st));
    const auto wall0 = Clock::now();
    run_nve_steps(nsteps, n_outer, n_l2, n_l1);
    CK(cudaStreamSynchronize(st));
    const double wall_s = secs(wall0);
    const double whole_md_ns = wall_s * 1e9 / ((double)N * nsteps);

    double epot1 = 0.0, ekin_e = 0.0, T_end = 0.0;
    eval_etot(epot1, ekin_e, T_end);
    const double etot1 = epot1 + ekin_e;
    const double dE_mev_pa = 1000.0 * (etot1 - etot0) / N;

    const double out_int = n_outer > 0 ? ((double)nsteps / n_outer) : (double)nsteps;
    const double l2_int  = n_l2 > 0    ? ((double)nsteps / n_l2)    : (double)nsteps;
    const double l1_int  = n_l1 > 0    ? ((double)nsteps / n_l1)    : (double)nsteps;
    const double reb_amort_ns = (n_outer * outer_reb_ns + n_l2 * inner_l2_ns + n_l1 * inner_l1_ns) / std::max(1, nsteps);

    const double whole_md_per_inner = (u1_respa > 0) ? (whole_md_ns / u1_respa) : whole_md_ns;
    std::printf("ws_md (%d steps, dt=%.2ffs%s, skin=%.2f/%.2f/%.2f gr=%d): whole_md %.3f ns/atom-step (eff_inner %.3f) | force_skin %.3f integ %.3f reb_amort %.3f (out %.2fx%d [%.1f], l2 %.2fx%d [%.1f], l1 %.2fx%d [%.1f]) | l1_skin %.2fx | T %.1f->%.1fK dE %+.3f meV/at\n",
                nsteps, dt_out, u1_respa > 0 ? " respa" : "", skin_out, skin_l2, skin_l1, use_graph, whole_md_ns, whole_md_per_inner, force_skin_ns, integ_ns, reb_amort_ns,
                outer_reb_ns, n_outer, out_int, inner_l2_ns, n_l2, l2_int, inner_l1_ns, n_l1, l1_int, l1_skin_ratio, T_start, T_end, dE_mev_pa);
    std::printf("RESULT_WS_MD {\"name\": \"%s\", \"N\": %d, \"steps\": %d, \"dt\": %.3f, \"u1_respa\": %d, \"eff_inner_ns\": %.4f, \"T0\": %.1f, \"skin_out\": %.3f, \"skin_l2\": %.3f, \"skin_l1\": %.3f, \"graph\": %d, "
                "\"whole_md_ns\": %.4f, \"force_skin_ns\": %.4f, \"integ_ns\": %.4f, \"reb_amort_ns\": %.4f, "
                "\"outer_reb_ns\": %.4f, \"inner_l2_ns\": %.4f, \"inner_reb_ns\": %.4f, \"n_outer\": %d, \"n_l2\": %d, \"n_inner\": %d, "
                "\"e1_live_pa\": %.3f, \"e2_live_pa\": %.3f, \"l1_skin_ratio\": %.4f, "
                "\"step0_rms_mev\": %.4f, \"T_start\": %.2f, \"T_end\": %.2f, \"dE_mev_pa\": %.4f}\n",
                name, N, nsteps, dt_out, u1_respa, whole_md_per_inner, T0, skin_out, skin_l2, skin_l1, use_graph,
                whole_md_ns, force_skin_ns, integ_ns, reb_amort_ns,
                outer_reb_ns, inner_l2_ns, inner_l1_ns, n_outer, n_l2, n_l1,
                e1_live_pa, e2_live_pa, l1_skin_ratio,
                rms_df_mev, T_start, T_end, dE_mev_pa);

#if CUDART_VERSION >= 12040
    destroy_md_graph();
#endif
    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFreeHost(h_flags));
    ctx = saved_ctx;
}

}  // namespace ws
