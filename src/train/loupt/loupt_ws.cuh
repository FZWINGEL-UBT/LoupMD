// Loup-T Zero-Atomic Warp-Striped Engine (LOUPT_WS=1, Dec 2026)
// High-throughput SIMT warp-striped (lane = atom) engine with ZERO atomicAdd instructions in the model force pass:
//   - Species-sorted atoms padded to 128-thread blocks -> uniform species zt per block (zero warp divergence, minimal smem weights).
//   - Symmetric-gather backward passes for L1 (g_eff = gi + (-1)^l gj), A3 (B2-V), and L0 (k0b) -> zero global atomics.
//   - Exact Loup-T ref basis (radial C3 / flat-top C2 switch, analytical_sh_list Y_lm, warp >= 0, softnorm = 0, sw_i ZBL switch).
//   - Supports:
//       * 2-Layer Diet (Cm=4, Cv=2, H2=8, nbv=2, dtlg):
//           - L=1 (K3=0), nb=4, (C,K2,H) in {(16,8,32), (8,4,16)}, (Sp,C0) in {(S,0), (S,1), (0,4)}
//           - L=2 (K3=4, k3-paths=3), nb=4, (C,K2,H)=(8,4,16), (Sp,C0) in {(S,0), (S,1)}
//       * 1-Layer (layer2 none):
//           - L=1 (K3=0), nb=4, (C,K2,H) in {(16,8,32), (8,4,16)}, (Sp,C0) in {(S,0), (S,1), (0,4)}
//   - Pair tail (--tail-rc > 0): zero-atomic cubic-spline table sweep (fused into k0b when r0 == tail_rc, or standalone).
//   - Env controls: LOUPT_WS=1, LOUPT_WS_DG=0(FP32)/1(FP16)/2(BF16), LOUPT_WS_DM=0(FP32)/1(FP16).
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <tuple>
#include <vector>

namespace loupt {
namespace ws {

#define WS_DEV __device__ __forceinline__
#ifndef LOUPT_WS_USE_E4
#define LOUPT_WS_USE_E4 0
#endif
constexpr bool kWsE4 = (LOUPT_WS_USE_E4 != 0);

#ifndef LOUPT_WS_ENABLE_STOCAP
#define LOUPT_WS_ENABLE_STOCAP 0
#endif
constexpr bool kWsStoCap = (LOUPT_WS_ENABLE_STOCAP != 0);

template <bool E4>
WS_DEV bool ws_load_edge(const float4* __restrict__ vec_ws, const uint32_t* __restrict__ eid_ws,
                         size_t off, const float4& pi, const float4* __restrict__ pos_s,
                         const float4* __restrict__ sSh, int& j, float& vx, float& vy, float& vz) {
    if constexpr (E4) {
        const uint32_t eid = __ldg(eid_ws + off);
        if (eid == 0xffffffffu) return false;
        j = (int)(eid >> 5);
        const float4 pj = __ldg(pos_s + j);
        const float4 sv = sSh[eid & 31u];
        vx = pi.x - pj.x + sv.x; vy = pi.y - pj.y + sv.y; vz = pi.z - pj.z + sv.z;
        return true;
    } else {
        const float4 v = __ldg(vec_ws + off);
        const uint32_t wb = __float_as_uint(v.w);
        if (wb == 0xffffffffu) return false;
        j = (int)(wb >> 3);
        vx = v.x; vy = v.y; vz = v.z;
        return true;
    }
}

WS_DEV uint32_t pk_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
WS_DEV uint32_t pk_i16(float a, float b, float inv_s) {
    const int ia = max(-32767, min(32767, __float2int_rn(a * inv_s)));
    const int ib = max(-32767, min(32767, __float2int_rn(b * inv_s)));
    return ((uint32_t)(uint16_t)(int16_t)ib << 16) | (uint32_t)(uint16_t)(int16_t)ia;
}
WS_DEV float2 unp_i16(uint32_t u) {
    return make_float2((float)(int16_t)(u & 0xffffu), (float)(int16_t)(u >> 16));
}
WS_DEV void unp_h2(uint32_t u, float& a, float& b) {
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    a = f.x; b = f.y;
}
WS_DEV float2 unp_h2_f2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
WS_DEV float h2_lane(uint32_t u, int k) {
    const __half2 h = *reinterpret_cast<const __half2*>(&u);
    return k == 0 ? __low2float(h) : __high2float(h);
}
WS_DEV float2 f2_neg(float2 a) { return make_float2(-a.x, -a.y); }
WS_DEV float2 f2_add(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
    return __fadd2_rn(a, b);
#else
    return make_float2(a.x + b.x, a.y + b.y);
#endif
}
WS_DEV float2 f2_sub(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
    return __fadd2_rn(a, make_float2(-b.x, -b.y));
#else
    return make_float2(a.x - b.x, a.y - b.y);
#endif
}
WS_DEV float2 f2_mul(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
    return __fmul2_rn(a, b);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}
WS_DEV float2 f2_fma(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
    return __ffma2_rn(a, b, c);
#else
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}
WS_DEV uint32_t pk_bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
WS_DEV void unp_bf2(uint32_t u, float& a, float& b) {
    float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    a = f.x; b = f.y;
}

// =========================================================================
// V5 Self-Contained Tensor-Core (m16n8k16) Helpers
// =========================================================================
WS_DEV uint32_t ws_h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
template <int PREC>
WS_DEV void ws_split(float v0, float v1, uint32_t& h, uint32_t& l) {
    if constexpr (PREC == 1) {
        h = ws_h2u(__floats2half2_rn(v0, v1));
        l = 0u;
    } else {
        const float h0 = __uint_as_float(__float_as_uint(v0) & 0xffffe000u);
        const float h1 = __uint_as_float(__float_as_uint(v1) & 0xffffe000u);
        h = ws_h2u(__floats2half2_rn(h0, h1));
        l = ws_h2u(__floats2half2_rn((v0 - h0) * 2048.0f, (v1 - h1) * 2048.0f));
    }
}
WS_DEV void ws_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
template <int PREC>
WS_DEV void ws_mma_w(float (&d)[4], float (&dx)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], const uint4 b) {
    ws_mma(d, ah, b.x, b.y);
    if constexpr (PREC >= 2) ws_mma(dx, al, b.x, b.y);
    if constexpr (PREC >= 3) ws_mma(dx, ah, b.z, b.w);
}
template <int PREC>
WS_DEV uint4 ws_ldw(const void* base, size_t idx) {
    if constexpr (PREC >= 3) return __ldg(reinterpret_cast<const uint4*>(base) + idx);
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(base) + idx);
    return make_uint4(v.x, v.y, 0u, 0u);
}
template <int PREC>
WS_DEV void ws_frag(const float (&c0)[4], const float (&c1)[4], uint32_t (&ah)[4], uint32_t (&al)[4]) {
    ws_split<PREC>(c0[0], c0[1], ah[0], al[0]);
    ws_split<PREC>(c0[2], c0[3], ah[1], al[1]);
    ws_split<PREC>(c1[0], c1[1], ah[2], al[2]);
    ws_split<PREC>(c1[2], c1[3], ah[3], al[3]);
}
inline void ws_pack_b(const float* B, int Kr, int Nr, int ldb, int KP, int NP_, bool trans, std::vector<uint4>& out) {
    auto at = [&](int k, int n) -> float {
        if (k >= Kr || n >= Nr) return 0.0f;
        return trans ? B[(size_t)n * ldb + k] : B[(size_t)k * ldb + n];
    };
    auto pair = [&](float v0, float v1, uint32_t& h, uint32_t& l) {
        const __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
        const __half l0 = __float2half_rn((v0 - __half2float(h0)) * 2048.0f);
        const __half l1 = __float2half_rn((v1 - __half2float(h1)) * 2048.0f);
        uint16_t a, b, c, d;
        std::memcpy(&a, &h0, 2); std::memcpy(&b, &h1, 2);
        std::memcpy(&c, &l0, 2); std::memcpy(&d, &l1, 2);
        h = (uint32_t)a | ((uint32_t)b << 16);
        l = (uint32_t)c | ((uint32_t)d << 16);
    };
    for (int ks = 0; ks < KP / 16; ++ks)
        for (int nt = 0; nt < NP_ / 8; ++nt)
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2, t = lane & 3, k0 = 16 * ks + 2 * t, n = 8 * nt + g;
                uint4 v;
                pair(at(k0, n), at(k0 + 1, n), v.x, v.z);
                pair(at(k0 + 8, n), at(k0 + 9, n), v.y, v.w);
                out.push_back(v);
            }
}
inline void ws_pack_b_hi(const float* B, int Kr, int Nr, int ldb, int KP, int NP_, bool trans, std::vector<uint2>& out) {
    std::vector<uint4> tmp;
    ws_pack_b(B, Kr, Nr, ldb, KP, NP_, trans, tmp);
    for (const uint4& v : tmp) out.push_back(make_uint2(v.x, v.y));
}

// Exact Loup-T radial basis (C3 polynomial envelope, optional C2 flat-top switch ron > 0, warp >= 0).
// Caller guarantees 0 <= r < rc (checked by ws_edge_geo r2 < rc*rc).
// Returns phi[0..NB-1] and (when NEED_D) dphi[0..NB-1] = d(phi)/dr!
template <int NB, bool NEED_D, bool HAS_RON = false>
WS_DEV void ws_radial(float r, float rc, float irc, float ron, float iwid, float warp, float (&phi)[NB], float (&dphi)[NB]) {
    const float t = r * irc;
    float env, denv = 0.0f;
    if constexpr (HAS_RON) {
        if (ron > 0.0f) {
            float u = (r - ron) * iwid;
            u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
            const float u2 = u * u, u3 = u2 * u;
            env = (u < 1.0f) ? fmaf(-6.0f, u3 * u2, fmaf(15.0f, u3 * u, fmaf(-10.0f, u3, 1.0f))) : 0.0f;
            if constexpr (NEED_D)
                denv = (u > 0.0f && u < 1.0f) ? (fmaf(-30.0f, u3 * u, fmaf(60.0f, u3, -30.0f * u2)) * rc * iwid) : 0.0f;
        } else {
            const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
            env = fmaf(-15.0f, t7, fmaf(35.0f, t6, fmaf(-21.0f, t5, 1.0f)));
            if constexpr (NEED_D)
                denv = fmaf(-105.0f, t6, fmaf(210.0f, t5, -105.0f * t4));
        }
    } else {
        const float t2 = t * t, t4 = t2 * t2, t5 = t4 * t, t6 = t5 * t, t7 = t6 * t;
        env = fmaf(-15.0f, t7, fmaf(35.0f, t6, fmaf(-21.0f, t5, 1.0f)));
        if constexpr (NEED_D)
            denv = fmaf(-105.0f, t6, fmaf(210.0f, t5, -105.0f * t4));
    }
    float x, dx = 2.0f;
    if (warp == 0.0f) {
        x = fmaf(2.0f, t, -1.0f);
    } else {
        const float iden = 1.0f / fmaf(warp, t, 1.0f);
        const float opw = 1.0f + warp;
        x = fmaf(2.0f * opw * t, iden, -1.0f);
        if constexpr (NEED_D) dx = 2.0f * opw * iden * iden;
    }
    float tm2 = 1.0f, tm1 = x, dm2 = 0.0f, dm1 = 1.0f;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
        float tn, dn = 0.0f;
        if (n == 0) { tn = 1.0f; dn = 0.0f; }
        else if (n == 1) { tn = x; dn = 1.0f; }
        else {
            tn = fmaf(2.0f * x, tm1, -tm2);
            if constexpr (NEED_D) dn = fmaf(2.0f * x, dm1, fmaf(2.0f, tm1, -dm2));
            tm2 = tm1; tm1 = tn;
            if constexpr (NEED_D) { dm2 = dm1; dm1 = dn; }
        }
        phi[n] = tn * env;
        if constexpr (NEED_D) dphi[n] = fmaf(dn * dx, env, tn * denv) * irc;
    }
}

// E1 (--basis-r2 1): exact s = r^2 / rc^2 radial basis (0 rsqrtf, 0 sqrtf, 0 fdiv when warp == 0!).
// Caller guarantees 0 <= r2 < rc^2 so 0 <= s < 1.
// Returns phi[0..NB-1] and (when NEED_D) dphi[0..NB-1] = (2 / rc) * d(phi)/ds so d(phi)/dvec = dphi * (vec / rc).
template <int NB, bool NEED_D, bool HAS_RON = false>
WS_DEV void ws_radial_r2(float r2, float irc, float s_on, float isw, float warp, float (&phi)[NB], float (&dphi)[NB]) {
    const float s = r2 * (irc * irc);
    float env, denv = 0.0f;
    if constexpr (HAS_RON) {
        if (s_on > 0.0f) {
            float u = (s - s_on) * isw;
            u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
            const float u2 = u * u, u3 = u2 * u;
            env = (u < 1.0f) ? fmaf(-6.0f, u3 * u2, fmaf(15.0f, u3 * u, fmaf(-10.0f, u3, 1.0f))) : 0.0f;
            if constexpr (NEED_D)
                denv = (u > 0.0f && u < 1.0f) ? (fmaf(-30.0f, u3 * u, fmaf(60.0f, u3, -30.0f * u2)) * isw) : 0.0f;
        } else {
            const float s2 = s * s, s3 = s2 * s;
            env = fmaf(-6.0f, s3 * s2, fmaf(15.0f, s3 * s, fmaf(-10.0f, s3, 1.0f)));
            if constexpr (NEED_D)
                denv = fmaf(-30.0f, s3 * s, fmaf(60.0f, s3, -30.0f * s2));
        }
    } else {
        const float s2 = s * s, s3 = s2 * s;
        env = fmaf(-6.0f, s3 * s2, fmaf(15.0f, s3 * s, fmaf(-10.0f, s3, 1.0f)));
        if constexpr (NEED_D)
            denv = fmaf(-30.0f, s3 * s, fmaf(60.0f, s3, -30.0f * s2));
    }
    float x, dx = 2.0f;
    if (warp == 0.0f) {
        x = fmaf(2.0f, s, -1.0f);
    } else {
        const float iden = 1.0f / fmaf(warp, s, 1.0f);
        const float opw = 1.0f + warp;
        x = fmaf(2.0f * opw * s, iden, -1.0f);
        if constexpr (NEED_D) dx = 2.0f * opw * iden * iden;
    }
    const float two_irc = 2.0f * irc;
    float tm2 = 1.0f, tm1 = x, dm2 = 0.0f, dm1 = 1.0f;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
        float tn, dn = 0.0f;
        if (n == 0) { tn = 1.0f; dn = 0.0f; }
        else if (n == 1) { tn = x; dn = 1.0f; }
        else {
            tn = fmaf(2.0f * x, tm1, -tm2);
            if constexpr (NEED_D) dn = fmaf(2.0f * x, dm1, fmaf(2.0f, tm1, -dm2));
            tm2 = tm1; tm1 = tn;
            if constexpr (NEED_D) { dm2 = dm1; dm1 = dn; }
        }
        phi[n] = tn * env;
        if constexpr (NEED_D) dphi[n] = fmaf(dn * dx, env, tn * denv) * two_irc;
    }
}

template <int NB, bool NEED_D, bool R2, bool HAS_RON = false>
WS_DEV bool ws_edge_geo(float vx, float vy, float vz, float rc, float irc, float ron, float iwid,
                        float s_on, float isw, float warp,
                        float& ir, float& ux, float& uy, float& uz, float (&phi)[NB], float (&dphi)[NB]) {
    const float r2 = vx * vx + vy * vy + vz * vz;
    if (r2 >= rc * rc) return false;
    if constexpr (R2) {
        ir = irc;
        ux = vx * irc; uy = vy * irc; uz = vz * irc;
        ws_radial_r2<NB, NEED_D, HAS_RON>(r2, irc, s_on, isw, warp, phi, dphi);
    } else {
        ir = rsqrtf(r2 + 1e-30f);
        ux = vx * ir; uy = vy * ir; uz = vz * ir;
        ws_radial<NB, NEED_D, HAS_RON>(r2 * ir, rc, irc, ron, iwid, warp, phi, dphi);
    }
    return true;
}

constexpr int WS_L1_PR_NI = 256;

template <bool NEED_D, bool R2>
WS_DEV void ws_eval_l1_rtab4(float r2, float ir, const float4* __restrict__ rtab,
                             float l1_idu, float dscale,
                             float (&phi)[4], float (&dphi)[4]) {
    const float t = (R2 ? r2 : (r2 * ir)) * l1_idu;
    const int idx = min((int)t, WS_L1_PR_NI - 1);
    const float f = t - (float)idx;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const float4 c = __ldg(rtab + n * WS_L1_PR_NI + idx);
        const float t2 = fmaf(c.w, f, c.z);
        const float t1 = fmaf(t2, f, c.y);
        phi[n] = fmaf(t1, f, c.x);
        if constexpr (NEED_D) dphi[n] = fmaf(fmaf(c.w, f, t2), f, t1) * dscale;
    }
}

WS_DEV float ws_sto_cap_rc(int za, int zb) {
    if (!((za > 0 && zb > 0) || (za == 0 && zb == 0))) return 0.0f;
    return (za == zb) ? ((za == 0) ? 2.12f : ((za == 1) ? 3.44f : 3.23f)) : 2.80f;
}

WS_DEV void ws_sto_cap_fwd(int za, int zb, float w, float& vx, float& vy, float& vz, float& r2, float& cap_r) {
    cap_r = 0.0f;
    const float rc = ws_sto_cap_rc(za, zb);
    if (rc > 0.0f && r2 < rc * rc && r2 > 1e-20f) {
        const float r = sqrtf(r2);
        cap_r = r;
        const float iw = 0.5f / w;
        const float t = fmaxf(0.0f, (r - rc + 2.0f * w) * iw);
        const float rbar = rc - w + w * t * t * t * (2.0f - t);
        const float tang = rbar / r;
        vx *= tang; vy *= tang; vz *= tang;
        r2 = rbar * rbar;
    }
}

WS_DEV void ws_sto_cap_bwd(int za, int zb, float w, float cap_r, float vx, float vy, float vz,
                           float& efx, float& efy, float& efz) {
    if (cap_r <= 0.0f) return;
    const float rc = ws_sto_cap_rc(za, zb);
    const float iw = 0.5f / w;
    const float t = fmaxf(0.0f, (cap_r - rc + 2.0f * w) * iw);
    const float rbar = rc - w + w * t * t * t * (2.0f - t);
    const float tang = rbar / cap_r;
    const float rad = t * t * (3.0f - 2.0f * t);
    const float inv_t = cap_r / rbar;
    const float vxp = vx * inv_t, vyp = vy * inv_t, vzp = vz * inv_t;
    const float extra = (rad - tang) * (vxp * efx + vyp * efy + vzp * efz) / (cap_r * cap_r);
    efx = fmaf(tang, efx, extra * vxp);
    efy = fmaf(tang, efy, extra * vyp);
    efz = fmaf(tang, efz, extra * vzp);
}

// Exact K3 helpers for L=2 (--k3-paths 3): p112 M(r112) q112 and tr(M(a222)^3)
// Matches loupt_kernels.cuh::l2mat (fast_lrsk.analytical_sh_list ordering: m=0 xz, m=1 xy, m=2 y^2-0.5(x^2+z^2), m=3 yz, m=4 0.5(z^2-x^2))
WS_DEV void ws_l2mat(const float a[5], float M[9]) {
    constexpr float IS2 = 0.70710678118654752440f, IS6 = 0.40824829046386301637f;
    M[0] = -IS6 * a[2] - IS2 * a[4]; M[1] = IS2 * a[1];       M[2] = IS2 * a[0];
    M[3] = IS2 * a[1];               M[4] = 2.0f * IS6 * a[2]; M[5] = IS2 * a[3];
    M[6] = IS2 * a[0];               M[7] = IS2 * a[3];       M[8] = -IS6 * a[2] + IS2 * a[4];
}
WS_DEV void ws_l2mat_adj(const float dM[9], float da[5]) {
    constexpr float IS2 = 0.70710678118654752440f, IS6 = 0.40824829046386301637f;
    da[0] = IS2 * (dM[2] + dM[6]);
    da[1] = IS2 * (dM[1] + dM[3]);
    da[2] = IS6 * (-dM[0] + 2.0f * dM[4] - dM[8]);
    da[3] = IS2 * (dM[5] + dM[7]);
    da[4] = IS2 * (dM[8] - dM[0]);
}
WS_DEV void ws_eval_t3_adj(const float X[5], const float Y[5], float out[5]) {
    constexpr float is2 = 0.70710678118654752440f, is6 = 0.40824829046386301637f;
    const float x00 = -is6 * X[2] - is2 * X[4], x11 = 2.0f * is6 * X[2], x22 = -is6 * X[2] + is2 * X[4];
    const float x01 = is2 * X[1], x02 = is2 * X[0], x12 = is2 * X[3];
    const float y00 = -is6 * Y[2] - is2 * Y[4], y11 = 2.0f * is6 * Y[2], y22 = -is6 * Y[2] + is2 * Y[4];
    const float y01 = is2 * Y[1], y02 = is2 * Y[0], y12 = is2 * Y[3];
    const float g00 = x00 * y00 + x01 * y01 + x02 * y02;
    const float g11 = x01 * y01 + x11 * y11 + x12 * y12;
    const float g22 = x02 * y02 + x12 * y12 + x22 * y22;
    const float g01 = (x00 * y01 + x01 * y11 + x02 * y12) + (y00 * x01 + y01 * x11 + y02 * x12);
    const float g02 = (x00 * y02 + x01 * y12 + x02 * y22) + (y00 * x02 + y01 * x12 + y02 * x22);
    const float g12 = (x01 * y02 + x11 * y12 + x12 * y22) + (y01 * x02 + y11 * x12 + y12 * x22);
    out[0] = is2 * g02;
    out[1] = is2 * g01;
    out[2] = is6 * (-g00 + 2.0f * g11 - g22);
    out[3] = is2 * g12;
    out[4] = is2 * (g22 - g00);
}
WS_DEV float ws_eval_t3_val(const float A[5], const float B[5], const float C[5]) {
    float g[5];
    ws_eval_t3_adj(A, B, g);
    return fmaf(g[0], C[0], fmaf(g[1], C[1], fmaf(g[2], C[2], fmaf(g[3], C[3], g[4] * C[4]))));
}

// =========================================================================
// Struct of flat FP32 host-folded weights for the warp-striped engine
// =========================================================================
struct WsWeights {
    int S, Sp, C0, Fc, L, nb, nb0, nb2, C, K2, K3, H, Cm, Cv, Cq, H2, Din, D2f;
    int Crv, Crq, b2r_npol_v, eq_Ng, b2r_efg, b2r_sp;  // Wave 10..14: receiver frames, eqgate Ng, b2r_efg, b2r_sp (0|1|2)
    bool two_l, b2p, b2r, b2r_x, b2r_dq, b2r_vr, b2r_use_qr, b2r_t3, l2_rv_on, l2_rq_on, l2_skip, l1_eqgate, b2v_tl, l0cs, l0dir, l0quad, l0vec, tail_on, tail_same_r0, basis_r2, l1_pair_rtab, l1_gram, sto_cap;
    float sto_cap_w;
    uint8_t l0vec_n, l0s2_n;  // V19-B: packed in 2 existing padding bytes (0 bytes added to sizeof(WsWeights)!)
    float rc1, irc1, rc2, irc2, ron2, iwid2, s_on2, isw2, r0, ir0, warp, scale;
    float tail_rt2, tail_idu;
    int tail_ni;
    float k0_r02, k0_s0, k0_A, k0_twoAs0;
    int k0_ni;
    const float4* k0tab;   // [C0 * S * k0_ni]         (L0 scalar Hermite cubic spline in rational d^2 warp)
    const float4* k0ptab;  // [C0 * S * k0_ni]         (L0 dipole h_p(u)=phi(r)/r spline when l0dir)
    const float4* k0qtab;  // [S * k0_ni]              (L0 quadrupole h_q(u)=f_q(r)/r^2 spline when l0quad)
    float k0_A16, k0_twoAs0_16;
    int k0_ni16;
    const uint2* k0tab16;  // [S * k0_ni16 * C0]       (V5 FP16 interleaved L0 spline, 6 KB smem!)
    const uint2* k0ptab16; // [S * k0_ni16 * C0]       (V5 FP16 interleaved L0 dipole spline!)
    const uint2* k0qtab16; // [S * k0_ni16]            (V15-C FP16 L0 quadrupole spline, 1.5 KB smem!)
    float*  sq0_f;         // [Np * 5]                 (L0 quad Q_i exact FP32 when dg_mode==0)
    uint4*  sq0_16;        // [Np]                     (L0 quad Q_i packed 5 FP16 when dg_mode>=1)
    float*  dSQ0_f;        // [Np * 5]                 (L0 quad dQ_i exact FP32 when dg_mode==0)
    uint4*  dSQ0_16;       // [Np]                     (L0 quad dQ_i packed 5 FP16 when dg_mode>=1)
    // V16-A --l0-vec 1 commuted-CG folded weights & buffers:
    const float* C1v_0;    // [S][4][C]
    const float* C1vF_1;   // [S][fv1*4][2*K2+2*K3]    (fv1 = L>=2 ? 2 : 1)
    const float* C1vF_2;   // [S][4][2*K2+2*K3]        (L==2 only)
    const float* C1vV;     // [S][fv1*4][4]            (Wvs/Wvr folded, padded to stride 4)
    float4* Gvx;           // [nslots * Np] SoA        (nslots = L==2 ? 12 : 4)
    float4* dGvx_f;        // [Np * nslots] AoS        (dg_mode==0)
    uint4*  dGvx_16;       // [Np * (nslots/2)] AoS    (dg_mode>=1, FP16 packed)
    const float4* ttab64;  // [P * 64]                 (V5 NI=64 FP32 pair tail for fused FP16 k0b!)
    // V5 Tensor-Core packed weight tables (uint2 for PREC<=2, uint4 for PREC==3):
    const void *tc_C0, *tc_C1, *tc_C2, *tc_C1V, *tc_C1Ev, *tc_C2Q, *tc_W1, *tc_W1T, *tc_C0T, *tc_C1T, *tc_C2T;
    const float* C1Q;          // [S][Fc*nb]               (B2-R Cq==1 folded C1_2 @ Wqs^T)
    const float* C1Qr;         // [S][Fc*nb]               (V26 B2-R b2r_use_qr folded C1_2 @ Wqr[0]^T)
    const float* C1Vr2;        // [S][Fc*nb][2]            (V28 Wave 10 folded C1_1 @ Wvr[2..3]^T)
    const float* C1Qr2;        // [S][Fc*nb][2]            (V28 Wave 10 folded C1_2 @ Wqr[1..2]^T)
    const float* C1Ev;         // [S][Fc*nb][4]            (V29 Wave 11 folded C1_1 @ Wev^T)
    const float* C1Eq;         // [S][Fc*nb][2]            (V29 Wave 11 folded C1_2 @ Weq^T)
    const float* Weqg;         // [eq_Ng][H]               (V29 Wave 11 eqgate scalar gate weights)
    const float* beqg;         // [S][eq_Ng]               (V29 Wave 11 eqgate scalar gate bias)
    const float* u2lin;        // [S][D2f]                 (V28 Wave 10 --l2-skip 1 direct linear readout on raw mvec)
    uint2* eq_ev16;            // [3 * Np]                 (V29 Wave 11 l=1 eqgate basis ev[0..3], FP16)
    uint32_t* eq_eq16;         // [5 * Np]                 (V29 Wave 11 l=2 eqgate basis eq[0..1], FP16)
    uint2* eq_evb16;           // [3 * Np]                 (V29 Wave 11 l=1 eqgate adjoint evb[0..3], FP16)
    uint32_t* eq_eqb16;        // [5 * Np]                 (V29 Wave 11 l=2 eqgate adjoint eqb[0..1], FP16)
    uint4* b2r_sendQ;          // [Np]                     (V26 B2-R Cq==1 sender quadrupole qs, decoupled from Vr16!)
    uint4* b2r_Qr;             // [Crq * Np]               (V26/V28 B2-R receiver quadrupoles qr[0..Crq-1])
    uint4* b2r_dSendQ;         // [Np]                     (V26 B2-R Cq==1 sender quadrupole adjoint dqs)
    uint4* b2r_dQr;            // [Crq * Np]               (V26/V28 B2-R receiver quadrupole adjoints dqr[0..Crq-1])
    const float *b2r_Wrels, *b2r_Wrelv; // FMR-3 Part B (--b2r-iter 2) relay weights
    int b2r_iter, b2r_cm_rel, b2r_cv_rel, b2r_tile;
    float b2p_rc2, b2p_idu;
    int b2p_ni;
    const float4* b2ptab;      // [(Cm + 3*Cv) * b2p_ni]   (B2-P FP32 Hermite splines: Wss | h_sd | f_dd1 | h_dd2)
    const uint4* b2ptab16_01;  // [b2p_ni]                 (V11 FP16 SoA-paired (slot0,slot1) pre-scaled by scale!)
    const uint4* b2ptab16_23;  // [b2p_ni]                 (V11 FP16 SoA-paired (hsd,fd1) pre-scaled by scale!)
    const uint2* b2ptab16_4;   // [b2p_ni]                 (V11 FP16 slot4 hd2 or CM=1 slot0, pre-scaled by scale!)
    const uint2* ttab16_128;   // [P * 128]                (V11 FP16 uniform-d^2 pair tail for fused B2-P / B2-R!)
    // V15 B2-R (Schur-Polar / QMP-2H, o.var==7) unscaled FP16 SoA spline tables + optional H2==0 quad readout:
    float b2r_rc2, b2r_idu;
    int b2r_ni;
    const uint4* b2rtab16_01;  // [b2r_ni] (f_ss[0], f_ss[1])
    const uint4* b2rtab16_23;  // [b2r_ni] (f_ss[2], f_ss[3]) for CM=4, or (h_sd[0], f_dd1[0]) for CM=2 CV=1
    const uint4* b2rtab16_45;  // [b2r_ni] (h_sd[0], h_sd[1]) for CV=2
    const uint4* b2rtab16_67;  // [b2r_ni] (f_dd1[0], f_dd1[1]) for CV=2
    const uint4* b2rtab16_89;  // [Sp2 * b2r_ni] (h_dd2[0], h_dd2[1]) for CV=2
    const uint2* b2rtab16_u2;  // [Sp2 * b2r_ni] (h_dd2[0]) for CV=1
    const uint4* b2rtab16_q01; // [Sp2 * b2r_ni] (h_sq[0], f_qq1[0]) for CQ=1, or (h_sq[0], h_sq[1]) for b2r_efg>0
    const uint2* b2rtab16_qu2; // [Sp2 * b2r_ni] (h_qq2[0]=f_qq2/r^4) for CQ=1
    const uint4* b2rtab16_dq;  // [Sp2 * b2r_ni] (h_dq1[0]=f_dq1/r, h_dq2[0]=f_dq2/r^3) for (B2R_DQ && CQ=1) or (b2r_efg>0 && Cv>=1)
    const uint4* b2rtab16_dq1; // [Sp2 * b2r_ni] (h_dq1[1]=f_dq1/r, h_dq2[1]=f_dq2/r^3) for (b2r_efg>0 && Cv==2)
    // V18: 64-segment exact FP32 cubic spline in r for !R2 (Water warp>0) L1 radial basis (4 KB smem, 0 MUFU.RCP, 0 FP16 error!):
    float l1_idu;
    const float4* l1rtab_f;    // [4 * 64] (or [S * Fc * 4 * 64] when l1_pair_rtab)
    const int* zs;             // [Np] sorted atom species (used for C0==4 pair_rtab backward)
    const float* Wpol;         // [H][Npol] (B2-R H2==0 transposed row-major)
    const float* bpol;         // [S][Npol] (B2-R H2==0)
    // Device pointers (flat FP32, per-species where applicable):
    const float* C1_0;   // [S][Fc*nb][C]
    const float* C1F_1;  // [S][Fc*nb][2*K2 + 2*K3]  (P1|Q1|P112|Q112)
    const float* C1F_2;  // [S][Fc*nb][2*K2 + 2*K3]  (P2|Q2|R112|A222)  (L==2 only)
    const float* C1V;    // [S][Fc*nb][2*Cv] (B2-V) or [S][Fc*nb][Cv] (B2-P)
    const float* W1;     // [Din][H]                 (istd folded, row-major [d][h])
    const float* alpha;  // [S][H]                   (al - W1f * mu folded)
    const float* u1;     // [S][H]                   (unscaled u1)
    const float* Wx;     // [Cm][H]                  (two_l or b2p)
    const float* bx;     // [S][Cm]                  (two_l or b2p)
    const float* W2;     // [nb2][Cm]                (two_l)
    const float* Wvd;    // [nb2][Cv]
    const float* Wvt;    // [nb2][Cv]
    const float* Wvl;    // [nb2][Cv]
    const float* Wvg;    // [nb2][Cv]
    const float* W3;     // [H + D2f][H2]            (istd2 folded into D2f rows, row-major [d][h2])
    const float* al2;    // [S][H2]
    const float* u2;     // [S][H2]
    const float* W0s;    // [C0][S][nb0]             (0.5 * Wl0 folded)
    const float* W0b;    // [C0][S]                  (l0cs bias, or nullptr)
    const float4* ttab;  // [(S*(S+1)/2)*tail_ni]    (pair tail cubic spline in r^2)
    const float4* pos_s;   // [Np]                     (sorted atom positions, .w = uint32_t species)
    const float4* sh;      // [32]                     (periodic shift vectors: v = pi - pj + sh[eid & 31])
    const uint32_t* eid1;  // [warp-striped L1 4B eid] (when kWsE4)
    const uint32_t* eid2;  // [warp-striped L2 4B eid] (when kWsE4)
};

// V25-MD2b: Fused Velocity-Verlet + 3-tier skin check + conditional gate epilogue descriptor
struct WsMdFuse {
    bool on = false;
    bool check_l2 = false;
    bool check_l1 = false;
    bool is_step_a = false;
    int S = 0;
    double dt = 0.0;
    double inv_m[4] = {};
    float thresh_out2 = 0.0f, thresh_l2_2 = 0.0f, thresh_l1_2 = 0.0f;
    double2 *pxy64 = nullptr, *pzv64 = nullptr, *vyz64 = nullptr;
    const float4 *ref_out = nullptr, *ref_l2 = nullptr, *ref_l1 = nullptr;
    float4 *pos_out = nullptr;
    int *flags = nullptr;
#if CUDART_VERSION >= 12040
    cudaGraphConditionalHandle h_reb = 0;
    cudaGraphConditionalHandle h_next = 0;
    cudaGraphConditionalHandle h_while = 0;
#endif
};

#if !defined(LOUPT_WS_HOST_ONLY) && CUDART_VERSION >= 12040
WS_DEV void ws_md_verlet_epilogue(
    bool active, int i, int tid, int zt,
    float ftx, float fty, float ftz,
    const WsMdFuse& md, int* s_trig) {
    bool trig_out = false, trig_l2 = false, trig_l1 = false;
    if (active) {
        const float4 ro = __ldg(md.ref_out + i);
        const double k = md.dt * 9.648533212e-3 * md.inv_m[zt];
        const double2 pxy = md.pxy64[i];
        const double2 pzv = md.pzv64[i];
        const double2 vyz = md.vyz64[i];
        const double vx = pzv.y + k * (double)ftx;
        const double vy = vyz.x + k * (double)fty;
        const double vz = vyz.y + k * (double)ftz;
        const double x  = pxy.x + md.dt * vx;
        const double y  = pxy.y + md.dt * vy;
        const double z  = pzv.x + md.dt * vz;
        md.pxy64[i] = make_double2(x, y);
        md.pzv64[i] = make_double2(z, vx);
        md.vyz64[i] = make_double2(vy, vz);
        const float xf = (float)x, yf = (float)y, zf = (float)z;
        md.pos_out[i] = make_float4(xf, yf, zf, ro.w);

        const float dox = xf - ro.x, doy = yf - ro.y, doz = zf - ro.z;
        if (dox * dox + doy * doy + doz * doz >= md.thresh_out2) trig_out = true;
        if (md.check_l2) {
            const float4 r2 = __ldg(md.ref_l2 + i);
            const float dl2x = xf - r2.x, dl2y = yf - r2.y, dl2z = zf - r2.z;
            if (dl2x * dl2x + dl2y * dl2y + dl2z * dl2z >= md.thresh_l2_2) trig_l2 = true;
        }
        if (md.check_l1) {
            const float4 r1 = __ldg(md.ref_l1 + i);
            const float dl1x = xf - r1.x, dl1y = yf - r1.y, dl1z = zf - r1.z;
            if (dl1x * dl1x + dl1y * dl1y + dl1z * dl1z >= md.thresh_l1_2) trig_l1 = true;
        }
    }
    const unsigned m_out = __ballot_sync(0xffffffffu, trig_out);
    const unsigned m_l2  = md.check_l2 ? __ballot_sync(0xffffffffu, trig_l2) : 0u;
    const unsigned m_l1  = md.check_l1 ? __ballot_sync(0xffffffffu, trig_l1) : 0u;
    if ((tid & 31) == 0) {
        if (m_out) atomicOr(&s_trig[0], 1);
        if (m_l2)  atomicOr(&s_trig[1], 1);
        if (m_l1)  atomicOr(&s_trig[2], 1);
    }
    __syncthreads();
    if (tid == 0) {
        const int blk_any = s_trig[0] | (md.check_l2 ? s_trig[1] : 0) | (md.check_l1 ? s_trig[2] : 0);
        if (blk_any) {
            if (s_trig[0]) atomicOr(md.flags + 0, 1);
            if (md.check_l2 && s_trig[1]) atomicOr(md.flags + 1, 1);
            if (md.check_l1 && s_trig[2]) atomicOr(md.flags + 2, 1);
            __threadfence();
        }
        if (atomicAdd(md.flags + 10, 1) == (int)gridDim.x - 1) {
            __threadfence();
            md.flags[10] = 0;
            md.flags[11] = md.is_step_a ? 1 : 0;
            const int f0 = atomicAdd(md.flags + 0, 0);
            const int f1 = md.check_l2 ? atomicAdd(md.flags + 1, 0) : 0;
            const int f2 = md.check_l1 ? atomicAdd(md.flags + 2, 0) : 0;
            const int any = f0 | f1 | f2;
            cudaGraphSetConditional(md.h_reb, any ? 1u : 0u);
            if (!any) {
                const int step = md.flags[3] + 1;
                md.flags[3] = step;
                const bool more = (step < md.flags[4]);
                if (md.is_step_a) {
                    cudaGraphSetConditional(md.h_next, more ? 1u : 0u);
                    if (!more) cudaGraphSetConditional(md.h_while, 0u);
                } else {
                    cudaGraphSetConditional(md.h_while, more ? 1u : 0u);
                }
            }
        }
    }
}
#endif

WS_DEV void ws_eval_s2(float x, float y, float z, float (&s2)[5]) {
    constexpr float S3 = 1.7320508075688772f, H3 = 0.8660254037844386f;
    s2[0] = S3 * (x * z);
    s2[1] = S3 * (x * y);
    s2[2] = y * y - 0.5f * (x * x + z * z);
    s2[3] = S3 * (y * z);
    s2[4] = H3 * (z * z - x * x);
}
WS_DEV void ws_add_s2_grad(const float (&q)[5], float x, float y, float z, float& gx, float& gy, float& gz) {
    constexpr float S3 = 1.7320508075688772f;
    gx += S3 * (q[0] * z + q[1] * y - q[4] * x) - q[2] * x;
    gy += S3 * (q[1] * x + q[3] * z) + 2.0f * q[2] * y;
    gz += S3 * (q[0] * x + q[3] * y + q[4] * z) - q[2] * z;
}
WS_DEV void ws_eval_s2_ab(float ax, float ay, float az, float bx, float by, float bz, float (&out)[5]) {
    constexpr float H3 = 0.8660254037844386f;
    out[0] = H3 * (ax * bz + az * bx);
    out[1] = H3 * (ax * by + ay * bx);
    out[2] = ay * by - 0.5f * (ax * bx + az * bz);
    out[3] = H3 * (ay * bz + az * by);
    out[4] = H3 * (az * bz - ax * bx);
}
WS_DEV void ws_eval_half_M(const float (&Q)[5], float ax, float ay, float az, float (&out)[3]) {
    constexpr float H3 = 0.8660254037844386f;
    out[0] = H3 * (Q[0] * az + Q[1] * ay - Q[4] * ax) - 0.5f * Q[2] * ax;
    out[1] = H3 * (Q[1] * ax + Q[3] * az) + Q[2] * ay;
    out[2] = H3 * (Q[0] * ax + Q[3] * ay + Q[4] * az) - 0.5f * Q[2] * az;
}

#ifndef LOUPT_WS_HOST_ONLY
// =========================================================================
// KERNEL 0: Zero-Atomic LPA=8 Layer-0 Forward (4 B/edge CSR + __shared__ u=r^2 Splines!)
// Supports C0 in {1, 4}, optional --r0-short (0 extra FLOPs!), optional --l0-dir 1 & --l0-quad 1!
// =========================================================================
template <int C0, int S_T, bool HAS_DIR, int NI, bool HAS_QUAD = false>
__global__ void __launch_bounds__(256) k_ws_k0_lpa8(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float4* __restrict__ k0tab, const float4* __restrict__ k0ptab,
    float k0_r02, float k0_s0, float k0_A, const float* __restrict__ W0b,
    float* __restrict__ Eg_zero,
    float* __restrict__ s0_out, float4* __restrict__ sp0_out,
    const float4* __restrict__ k0qtab = nullptr, float* __restrict__ sq0_f_out = nullptr,
    bool sto_cap = false, float sto_cap_w = 0.10f) {
    __shared__ float4 sSh[32];
    __shared__ float4 sK0[C0 * S_T * NI];
    __shared__ float4 sKp[HAS_DIR ? (C0 * S_T * NI) : 1];
    __shared__ float4 sKq[(HAS_QUAD && C0 == 1) ? (S_T * NI) : 1];
    const int tid = threadIdx.x;
    if (Eg_zero && blockIdx.x == 0 && tid == 0) *Eg_zero = 0.0f;
    if (tid < 32) sSh[tid] = sh_in[tid];
    for (int k = tid; k < C0 * S_T * NI; k += 256) sK0[k] = k0tab[k];
    if constexpr (HAS_DIR) {
        for (int k = tid; k < C0 * S_T * NI; k += 256) sKp[k] = k0ptab[k];
    }
    if constexpr (HAS_QUAD && C0 == 1) {
        for (int k = tid; k < S_T * NI; k += 256) sKq[k] = k0qtab[k];
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
        if (ln == 0) {
#pragma unroll
            for (int c = 0; c < C0; ++c) {
                if constexpr (HAS_DIR) {
                    sp0_out[(size_t)i * C0 + c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (C0 == 1) { if (s0_out) s0_out[i] = 0.0f; }
                } else {
                    s0_out[(size_t)i * C0 + c] = 0.0f;
                }
            }
            if constexpr (HAS_QUAD && C0 == 1) {
                for (int m = 0; m < 5; ++m) sq0_f_out[(size_t)i * 5 + m] = 0.0f;
            }
        }
        return;
    }
    const int zt = blk_z[blockIdx.x >> 2];
    const float4 pi = __ldg(pos_s + i);
    const int e0 = row0[i], e1 = row0[i + 1];
    float acc[C0] = {};
    float px[HAS_DIR ? C0 : 1] = {}, py[HAS_DIR ? C0 : 1] = {}, pz[HAS_DIR ? C0 : 1] = {};
    float qq[HAS_QUAD ? 5 : 1] = {};
#pragma unroll 1
    for (int e = e0 + ln; e < e1; e += 8) {
        const uint32_t eid = __ldg(il0 + e);
        const int j = (int)(eid >> 5);
        const float4 pj = __ldg(pos_s + j);
        const int sj = (int)__float_as_uint(pj.w);
        const float4 sv = sSh[eid & 31u];
        float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
        float d2 = vx * vx + vy * vy + vz * vz;
        if (d2 >= k0_r02) continue;
        if constexpr (kWsStoCap) if (sto_cap) {
            float cr;
            ws_sto_cap_fwd(zt, sj, sto_cap_w, vx, vy, vz, d2, cr);
        }
        const float inv = __frcp_rn(d2 + k0_s0);
        const float t = (k0_A * d2) * inv;
        const int idx = min((int)t, NI - 1);
        const float f = t - (float)idx;
#pragma unroll
        for (int c = 0; c < C0; ++c) {
            const float4 cc = sK0[(c * S_T + sj) * NI + idx];
            acc[c] += fmaf(f, fmaf(f, fmaf(f, cc.w, cc.z), cc.y), cc.x);
            if constexpr (HAS_DIR) {
                const float4 cp = sKp[(c * S_T + sj) * NI + idx];
                const float hp = fmaf(f, fmaf(f, fmaf(f, cp.w, cp.z), cp.y), cp.x);
                px[c] = fmaf(hp, vx, px[c]); py[c] = fmaf(hp, vy, py[c]); pz[c] = fmaf(hp, vz, pz[c]);
            }
        }
        if constexpr (HAS_QUAD && C0 == 1) {
            const float4 cq = sKq[sj * NI + idx];
            const float hq = fmaf(f, fmaf(f, fmaf(f, cq.w, cq.z), cq.y), cq.x);
            float s2[5]; ws_eval_s2(vx, vy, vz, s2);
#pragma unroll
            for (int m = 0; m < 5; ++m) qq[m] = fmaf(hq, s2[m], qq[m]);
        }
    }
#pragma unroll
    for (int c = 0; c < C0; ++c) {
        for (int off = 4; off > 0; off >>= 1) {
            acc[c] += __shfl_down_sync(0xffffffffu, acc[c], off, 8);
            if constexpr (HAS_DIR) {
                px[c] += __shfl_down_sync(0xffffffffu, px[c], off, 8);
                py[c] += __shfl_down_sync(0xffffffffu, py[c], off, 8);
                pz[c] += __shfl_down_sync(0xffffffffu, pz[c], off, 8);
            }
        }
    }
    if constexpr (HAS_QUAD && C0 == 1) {
        for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
            for (int m = 0; m < 5; ++m) qq[m] += __shfl_down_sync(0xffffffffu, qq[m], off, 8);
        }
    }
    if (ln == 0) {
#pragma unroll
        for (int c = 0; c < C0; ++c) {
            const float v = acc[c] + (W0b ? W0b[c * S_T + zt] : 0.0f);
            if constexpr (HAS_DIR) {
                sp0_out[(size_t)i * C0 + c] = make_float4(px[c], py[c], pz[c], v);
                if constexpr (C0 == 1) { if (s0_out) s0_out[i] = v; }
            } else {
                s0_out[(size_t)i * C0 + c] = v;
            }
        }
        if constexpr (HAS_QUAD && C0 == 1) {
#pragma unroll
            for (int m = 0; m < 5; ++m) sq0_f_out[(size_t)i * 5 + m] = qq[m];
        }
    }
}

// =========================================================================
// KERNEL 6: Zero-Atomic LPA=8 Layer-0 Backward (+ Optional --l0-dir 1, --l0-quad 1 & Fused Pair Tail & Eg!)
// 4 B/edge CSR + __shared__ rational-d^2 splines -> 0 rsqrtf, 0 global table loads, 0 atomics on F!
// =========================================================================
template <int C0, int S_T, bool HAS_DIR, bool FUSE_TAIL, int NI, bool HAS_QUAD = false, bool FUSE_MD = false>
__global__ void __launch_bounds__(256) k_ws_k0b_lpa8(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float* __restrict__ dS0, const float4* __restrict__ dSP0,
    const float4* __restrict__ k0tab, const float4* __restrict__ k0ptab,
    float k0_r02, float k0_s0, float k0_A, float k0_twoAs0,
    const float4* __restrict__ ttab,
    float* __restrict__ et_out, float* __restrict__ F, float* __restrict__ Eg_out,
    const float4* __restrict__ k0qtab = nullptr, const float* __restrict__ dSQ0_f = nullptr,
    WsMdFuse md = {}, bool sto_cap = false, float sto_cap_w = 0.10f) {
    __shared__ float4 sSh[32];
    __shared__ float4 sK0[C0 * S_T * NI];
    __shared__ float4 sKp[HAS_DIR ? (C0 * S_T * NI) : 1];
    __shared__ float4 sKq[(HAS_QUAD && C0 == 1) ? (S_T * NI) : 1];
    __shared__ float4 sTail[FUSE_TAIL ? (S_T * NI) : 1];
    __shared__ int sMdTrig[FUSE_MD ? 3 : 1];
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    if constexpr (FUSE_MD) { if (tid < 3) sMdTrig[tid] = 0; }
    for (int k = tid; k < C0 * S_T * NI; k += 256) sK0[k] = k0tab[k];
    if constexpr (HAS_DIR) {
        for (int k = tid; k < C0 * S_T * NI; k += 256) sKp[k] = k0ptab[k];
    }
    if constexpr (HAS_QUAD && C0 == 1) {
        for (int k = tid; k < S_T * NI; k += 256) sKq[k] = k0qtab[k];
    }
    if constexpr (FUSE_TAIL) {
        for (int s = 0; s < S_T; ++s) {
            const int pa = min(zt, s), pb = max(zt, s);
            const float4* tp = ttab + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
            for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
        }
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    float et = 0.0f, ftx = 0.0f, fty = 0.0f, ftz = 0.0f;
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        float dsi[C0];
        float bix[HAS_DIR ? C0 : 1], biy[HAS_DIR ? C0 : 1], biz[HAS_DIR ? C0 : 1];
        float bqi[HAS_QUAD ? 5 : 1];
#pragma unroll
        for (int c = 0; c < C0; ++c) {
            if constexpr (HAS_DIR) {
                const float4 di = __ldg(dSP0 + (size_t)i * C0 + c);
                bix[c] = di.x; biy[c] = di.y; biz[c] = di.z; dsi[c] = di.w;
            } else {
                dsi[c] = __ldg(dS0 + (size_t)i * C0 + c);
            }
        }
        if constexpr (HAS_QUAD && C0 == 1) {
#pragma unroll
            for (int m = 0; m < 5; ++m) bqi[m] = __ldg(dSQ0_f + (size_t)i * 5 + m);
        }
        const int e0 = row0[i], e1 = row0[i + 1];
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il0 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const int sj = (int)__float_as_uint(pj.w);
            const float4 sv = sSh[eid & 31u];
            float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= k0_r02) continue;
            [[maybe_unused]] float cap_r = 0.0f;
            if constexpr (kWsStoCap) if (sto_cap) ws_sto_cap_fwd(zt, sj, sto_cap_w, vx, vy, vz, d2, cap_r);
            const float inv = __frcp_rn(d2 + k0_s0);
            const float t = (k0_A * d2) * inv;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            float dGdu = 0.0f, k_dir = 0.0f, efx = 0.0f, efy = 0.0f, efz = 0.0f;
            if constexpr (HAS_DIR) {
#pragma unroll
                for (int c = 0; c < C0; ++c) {
                    const float4 dj = __ldg(dSP0 + (size_t)j * C0 + c);
                    const float4 c1 = sK0[(c * S_T + sj) * NI + idx];
                    const float4 c2 = sK0[(c * S_T + zt) * NI + idx];
                    const float d1 = fmaf(f, fmaf(f, 3.0f * c1.w, 2.0f * c1.z), c1.y);
                    const float d2v = fmaf(f, fmaf(f, 3.0f * c2.w, 2.0f * c2.z), c2.y);
                    dGdu = fmaf(dsi[c], d1, fmaf(dj.w, d2v, dGdu));
                    const float4 p1 = sKp[(c * S_T + sj) * NI + idx];
                    const float4 p2 = sKp[(c * S_T + zt) * NI + idx];
                    const float hps = fmaf(f, fmaf(f, fmaf(f, p1.w, p1.z), p1.y), p1.x);
                    const float hpr = fmaf(f, fmaf(f, fmaf(f, p2.w, p2.z), p2.y), p2.x);
                    const float dhps = fmaf(f, fmaf(f, 3.0f * p1.w, 2.0f * p1.z), p1.y);
                    const float dhpr = fmaf(f, fmaf(f, 3.0f * p2.w, 2.0f * p2.z), p2.y);
                    const float biv = bix[c] * vx + biy[c] * vy + biz[c] * vz;
                    const float bjv = dj.x * vx + dj.y * vy + dj.z * vz;
                    efx = fmaf(hpr, dj.x, fmaf(-hps, bix[c], efx));
                    efy = fmaf(hpr, dj.y, fmaf(-hps, biy[c], efy));
                    efz = fmaf(hpr, dj.z, fmaf(-hps, biz[c], efz));
                    k_dir = fmaf(dhps, biv, fmaf(-dhpr, bjv, k_dir));
                }
            } else if constexpr (C0 == 4) {
                const float4 dj = __ldg(reinterpret_cast<const float4*>(dS0 + (size_t)j * 4));
                const float dja[4] = {dj.x, dj.y, dj.z, dj.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 c1 = sK0[(c * S_T + sj) * NI + idx];
                    const float4 c2 = sK0[(c * S_T + zt) * NI + idx];
                    const float d1 = fmaf(f, fmaf(f, 3.0f * c1.w, 2.0f * c1.z), c1.y);
                    const float d2v = fmaf(f, fmaf(f, 3.0f * c2.w, 2.0f * c2.z), c2.y);
                    dGdu = fmaf(dsi[c], d1, fmaf(dja[c], d2v, dGdu));
                }
            } else {
                const float dj = __ldg(dS0 + j);
                const float4 c1 = sK0[sj * NI + idx];
                const float4 c2 = sK0[zt * NI + idx];
                const float d1 = fmaf(f, fmaf(f, 3.0f * c1.w, 2.0f * c1.z), c1.y);
                const float d2v = fmaf(f, fmaf(f, 3.0f * c2.w, 2.0f * c2.z), c2.y);
                dGdu = fmaf(dsi[0], d1, dj * d2v);
            }
            float tot_d = dGdu + k_dir;
            if constexpr (HAS_QUAD && C0 == 1) {
                float bqj[5];
#pragma unroll
                for (int m = 0; m < 5; ++m) bqj[m] = __ldg(dSQ0_f + (size_t)j * 5 + m);
                const float4 q1 = sKq[sj * NI + idx], q2 = sKq[zt * NI + idx];
                const float hqs  = fmaf(f, fmaf(f, fmaf(f, q1.w, q1.z), q1.y), q1.x);
                const float hqr  = fmaf(f, fmaf(f, fmaf(f, q2.w, q2.z), q2.y), q2.x);
                const float dhqs = fmaf(f, fmaf(f, 3.0f * q1.w, 2.0f * q1.z), q1.y);
                const float dhqr = fmaf(f, fmaf(f, 3.0f * q2.w, 2.0f * q2.z), q2.y);
                float s2[5]; ws_eval_s2(vx, vy, vz, s2);
                const float bi_s2 = fmaf(bqi[0], s2[0], fmaf(bqi[1], s2[1], fmaf(bqi[2], s2[2], fmaf(bqi[3], s2[3], bqi[4] * s2[4]))));
                const float bj_s2 = fmaf(bqj[0], s2[0], fmaf(bqj[1], s2[1], fmaf(bqj[2], s2[2], fmaf(bqj[3], s2[3], bqj[4] * s2[4]))));
                tot_d = fmaf(dhqs, bi_s2, fmaf(dhqr, bj_s2, tot_d));
                float qsum[5];
#pragma unroll
                for (int m = 0; m < 5; ++m) qsum[m] = fmaf(hqs, bqi[m], hqr * bqj[m]);
                float qgx = 0.0f, qgy = 0.0f, qgz = 0.0f;
                ws_add_s2_grad(qsum, vx, vy, vz, qgx, qgy, qgz);
                efx -= qgx; efy -= qgy; efz -= qgz;
            }
            const float k_ml = (k0_twoAs0 * (inv * inv)) * tot_d;
            efx = fmaf(-k_ml, vx, efx); efy = fmaf(-k_ml, vy, efy); efz = fmaf(-k_ml, vz, efz);
            if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, sj, sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
            fx += efx; fy += efy; fz += efz;
            if constexpr (FUSE_TAIL) {
                int idx_t = idx; float f_t = f, inv_t = inv;
                float vxp = vx, vyp = vy, vzp = vz;
                if constexpr (kWsStoCap) if (cap_r > 0.0f) {
                    const float d2_t = cap_r * cap_r;
                    inv_t = __frcp_rn(d2_t + k0_s0);
                    const float t_t = (k0_A * d2_t) * inv_t;
                    idx_t = min((int)t_t, NI - 1); f_t = t_t - (float)idx_t;
                    vxp = pi.x - pj.x + sv.x; vyp = pi.y - pj.y + sv.y; vzp = pi.z - pj.z + sv.z;
                }
                const float4 cc = sTail[sj * NI + idx_t];
                const float V = fmaf(f_t, fmaf(f_t, fmaf(f_t, cc.w, cc.z), cc.y), cc.x);
                const float dV = fmaf(f_t, fmaf(f_t, 3.0f * cc.w, 2.0f * cc.z), cc.y);
                et += 0.5f * V;
                const float kt = (k0_twoAs0 * (inv_t * inv_t)) * dV;
                fx = fmaf(-kt, vxp, fx); fy = fmaf(-kt, vyp, fy); fz = fmaf(-kt, vzp, fz);
            }
        }
        for (int off = 4; off > 0; off >>= 1) {
            fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
            fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
            fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
            if constexpr (FUSE_TAIL) et += __shfl_down_sync(0xffffffffu, et, off, 8);
        }
        if (ln == 0) {
            ftx = F[3 * i + 0] + fx; fty = F[3 * i + 1] + fy; ftz = F[3 * i + 2] + fz;
            if constexpr (!FUSE_MD) {
                F[3 * i + 0] = ftx; F[3 * i + 1] = fty; F[3 * i + 2] = ftz;
            }
            if constexpr (FUSE_TAIL) {
                if (!Eg_out) et_out[i] = et;
            }
        }
    }
    if constexpr (FUSE_TAIL) {
        if (Eg_out) {
            float e_lane = (active && ln == 0) ? et : 0.0f;
            for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
            __shared__ float sEt[8];
            if ((tid & 31) == 0) sEt[tid >> 5] = e_lane;
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sEt[w];
                atomicAdd(Eg_out, sum);
            }
        }
    }
#if CUDART_VERSION >= 12040
    if constexpr (FUSE_MD) {
        ws_md_verlet_epilogue(active && ln == 0, i, tid, zt, ftx, fty, ftz, md, sMdTrig);
    }
#endif
}

// =========================================================================
// V5 FAST FP16 LPA=8 Layer-0 Forward & Backward (NI=64 rational-d^2 splines, 15 KB smem, LDS.128!)
// Rational warp u = A*d^2/(d^2+s0) gives ~7x finer resolution on short covalent bonds (O-H, Ti-O) at NI=64!
// =========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define WS_K0_MINB ((C0 == 1) ? 6 : 4)
#define WS_K0_FUSE_K0P 1
#else
#define WS_K0_MINB ((C0 == 1) ? 8 : 4)  // V13-1: sm_80 REG:32 STACK:0 8 blk/SM (2048 thr/SM = 100% occ -> -0.15..-0.30 ns A100!)
#define WS_K0_FUSE_K0P 0
#endif
template <int C0, int S_T, bool HAS_DIR, int NI = 64, bool HAS_QUAD = false>
__global__ void __launch_bounds__(256, HAS_QUAD ? 5 : WS_K0_MINB) k_ws_k0_lpa8_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint2* __restrict__ k0tab16, const uint2* __restrict__ k0ptab16,
    float k0_r02, float k0_s0, float k0_A16, const float* __restrict__ W0b,
    float* __restrict__ Eg_zero,
    float* __restrict__ s0_out, float4* __restrict__ sp0_out,
    const uint2* __restrict__ k0qtab16 = nullptr, uint4* __restrict__ sq0_16_out = nullptr,
    bool sto_cap = false, float sto_cap_w = 0.10f) {
    constexpr bool FUSE_K0P = (WS_K0_FUSE_K0P != 0) && (C0 == 1 && HAS_DIR);
    __shared__ float4 sSh[32];
    __shared__ __align__(16) uint4 sK0p[FUSE_K0P ? (S_T * NI) : 1];
    __shared__ __align__(16) uint2 sK0[FUSE_K0P ? 1 : (S_T * NI * C0)];
    __shared__ __align__(16) uint2 sKp[(HAS_DIR && !FUSE_K0P) ? (S_T * NI * C0) : 1];
    __shared__ __align__(16) uint2 sKq[(HAS_QUAD && C0 == 1) ? (S_T * NI) : 1];
    const int tid = threadIdx.x;
    if (Eg_zero && blockIdx.x == 0 && tid == 0) *Eg_zero = 0.0f;
    if (tid < 32) sSh[tid] = sh_in[tid];
    if constexpr (FUSE_K0P) {
        for (int k = tid; k < S_T * NI; k += 256) {
            const uint2 a = k0tab16[k], b = k0ptab16[k];
            sK0p[k] = make_uint4(a.x, a.y, b.x, b.y);
        }
    } else {
        for (int k = tid; k < S_T * NI * C0; k += 256) sK0[k] = k0tab16[k];
        if constexpr (HAS_DIR) {
            for (int k = tid; k < S_T * NI * C0; k += 256) sKp[k] = k0ptab16[k];
        }
    }
    if constexpr (HAS_QUAD && C0 == 1) {
        for (int k = tid; k < S_T * NI; k += 256) sKq[k] = k0qtab16[k];
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
        if (ln == 0) {
#pragma unroll
            for (int c = 0; c < C0; ++c) {
                if constexpr (HAS_DIR) {
                    sp0_out[(size_t)i * C0 + c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (C0 == 1) { if (s0_out) s0_out[i] = 0.0f; }
                } else {
                    s0_out[(size_t)i * C0 + c] = 0.0f;
                }
            }
            if constexpr (HAS_QUAD && C0 == 1) sq0_16_out[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const int zt = blk_z[blockIdx.x >> 2];
    const float4 pi = __ldg(pos_s + i);
    const int e0 = row0[i], e1 = row0[i + 1];
    float acc[C0] = {};
    float px[HAS_DIR ? C0 : 1] = {}, py[HAS_DIR ? C0 : 1] = {}, pz[HAS_DIR ? C0 : 1] = {};
    float qq[HAS_QUAD ? 5 : 1] = {};
#pragma unroll 1
    for (int e = e0 + ln; e < e1; e += 8) {
        const uint32_t eid = __ldg(il0 + e);
        const int j = (int)(eid >> 5);
        const float4 pj = __ldg(pos_s + j);
        const int sj = (int)__float_as_uint(pj.w);
        const float4 sv = sSh[eid & 31u];
        float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
        float d2 = vx * vx + vy * vy + vz * vz;
        if (d2 >= k0_r02) continue;
        if constexpr (kWsStoCap) if (sto_cap) {
            float cr;
            ws_sto_cap_fwd(zt, sj, sto_cap_w, vx, vy, vz, d2, cr);
        }
        const float inv = __frcp_rn(d2 + k0_s0);
        const float t = (k0_A16 * d2) * inv;
        const int idx = min((int)t, NI - 1);
        const float f = t - (float)idx;
        if constexpr (C0 == 4) {
            const uint4* k0q = reinterpret_cast<const uint4*>(sK0 + (sj * NI + idx) * 4);
            const uint4 kq0 = k0q[0], kq1 = k0q[1];
            const uint2 kc[4] = { make_uint2(kq0.x, kq0.y), make_uint2(kq0.z, kq0.w),
                                  make_uint2(kq1.x, kq1.y), make_uint2(kq1.z, kq1.w) };
            uint2 pc[4];
            if constexpr (HAS_DIR) {
                const uint4* kpq = reinterpret_cast<const uint4*>(sKp + (sj * NI + idx) * 4);
                const uint4 pq0 = kpq[0], pq1 = kpq[1];
                pc[0] = make_uint2(pq0.x, pq0.y); pc[1] = make_uint2(pq0.z, pq0.w);
                pc[2] = make_uint2(pq1.x, pq1.y); pc[3] = make_uint2(pq1.z, pq1.w);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float c0, c1, c2, c3;
                unp_h2(kc[c].x, c0, c1); unp_h2(kc[c].y, c2, c3);
                acc[c] += fmaf(f, fmaf(f, fmaf(f, c3, c2), c1), c0);
                if constexpr (HAS_DIR) {
                    float p0, p1, p2, p3;
                    unp_h2(pc[c].x, p0, p1); unp_h2(pc[c].y, p2, p3);
                    const float hp = fmaf(f, fmaf(f, fmaf(f, p3, p2), p1), p0);
                    px[c] = fmaf(hp, vx, px[c]); py[c] = fmaf(hp, vy, py[c]); pz[c] = fmaf(hp, vz, pz[c]);
                }
            }
        } else if constexpr (FUSE_K0P) {
            // V11-3: Single LDS.128 + FFMA2 on sm_100!
            const uint4 kp = sK0p[sj * NI + idx];
            float c0, c1, c2, c3, p0, p1, p2, p3;
            unp_h2(kp.x, c0, c1); unp_h2(kp.y, c2, c3);
            unp_h2(kp.z, p0, p1); unp_h2(kp.w, p2, p3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
            const float2 f2 = make_float2(f, f);
            const float2 r2 = __ffma2_rn(f2, make_float2(c3, p3), make_float2(c2, p2));
            const float2 r1 = __ffma2_rn(f2, r2, make_float2(c1, p1));
            const float2 r0 = __ffma2_rn(f2, r1, make_float2(c0, p0));
            acc[0] += r0.x;
            px[0] = fmaf(r0.y, vx, px[0]); py[0] = fmaf(r0.y, vy, py[0]); pz[0] = fmaf(r0.y, vz, pz[0]);
#else
            acc[0] += fmaf(f, fmaf(f, fmaf(f, c3, c2), c1), c0);
            const float hp = fmaf(f, fmaf(f, fmaf(f, p3, p2), p1), p0);
            px[0] = fmaf(hp, vx, px[0]); py[0] = fmaf(hp, vy, py[0]); pz[0] = fmaf(hp, vz, pz[0]);
#endif
        } else {
            const uint2 cc = sK0[sj * NI + idx];
            float c0, c1, c2, c3;
            unp_h2(cc.x, c0, c1); unp_h2(cc.y, c2, c3);
            acc[0] += fmaf(f, fmaf(f, fmaf(f, c3, c2), c1), c0);
            if constexpr (HAS_DIR) {
                const uint2 pc = sKp[sj * NI + idx];
                float p0, p1, p2, p3;
                unp_h2(pc.x, p0, p1); unp_h2(pc.y, p2, p3);
                const float hp = fmaf(f, fmaf(f, fmaf(f, p3, p2), p1), p0);
                px[0] = fmaf(hp, vx, px[0]); py[0] = fmaf(hp, vy, py[0]); pz[0] = fmaf(hp, vz, pz[0]);
            }
        }
        if constexpr (HAS_QUAD && C0 == 1) {
            const uint2 qc = sKq[sj * NI + idx];
            float q0, q1, q2, q3;
            unp_h2(qc.x, q0, q1); unp_h2(qc.y, q2, q3);
            const float hq = fmaf(f, fmaf(f, fmaf(f, q3, q2), q1), q0);
            float s2[5]; ws_eval_s2(vx, vy, vz, s2);
#pragma unroll
            for (int m = 0; m < 5; ++m) qq[m] = fmaf(hq, s2[m], qq[m]);
        }
    }
#pragma unroll
    for (int c = 0; c < C0; ++c) {
        for (int off = 4; off > 0; off >>= 1) {
            acc[c] += __shfl_down_sync(0xffffffffu, acc[c], off, 8);
            if constexpr (HAS_DIR) {
                px[c] += __shfl_down_sync(0xffffffffu, px[c], off, 8);
                py[c] += __shfl_down_sync(0xffffffffu, py[c], off, 8);
                pz[c] += __shfl_down_sync(0xffffffffu, pz[c], off, 8);
            }
        }
    }
    if constexpr (HAS_QUAD && C0 == 1) {
        for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
            for (int m = 0; m < 5; ++m) qq[m] += __shfl_down_sync(0xffffffffu, qq[m], off, 8);
        }
    }
    if (ln == 0) {
#pragma unroll
        for (int c = 0; c < C0; ++c) {
            const float v = acc[c] + (W0b ? W0b[c * S_T + zt] : 0.0f);
            if constexpr (HAS_DIR) {
                sp0_out[(size_t)i * C0 + c] = make_float4(px[c], py[c], pz[c], v);
                if constexpr (C0 == 1) { if (s0_out) s0_out[i] = v; }
            } else {
                s0_out[(size_t)i * C0 + c] = v;
            }
        }
        if constexpr (HAS_QUAD && C0 == 1)
            sq0_16_out[i] = make_uint4(pk_h2(qq[0], qq[1]), pk_h2(qq[2], qq[3]), pk_h2(qq[4], 0.0f), 0u);
    }
}

template <int C0, int S_T, bool HAS_DIR, bool FUSE_TAIL, int NI = 64, bool HAS_QUAD = false, bool FUSE_MD = false>
__global__ void __launch_bounds__(256, FUSE_MD ? ((C0 == 1) ? 4 : 3) : ((C0 == 1) ? (HAS_QUAD ? 4 : 6) : 3)) k_ws_k0b_lpa8_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row0, const uint32_t* __restrict__ il0,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float* __restrict__ dS0, const uint4* __restrict__ dSP0_16,
    const uint2* __restrict__ k0tab16, const uint2* __restrict__ k0ptab16,
    float k0_r02, float k0_s0, float k0_A16, float k0_twoAs0_16,
    const float4* __restrict__ ttab64,
    float* __restrict__ et_out, float* __restrict__ F, float* __restrict__ Eg_out,
    const uint2* __restrict__ k0qtab16 = nullptr, const uint4* __restrict__ dSQ0_16 = nullptr,
    WsMdFuse md = {}, bool sto_cap = false, float sto_cap_w = 0.10f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool PAIR_ZT = false;  // V13-2: sm_100 wins skipping !same_sp (-0.009..-0.016 ns B200!)
#else
    constexpr bool PAIR_ZT = (C0 == 1);  // V13-2: sm_80 wins branchless zt-paired SoA (-0.018..-0.027 ns A100!)
#endif
    constexpr bool FUSE_K0P_B = (!PAIR_ZT && C0 == 1 && HAS_DIR);
    __shared__ float4 sSh[32];
    __shared__ __align__(16) uint4 sK0p[FUSE_K0P_B ? (S_T * NI) : 1];
    __shared__ __align__(16) uint2 sK0[(PAIR_ZT || FUSE_K0P_B) ? 1 : (S_T * NI * C0)];
    __shared__ __align__(16) uint2 sKp[(HAS_DIR && !PAIR_ZT && !FUSE_K0P_B) ? (S_T * NI * C0) : 1];
    __shared__ __align__(16) uint2 sKq[(HAS_QUAD && C0 == 1) ? (S_T * NI) : 1];
    __shared__ __align__(16) uint4 sK0_d[PAIR_ZT ? (S_T * NI) : 1];            // V12-8: zt-specialized (a1,b1),(2a2,2b2),(3a3,3b3)
    __shared__ __align__(16) uint4 sKp_p[(PAIR_ZT && HAS_DIR) ? (S_T * NI) : 1]; // V12-8: zt-specialized (p0,q0)..(p3,q3)
    __shared__ __align__(16) float4 sTail[FUSE_TAIL ? (S_T * NI) : 1];
    __shared__ int sMdTrig[FUSE_MD ? 3 : 1];
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    if constexpr (FUSE_MD) { if (tid < 3) sMdTrig[tid] = 0; }
    if constexpr (PAIR_ZT) {
        for (int k = tid; k < S_T * NI; k += 256) {
            const int k_zt = zt * NI + (k & (NI - 1));
            const uint2 ka = k0tab16[k], kb = k0tab16[k_zt];
            float a0, a1, a2, a3, b0, b1, b2, b3;
            unp_h2(ka.x, a0, a1); unp_h2(ka.y, a2, a3);
            unp_h2(kb.x, b0, b1); unp_h2(kb.y, b2, b3);
            sK0_d[k] = make_uint4(pk_h2(a1, b1), pk_h2(2.0f * a2, 2.0f * b2), pk_h2(3.0f * a3, 3.0f * b3), 0u);
            if constexpr (HAS_DIR) {
                const uint2 pa = k0ptab16[k], pb = k0ptab16[k_zt];
                float p0, p1, p2, p3, q0, q1, q2, q3;
                unp_h2(pa.x, p0, p1); unp_h2(pa.y, p2, p3);
                unp_h2(pb.x, q0, q1); unp_h2(pb.y, q2, q3);
                sKp_p[k] = make_uint4(pk_h2(p0, q0), pk_h2(p1, q1), pk_h2(p2, q2), pk_h2(p3, q3));
            }
        }
    } else if constexpr (FUSE_K0P_B) {
        for (int k = tid; k < S_T * NI; k += 256) {
            const uint2 a = k0tab16[k], b = k0ptab16[k];
            sK0p[k] = make_uint4(a.x, a.y, b.x, b.y);
        }
    } else {
        for (int k = tid; k < S_T * NI * C0; k += 256) sK0[k] = k0tab16[k];
        if constexpr (HAS_DIR) {
            for (int k = tid; k < S_T * NI * C0; k += 256) sKp[k] = k0ptab16[k];
        }
    }
    if constexpr (HAS_QUAD && C0 == 1) {
        for (int k = tid; k < S_T * NI; k += 256) sKq[k] = k0qtab16[k];
    }
    if constexpr (FUSE_TAIL) {
        for (int s = 0; s < S_T; ++s) {
            const int pa = min(zt, s), pb = max(zt, s);
            const float4* tp = ttab64 + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
            for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
        }
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    float et = 0.0f, ftx = 0.0f, fty = 0.0f, ftz = 0.0f;
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        float dsi[C0];
        float bix[HAS_DIR ? C0 : 1], biy[HAS_DIR ? C0 : 1], biz[HAS_DIR ? C0 : 1];
        float bqi[HAS_QUAD ? 5 : 1];
        if constexpr (HAS_DIR) {
            if constexpr (C0 == 4) {
                const uint4 di0 = __ldg(dSP0_16 + (size_t)i * 2 + 0);
                const uint4 di1 = __ldg(dSP0_16 + (size_t)i * 2 + 1);
                unp_h2(di0.x, bix[0], biy[0]); unp_h2(di0.y, biz[0], dsi[0]);
                unp_h2(di0.z, bix[1], biy[1]); unp_h2(di0.w, biz[1], dsi[1]);
                unp_h2(di1.x, bix[2], biy[2]); unp_h2(di1.y, biz[2], dsi[2]);
                unp_h2(di1.z, bix[3], biy[3]); unp_h2(di1.w, biz[3], dsi[3]);
            } else {
                const uint2 di = __ldg(reinterpret_cast<const uint2*>(dSP0_16) + i);
                unp_h2(di.x, bix[0], biy[0]); unp_h2(di.y, biz[0], dsi[0]);
            }
        } else {
#pragma unroll
            for (int c = 0; c < C0; ++c) dsi[c] = __ldg(dS0 + (size_t)i * C0 + c);
        }
        if constexpr (HAS_QUAD && C0 == 1) {
            const uint4 qi_u = __ldg(dSQ0_16 + i);
            float dum;
            unp_h2(qi_u.x, bqi[0], bqi[1]); unp_h2(qi_u.y, bqi[2], bqi[3]); unp_h2(qi_u.z, bqi[4], dum);
        }
        const int e0 = row0[i], e1 = row0[i + 1];
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il0 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const int sj = (int)__float_as_uint(pj.w);
            const float4 sv = sSh[eid & 31u];
            float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= k0_r02) continue;
            [[maybe_unused]] float cap_r = 0.0f;
            if constexpr (kWsStoCap) if (sto_cap) ws_sto_cap_fwd(zt, sj, sto_cap_w, vx, vy, vz, d2, cap_r);
            const float inv = __frcp_rn(d2 + k0_s0);
            const float t = (k0_A16 * d2) * inv;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            const int b_sj = (sj * NI + idx) * C0;
            const int b_zt = (zt * NI + idx) * C0;
            const bool same_sp = (sj == zt);
            float dGdu = 0.0f, k_dir = 0.0f, efx = 0.0f, efy = 0.0f, efz = 0.0f;
            if constexpr (HAS_DIR && C0 == 4) {
                const uint4 dj0 = __ldg(dSP0_16 + (size_t)j * 2 + 0);
                const uint4 dj1 = __ldg(dSP0_16 + (size_t)j * 2 + 1);
                float djx[4], djy[4], djz[4], djw[4];
                unp_h2(dj0.x, djx[0], djy[0]); unp_h2(dj0.y, djz[0], djw[0]);
                unp_h2(dj0.z, djx[1], djy[1]); unp_h2(dj0.w, djz[1], djw[1]);
                unp_h2(dj1.x, djx[2], djy[2]); unp_h2(dj1.y, djz[2], djw[2]);
                unp_h2(dj1.z, djx[3], djy[3]); unp_h2(dj1.w, djz[3], djw[3]);
                const uint4* ks_q = reinterpret_cast<const uint4*>(sK0 + b_sj);
                const uint4 ksq0 = ks_q[0], ksq1 = ks_q[1];
                const uint2 ks[4] = { make_uint2(ksq0.x, ksq0.y), make_uint2(ksq0.z, ksq0.w),
                                      make_uint2(ksq1.x, ksq1.y), make_uint2(ksq1.z, ksq1.w) };
                uint2 kz[4];
                if (!same_sp) {
                    const uint4* kz_q = reinterpret_cast<const uint4*>(sK0 + b_zt);
                    const uint4 kzq0 = kz_q[0], kzq1 = kz_q[1];
                    kz[0] = make_uint2(kzq0.x, kzq0.y); kz[1] = make_uint2(kzq0.z, kzq0.w);
                    kz[2] = make_uint2(kzq1.x, kzq1.y); kz[3] = make_uint2(kzq1.z, kzq1.w);
                }
                const uint4* ps_q = reinterpret_cast<const uint4*>(sKp + b_sj);
                const uint4 psq0 = ps_q[0], psq1 = ps_q[1];
                const uint2 ps[4] = { make_uint2(psq0.x, psq0.y), make_uint2(psq0.z, psq0.w),
                                      make_uint2(psq1.x, psq1.y), make_uint2(psq1.z, psq1.w) };
                uint2 pz[4];
                if (!same_sp) {
                    const uint4* pz_q = reinterpret_cast<const uint4*>(sKp + b_zt);
                    const uint4 pzq0 = pz_q[0], pzq1 = pz_q[1];
                    pz[0] = make_uint2(pzq0.x, pzq0.y); pz[1] = make_uint2(pzq0.z, pzq0.w);
                    pz[2] = make_uint2(pzq1.x, pzq1.y); pz[3] = make_uint2(pzq1.z, pzq1.w);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float a0, a1, a2, a3; unp_h2(ks[c].x, a0, a1); unp_h2(ks[c].y, a2, a3);
                    const float d1 = fmaf(f, fmaf(f, 3.0f * a3, 2.0f * a2), a1);
                    float d2v = d1;
                    if (!same_sp) {
                        float b0, b1, b2, b3; unp_h2(kz[c].x, b0, b1); unp_h2(kz[c].y, b2, b3);
                        d2v = fmaf(f, fmaf(f, 3.0f * b3, 2.0f * b2), b1);
                    }
                    dGdu = fmaf(dsi[c], d1, fmaf(djw[c], d2v, dGdu));
                    float p0, p1, p2, p3; unp_h2(ps[c].x, p0, p1); unp_h2(ps[c].y, p2, p3);
                    const float hps = fmaf(f, fmaf(f, fmaf(f, p3, p2), p1), p0);
                    const float dhps = fmaf(f, fmaf(f, 3.0f * p3, 2.0f * p2), p1);
                    float hpr = hps, dhpr = dhps;
                    if (!same_sp) {
                        float q0, q1, q2, q3; unp_h2(pz[c].x, q0, q1); unp_h2(pz[c].y, q2, q3);
                        hpr = fmaf(f, fmaf(f, fmaf(f, q3, q2), q1), q0);
                        dhpr = fmaf(f, fmaf(f, 3.0f * q3, 2.0f * q2), q1);
                    }
                    const float biv = bix[c] * vx + biy[c] * vy + biz[c] * vz;
                    const float bjv = djx[c] * vx + djy[c] * vy + djz[c] * vz;
                    efx = fmaf(hpr, djx[c], fmaf(-hps, bix[c], efx));
                    efy = fmaf(hpr, djy[c], fmaf(-hps, biy[c], efy));
                    efz = fmaf(hpr, djz[c], fmaf(-hps, biz[c], efz));
                    k_dir = fmaf(dhps, biv, fmaf(-dhpr, bjv, k_dir));
                }
            } else if constexpr (HAS_DIR && C0 == 1) {
                const uint2 dj = __ldg(reinterpret_cast<const uint2*>(dSP0_16) + j);
                float djx, djy, djz, djw;
                unp_h2(dj.x, djx, djy); unp_h2(dj.y, djz, djw);
                float d1, d2v, hps, hpr, dhps, dhpr;
                if constexpr (PAIR_ZT) {
                    // V12-8 (sm_80): Branchless zt-specialized SoA-paired k0' + kp + kp'
                    const uint4 kd = sK0_d[b_sj];
                    const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&kd.x));
                    const float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(&kd.y));
                    const float2 c3 = __half22float2(*reinterpret_cast<const __half2*>(&kd.z));
                    const uint4 kp = sKp_p[b_sj];
                    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&kp.x));
                    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&kp.y));
                    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&kp.z));
                    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&kp.w));
                    d1  = fmaf(f, fmaf(f, c3.x, c2.x), c1.x);
                    d2v = fmaf(f, fmaf(f, c3.y, c2.y), c1.y);
                    const float t2x = fmaf(p3.x, f, p2.x), t1x = fmaf(t2x, f, p1.x);
                    hps = fmaf(t1x, f, p0.x); dhps = fmaf(fmaf(p3.x, f, t2x), f, t1x);
                    const float t2y = fmaf(p3.y, f, p2.y), t1y = fmaf(t2y, f, p1.y);
                    hpr = fmaf(t1y, f, p0.y); dhpr = fmaf(fmaf(p3.y, f, t2y), f, t1y);
                } else {
                    // V13-2 (sm_100): Fused uint4 sK0p + skip !same_sp!
                    const uint4 kps = sK0p[b_sj];
                    float a0, a1, a2, a3, p0, p1, p2, p3;
                    unp_h2(kps.x, a0, a1); unp_h2(kps.y, a2, a3);
                    unp_h2(kps.z, p0, p1); unp_h2(kps.w, p2, p3);
                    d1 = fmaf(f, fmaf(f, 3.0f * a3, 2.0f * a2), a1);
                    const float t2p = fmaf(p3, f, p2), t1p = fmaf(t2p, f, p1);
                    hps = fmaf(t1p, f, p0); dhps = fmaf(fmaf(p3, f, t2p), f, t1p);
                    d2v = d1; hpr = hps; dhpr = dhps;
                    if (!same_sp) {
                        const uint4 kpz = sK0p[b_zt];
                        float b0, b1, b2, b3, q0, q1, q2, q3;
                        unp_h2(kpz.x, b0, b1); unp_h2(kpz.y, b2, b3);
                        unp_h2(kpz.z, q0, q1); unp_h2(kpz.w, q2, q3);
                        d2v = fmaf(f, fmaf(f, 3.0f * b3, 2.0f * b2), b1);
                        const float t2q = fmaf(q3, f, q2), t1q = fmaf(t2q, f, q1);
                        hpr = fmaf(t1q, f, q0); dhpr = fmaf(fmaf(q3, f, t2q), f, t1q);
                    }
                }
                dGdu = fmaf(dsi[0], d1, djw * d2v);
                const float biv = bix[0] * vx + biy[0] * vy + biz[0] * vz;
                const float bjv = djx * vx + djy * vy + djz * vz;
                efx = fmaf(hpr, djx, fmaf(-hps, bix[0], efx));
                efy = fmaf(hpr, djy, fmaf(-hps, biy[0], efy));
                efz = fmaf(hpr, djz, fmaf(-hps, biz[0], efz));
                k_dir = fmaf(dhps, biv, fmaf(-dhpr, bjv, k_dir));
            } else if constexpr (C0 == 4) {
                const float4 dj = __ldg(reinterpret_cast<const float4*>(dS0 + (size_t)j * 4));
                const float dja[4] = {dj.x, dj.y, dj.z, dj.w};
                const uint4* ks_q = reinterpret_cast<const uint4*>(sK0 + b_sj);
                const uint4 ksq0 = ks_q[0], ksq1 = ks_q[1];
                const uint2 ks[4] = { make_uint2(ksq0.x, ksq0.y), make_uint2(ksq0.z, ksq0.w),
                                      make_uint2(ksq1.x, ksq1.y), make_uint2(ksq1.z, ksq1.w) };
                uint2 kz[4];
                if (!same_sp) {
                    const uint4* kz_q = reinterpret_cast<const uint4*>(sK0 + b_zt);
                    const uint4 kzq0 = kz_q[0], kzq1 = kz_q[1];
                    kz[0] = make_uint2(kzq0.x, kzq0.y); kz[1] = make_uint2(kzq0.z, kzq0.w);
                    kz[2] = make_uint2(kzq1.x, kzq1.y); kz[3] = make_uint2(kzq1.z, kzq1.w);
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float a0, a1, a2, a3; unp_h2(ks[c].x, a0, a1); unp_h2(ks[c].y, a2, a3);
                    const float d1 = fmaf(f, fmaf(f, 3.0f * a3, 2.0f * a2), a1);
                    float d2v = d1;
                    if (!same_sp) {
                        float b0, b1, b2, b3; unp_h2(kz[c].x, b0, b1); unp_h2(kz[c].y, b2, b3);
                        d2v = fmaf(f, fmaf(f, 3.0f * b3, 2.0f * b2), b1);
                    }
                    dGdu = fmaf(dsi[c], d1, fmaf(dja[c], d2v, dGdu));
                }
            } else {
                const float dj = __ldg(dS0 + j);
                if constexpr (PAIR_ZT) {
                    const uint4 kd = sK0_d[b_sj];
                    const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&kd.x));
                    const float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(&kd.y));
                    const float2 c3 = __half22float2(*reinterpret_cast<const __half2*>(&kd.z));
                    const float d1  = fmaf(f, fmaf(f, c3.x, c2.x), c1.x);
                    const float d2v = fmaf(f, fmaf(f, c3.y, c2.y), c1.y);
                    dGdu = fmaf(dsi[0], d1, dj * d2v);
                } else {
                    const uint2 ks = sK0[b_sj];
                    float a0, a1, a2, a3; unp_h2(ks.x, a0, a1); unp_h2(ks.y, a2, a3);
                    const float d1 = fmaf(f, fmaf(f, 3.0f * a3, 2.0f * a2), a1);
                    float d2v = d1;
                    if (!same_sp) {
                        const uint2 kz = sK0[b_zt];
                        float b0, b1, b2, b3; unp_h2(kz.x, b0, b1); unp_h2(kz.y, b2, b3);
                        d2v = fmaf(f, fmaf(f, 3.0f * b3, 2.0f * b2), b1);
                    }
                    dGdu = fmaf(dsi[0], d1, dj * d2v);
                }
            }
            float tot_d = dGdu + k_dir;
            if constexpr (HAS_QUAD && C0 == 1) {
                const uint4 qj_u = __ldg(dSQ0_16 + j);
                float bqj[5], dum;
                unp_h2(qj_u.x, bqj[0], bqj[1]); unp_h2(qj_u.y, bqj[2], bqj[3]); unp_h2(qj_u.z, bqj[4], dum);
                const uint2 kqs = sKq[sj * NI + idx];
                float q0, q1, q2, q3; unp_h2(kqs.x, q0, q1); unp_h2(kqs.y, q2, q3);
                const float t2s = fmaf(q3, f, q2), t1s = fmaf(t2s, f, q1);
                const float hqs = fmaf(t1s, f, q0), dhqs = fmaf(fmaf(q3, f, t2s), f, t1s);
                float hqr = hqs, dhqr = dhqs;
                if (!same_sp) {
                    const uint2 kqz = sKq[zt * NI + idx];
                    float r0, r1, r2, r3; unp_h2(kqz.x, r0, r1); unp_h2(kqz.y, r2, r3);
                    const float t2r = fmaf(r3, f, r2), t1r = fmaf(t2r, f, r1);
                    hqr = fmaf(t1r, f, r0); dhqr = fmaf(fmaf(r3, f, t2r), f, t1r);
                }
                float s2[5]; ws_eval_s2(vx, vy, vz, s2);
                const float bi_s2 = fmaf(bqi[0], s2[0], fmaf(bqi[1], s2[1], fmaf(bqi[2], s2[2], fmaf(bqi[3], s2[3], bqi[4] * s2[4]))));
                const float bj_s2 = fmaf(bqj[0], s2[0], fmaf(bqj[1], s2[1], fmaf(bqj[2], s2[2], fmaf(bqj[3], s2[3], bqj[4] * s2[4]))));
                tot_d = fmaf(dhqs, bi_s2, fmaf(dhqr, bj_s2, tot_d));
                float qsum[5];
#pragma unroll
                for (int m = 0; m < 5; ++m) qsum[m] = fmaf(hqs, bqi[m], hqr * bqj[m]);
                float qgx = 0.0f, qgy = 0.0f, qgz = 0.0f;
                ws_add_s2_grad(qsum, vx, vy, vz, qgx, qgy, qgz);
                efx -= qgx; efy -= qgy; efz -= qgz;
            }
            const float k_ml = (k0_twoAs0_16 * (inv * inv)) * tot_d;
            efx = fmaf(-k_ml, vx, efx); efy = fmaf(-k_ml, vy, efy); efz = fmaf(-k_ml, vz, efz);
            if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, sj, sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
            fx += efx; fy += efy; fz += efz;
            if constexpr (FUSE_TAIL) {
                int idx_t = idx; float f_t = f, inv_t = inv;
                float vxp = vx, vyp = vy, vzp = vz;
                if constexpr (kWsStoCap) if (cap_r > 0.0f) {
                    const float d2_t = cap_r * cap_r;
                    inv_t = __frcp_rn(d2_t + k0_s0);
                    const float t_t = (k0_A16 * d2_t) * inv_t;
                    idx_t = min((int)t_t, NI - 1); f_t = t_t - (float)idx_t;
                    vxp = pi.x - pj.x + sv.x; vyp = pi.y - pj.y + sv.y; vzp = pi.z - pj.z + sv.z;
                }
                const float4 cc = sTail[sj * NI + idx_t];
                const float tv2 = fmaf(cc.w, f_t, cc.z), tv1 = fmaf(tv2, f_t, cc.y);
                const float V   = fmaf(tv1, f_t, cc.x);
                const float dV  = fmaf(fmaf(cc.w, f_t, tv2), f_t, tv1);
                et += 0.5f * V;
                const float kt = (k0_twoAs0_16 * (inv_t * inv_t)) * dV;
                fx = fmaf(-kt, vxp, fx); fy = fmaf(-kt, vyp, fy); fz = fmaf(-kt, vzp, fz);
            }
        }
        for (int off = 4; off > 0; off >>= 1) {
            fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
            fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
            fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
            if constexpr (FUSE_TAIL) et += __shfl_down_sync(0xffffffffu, et, off, 8);
        }
        if (ln == 0) {
            ftx = F[3 * i + 0] + fx; fty = F[3 * i + 1] + fy; ftz = F[3 * i + 2] + fz;
            if constexpr (!FUSE_MD) {
                F[3 * i + 0] = ftx; F[3 * i + 1] = fty; F[3 * i + 2] = ftz;
            }
            if constexpr (FUSE_TAIL) {
                if (!Eg_out) et_out[i] = et;
            }
        }
    }
    if constexpr (FUSE_TAIL) {
        if (Eg_out) {
            float e_lane = (active && ln == 0) ? et : 0.0f;
            for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
            __shared__ float sEt[8];
            if ((tid & 31) == 0) sEt[tid >> 5] = e_lane;
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sEt[w];
                atomicAdd(Eg_out, sum);
            }
        }
    }
#if CUDART_VERSION >= 12040
    if constexpr (FUSE_MD) {
        ws_md_verlet_epilogue(active && ln == 0, i, tid, zt, ftx, fty, ftz, md, sMdTrig);
    }
#endif
}

// Standalone Zero-Atomic LPA=8 Pair Tail (4 B/edge CSR + __shared__ spline, when tail_rc != r0)
template <int S_T, int NI, bool FUSE_MD = false>
__global__ void __launch_bounds__(256) k_ws_tail_lpa8(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ rowt, const uint32_t* __restrict__ ilt,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float4* __restrict__ ttab, float tail_rt2, float tail_idu,
    float* __restrict__ et_out, float* __restrict__ F, float* __restrict__ Eg_out = nullptr,
    WsMdFuse md = WsMdFuse{}) {
    __shared__ float4 sSh[32];
    __shared__ float4 sTail[S_T * NI];
    __shared__ int sMdTrig[FUSE_MD ? 3 : 1];
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    if constexpr (FUSE_MD) { if (tid < 3) sMdTrig[tid] = 0; }
    for (int s = 0; s < S_T; ++s) {
        const int pa = min(zt, s), pb = max(zt, s);
        const float4* tp = ttab + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
        for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
    }
    __syncthreads();
    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    float et = 0.0f;
    float ftx = 0.0f, fty = 0.0f, ftz = 0.0f;
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        const int e0 = rowt[i], e1 = rowt[i + 1];
        const float two_tidu = 2.0f * tail_idu;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(ilt + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const int sj = (int)__float_as_uint(pj.w);
            const float4 sv = sSh[eid & 31u];
            const float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            const float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= tail_rt2) continue;
            const float t = d2 * tail_idu;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            const float4 cc = sTail[sj * NI + idx];
            const float V = fmaf(f, fmaf(f, fmaf(f, cc.w, cc.z), cc.y), cc.x);
            const float dV = fmaf(f, fmaf(f, 3.0f * cc.w, 2.0f * cc.z), cc.y);
            et += 0.5f * V;
            const float k = two_tidu * dV;
            fx = fmaf(-k, vx, fx); fy = fmaf(-k, vy, fy); fz = fmaf(-k, vz, fz);
        }
        for (int off = 4; off > 0; off >>= 1) {
            fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
            fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
            fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
            et += __shfl_down_sync(0xffffffffu, et, off, 8);
        }
        if (ln == 0) {
            if (!Eg_out) et_out[i] = et;
            ftx = F[3 * i + 0] + fx; fty = F[3 * i + 1] + fy; ftz = F[3 * i + 2] + fz;
            if constexpr (!FUSE_MD) {
                F[3 * i + 0] = ftx; F[3 * i + 1] = fty; F[3 * i + 2] = ftz;
            }
        }
    }
    if (Eg_out && !FUSE_MD) {
        float e_lane = (active && ln == 0) ? et : 0.0f;
        for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
        __shared__ float sEt[8];
        if ((tid & 31) == 0) sEt[tid >> 5] = e_lane;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sEt[w];
            atomicAdd(Eg_out, sum);
        }
    }
#if CUDART_VERSION >= 12040
    if constexpr (FUSE_MD) {
        ws_md_verlet_epilogue(active && ln == 0, i, tid, zt, ftx, fty, ftz, md, sMdTrig);
    }
#endif
}

// =========================================================================
// SINGLE-PASS ZERO-ATOMIC LPA=8 B2-P KERNEL (Learned Charges & Dipoles!)
// 4 B/edge CSR + __shared__ u=r^2 splines -> 0 rsqrtf, 0 atomics, computes E2 + dSend + F in 1 sweep!
// Supports (CM, CV) in {(1,0), (2,1)} (s5n03 11.34, s5n04 10.57, s6n07..22!)
// =========================================================================
template <int CM, int CV, int NI, bool HAS_SW = true, bool PACK16 = false>
__global__ void __launch_bounds__(256, (CV > 0) ? 5 : 6) k_ws_b2p_lpa8(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row2, const uint32_t* __restrict__ il2,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const float4* __restrict__ b2ptab, float b2p_rc2, float b2p_idu, float scale,
    const float* __restrict__ xm_in, const float4* __restrict__ vs_in, const uint4* __restrict__ b2p16_in,
    const float* __restrict__ sw_in, const float* __restrict__ bez_in, const float* __restrict__ e0z,
    const float* __restrict__ Fzs,
    float* __restrict__ Eml, float* __restrict__ Eg_out,
    float* __restrict__ dXm_out, float4* __restrict__ dVs_out, float* __restrict__ F,
    bool sto_cap = false, float sto_cap_w = 0.10f) {
    constexpr int NTAB = CM + 3 * CV;
    __shared__ float4 sSh[32];
    __shared__ float4 sTab[NTAB * NI];
    __shared__ float sE0z;
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    for (int k = tid; k < NTAB * NI; k += 256) sTab[k] = b2ptab[k];
    if (tid == 0) sE0z = e0z ? e0z[zt] : 0.0f;
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    float e_atom = 0.0f;
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        const float swi = HAS_SW ? __ldg(sw_in + i) : 1.0f;
        float qi[CM];
        float4 vi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (PACK16 && CM == 2 && CV == 1) {
            const uint4 bi = __ldg(b2p16_in + i);
            float dum;
            unp_h2(bi.x, vi.x, vi.y); unp_h2(bi.y, vi.z, dum);
            unp_h2(bi.z, qi[0], qi[1]);
        } else {
            if constexpr (CM == 2) {
                const float2 qi2 = __ldg(reinterpret_cast<const float2*>(xm_in) + i);
                qi[0] = qi2.x; qi[1] = qi2.y;
            } else {
#pragma unroll
                for (int c = 0; c < CM; ++c) qi[c] = __ldg(xm_in + (size_t)i * CM + c);
            }
            if constexpr (CV > 0) vi = __ldg(vs_in + i);
        }
        const float half_sc = 0.5f * scale, two_idu = 2.0f * b2p_idu;
        const int e0 = row2[i], e1 = row2[i + 1];
        float e_acc = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
        float qb[CM] = {};
        float pbx = 0.0f, pby = 0.0f, pbz = 0.0f;
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il2 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const float4 sv = sSh[eid & 31u];
            float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= b2p_rc2) continue;
            [[maybe_unused]] float cap_r = 0.0f;
            if constexpr (kWsStoCap) if (sto_cap) ws_sto_cap_fwd(zt, (int)__float_as_uint(pj.w), sto_cap_w, vx, vy, vz, d2, cap_r);
            const float t = d2 * b2p_idu;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            const float we = HAS_SW ? (half_sc * (swi + __ldg(sw_in + j))) : scale;
            float qj[CM];
            float vjx = 0.0f, vjy = 0.0f, vjz = 0.0f;
            if constexpr (PACK16 && CM == 2 && CV == 1) {
                const uint4 bj = __ldg(b2p16_in + j);
                float dum;
                unp_h2(bj.x, vjx, vjy); unp_h2(bj.y, vjz, dum);
                unp_h2(bj.z, qj[0], qj[1]);
            } else {
                if constexpr (CM == 2) {
                    const float2 qj2 = __ldg(reinterpret_cast<const float2*>(xm_in) + j);
                    qj[0] = qj2.x; qj[1] = qj2.y;
                } else {
#pragma unroll
                    for (int c = 0; c < CM; ++c) qj[c] = __ldg(xm_in + (size_t)j * CM + c);
                }
                if constexpr (CV == 1) {
                    const float4 vj = __ldg(vs_in + j);
                    vjx = vj.x; vjy = vj.y; vjz = vj.z;
                }
            }
            float k_rad = 0.0f, gvx = 0.0f, gvy = 0.0f, gvz = 0.0f;
#pragma unroll
            for (int c = 0; c < CM; ++c) {
                const float4 cc = sTab[c * NI + idx];
                const float fss = fmaf(f, fmaf(f, fmaf(f, cc.w, cc.z), cc.y), cc.x);
                const float dfss = fmaf(f, fmaf(f, 3.0f * cc.w, 2.0f * cc.z), cc.y);
                e_acc = fmaf(fss, qi[c] * qj[c], e_acc);
                qb[c] = fmaf(we * fss, qj[c], qb[c]);
                k_rad = fmaf(dfss, qi[c] * qj[c], k_rad);
            }
            if constexpr (CV == 1) {
                const float qj0 = qj[0];
                const float4 csd = sTab[(CM + 0) * NI + idx];
                const float4 cd1 = sTab[(CM + 1) * NI + idx];
                const float4 cd2 = sTab[(CM + 2) * NI + idx];
                const float hsd  = fmaf(f, fmaf(f, fmaf(f, csd.w, csd.z), csd.y), csd.x);
                const float dhsd = fmaf(f, fmaf(f, 3.0f * csd.w, 2.0f * csd.z), csd.y);
                const float fd1  = fmaf(f, fmaf(f, fmaf(f, cd1.w, cd1.z), cd1.y), cd1.x);
                const float dfd1 = fmaf(f, fmaf(f, 3.0f * cd1.w, 2.0f * cd1.z), cd1.y);
                const float hd2  = fmaf(f, fmaf(f, fmaf(f, cd2.w, cd2.z), cd2.y), cd2.x);
                const float dhd2 = fmaf(f, fmaf(f, 3.0f * cd2.w, 2.0f * cd2.z), cd2.y);
                const float av = vi.x * vx + vi.y * vy + vi.z * vz;
                const float bv = vjx * vx + vjy * vy + vjz * vz;
                const float dp = vi.x * vjx + vi.y * vjy + vi.z * vjz;
                const float sdt = qi[0] * bv - qj0 * av;
                const float d2t = av * bv;
                e_acc += hsd * sdt + fd1 * dp + hd2 * d2t;
                qb[0] = fmaf(we * hsd, bv, qb[0]);
                const float cv_u = fmaf(hd2, bv, -hsd * qj0);
                pbx = fmaf(we, fmaf(cv_u, vx, fd1 * vjx), pbx);
                pby = fmaf(we, fmaf(cv_u, vy, fd1 * vjy), pby);
                pbz = fmaf(we, fmaf(cv_u, vz, fd1 * vjz), pbz);
                k_rad += dhsd * sdt + dfd1 * dp + dhd2 * d2t;
                const float c_pj = fmaf(hd2, av, hsd * qi[0]);
                gvx = fmaf(c_pj, vjx, cv_u * vi.x);
                gvy = fmaf(c_pj, vjy, cv_u * vi.y);
                gvz = fmaf(c_pj, vjz, cv_u * vi.z);
            }
            const float kr = two_idu * k_rad;
            float efx, efy, efz;
            if constexpr (HAS_SW) {
                efx = -we * fmaf(kr, vx, gvx); efy = -we * fmaf(kr, vy, gvy); efz = -we * fmaf(kr, vz, gvz);
            } else {
                efx = -kr * vx - gvx; efy = -kr * vy - gvy; efz = -kr * vz - gvz;
            }
            if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, (int)__float_as_uint(pj.w), sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
            fx += efx; fy += efy; fz += efz;
        }
        for (int off = 4; off > 0; off >>= 1) {
            e_acc += __shfl_down_sync(0xffffffffu, e_acc, off, 8);
            fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
            fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
            fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
#pragma unroll
            for (int c = 0; c < CM; ++c) qb[c] += __shfl_down_sync(0xffffffffu, qb[c], off, 8);
            if constexpr (CV == 1) {
                pbx += __shfl_down_sync(0xffffffffu, pbx, off, 8);
                pby += __shfl_down_sync(0xffffffffu, pby, off, 8);
                pbz += __shfl_down_sync(0xffffffffu, pbz, off, 8);
            }
        }
        if (ln == 0) {
            const float eml_tot = Eml[i] + half_sc * e_acc;
            if (Eg_out) e_atom = HAS_SW ? (swi * eml_tot + __ldg(bez_in + i) + sE0z) : (eml_tot + sE0z);
            else        Eml[i] = eml_tot;
            if constexpr (HAS_SW) {
                F[3 * i + 0] = Fzs[3 * i + 0] + fx;
                F[3 * i + 1] = Fzs[3 * i + 1] + fy;
                F[3 * i + 2] = Fzs[3 * i + 2] + fz;
            } else {
                F[3 * i + 0] = fx;
                F[3 * i + 1] = fy;
                F[3 * i + 2] = fz;
            }
#pragma unroll
            for (int c = 0; c < CM; ++c) dXm_out[(size_t)i * CM + c] = qb[c];
            if constexpr (CV == 1) dVs_out[i] = make_float4(pbx, pby, pbz, 0.0f);
        }
    }
    if (Eg_out) {
        float e_lane = (active && ln == 0) ? e_atom : 0.0f;
        for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
        __shared__ float sEg[8];
        if ((tid & 31) == 0) sEg[tid >> 5] = e_lane;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sEg[w];
            atomicAdd(Eg_out, sum);
        }
    }
}

// V23-K1: Arch-optimal B2-P spline caching (smem on sm_100 B200; L1 __ldg on sm_80 A100 / sm_120!)
#ifndef LOUPT_WS_B2P_LDG
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define LOUPT_WS_B2P_LDG 0
#else
#define LOUPT_WS_B2P_LDG 1
#endif
#endif
#if LOUPT_WS_B2P_LDG
#define B2P_T01(idx) __ldg(tab01 + (idx))
#define B2P_T23(idx) __ldg(tab23 + (idx))
#define B2P_T4(idx)  __ldg(tab4  + (idx))
#else
#define B2P_T01(idx) sT01[idx]
#define B2P_T23(idx) sT23[idx]
#define B2P_T4(idx)  sT4[idx]
#endif

// V13-5: Fast FP16 SoA-Paired B2-P Kernel (CM=1/2/4 CV=0 zero-smem reg path + CM=2 CV=1 FULL5 float4 sI4, Horner deriv, FFMA2 sm_100, optional FUSE_TAIL!)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define WS_B2P16_MINB ((CV > 0) ? ((HAS_SW && FUSE_TAIL) ? 4 : 5) : ((CM == 4 && FUSE_TAIL) ? 5 : 6))
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define WS_B2P16_MINB ((CV > 0) ? ((HAS_SW && FUSE_TAIL) ? 4 : 5) : ((CM == 4) ? (FUSE_TAIL ? 5 : 6) : ((CM == 2 && FUSE_TAIL) ? 6 : 8)))
#else
#define WS_B2P16_MINB ((CV > 0) ? ((HAS_SW && FUSE_TAIL) ? 4 : ((HAS_SW || FUSE_TAIL) ? 5 : 6)) : ((CM == 4) ? 6 : ((CM == 2 && FUSE_TAIL) ? 6 : 8)))
#endif
template <int CM, int CV, int NI, bool HAS_SW = true, bool PACK16 = false, bool FUSE_TAIL = false, int S_T = 3>
__global__ void __launch_bounds__(256, WS_B2P16_MINB) k_ws_b2p_lpa8_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row2, const uint32_t* __restrict__ il2,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint4* __restrict__ tab01, const uint4* __restrict__ tab23, const uint2* __restrict__ tab4,
    const uint2* __restrict__ ttab16,
    float b2p_rc2, float b2p_idu,
    const float* __restrict__ xm_in, const float4* __restrict__ vs_in, const uint4* __restrict__ b2p16_in,
    const float* __restrict__ sw_in, const float* __restrict__ bez_in, const float* __restrict__ e0z,
    const float* __restrict__ Fzs,
    float* __restrict__ Eml, float* __restrict__ et_out, float* __restrict__ Eg_out,
    float* __restrict__ dXm_out, float4* __restrict__ dVs_out, float* __restrict__ F,
    bool sto_cap = false, float sto_cap_w = 0.10f) {
    constexpr bool FULL5 = (CM == 2 && CV == 1);
    __shared__ float4 sSh[32];
#if !LOUPT_WS_B2P_LDG
    constexpr bool USE_T01 = FULL5 || (CM >= 2 && CV == 0);
    constexpr bool USE_T23 = FULL5 || (CM == 4 && CV == 0);
    constexpr bool USE_T4  = FULL5 || (CM == 1 && CV == 0);
    __shared__ __align__(16) uint4 sT01[USE_T01 ? NI : 1];
    __shared__ __align__(16) uint4 sT23[USE_T23 ? NI : 1];
    __shared__ __align__(8)  uint2 sT4[USE_T4 ? NI : 1];
    __shared__ __align__(8)  uint2 sTail[FUSE_TAIL ? (S_T * NI) : 1];
#else
    __shared__ const uint2* sTailPtr[FUSE_TAIL ? S_T : 1];
#endif
    __shared__ __align__(16) float4 sI4[FULL5 ? 32 : 1]; // V12-5: 1x LDS.128 (vix,viy,viz,qi0) + 1x LDS.32 (qi1), 0 bank conflicts!
    __shared__ float sI1[FULL5 ? 32 : 1];
    __shared__ float sE0z;
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
#if !LOUPT_WS_B2P_LDG
    if (tid < NI) {
        if constexpr (USE_T01) sT01[tid] = tab01[tid];
        if constexpr (USE_T23) sT23[tid] = tab23[tid];
        if constexpr (USE_T4)  sT4[tid]  = tab4[tid];
    }
    if constexpr (FUSE_TAIL) {
        for (int s = 0; s < S_T; ++s) {
            const int pa = min(zt, s), pb = max(zt, s);
            const uint2* tp = ttab16 + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
            for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
        }
    }
#else
    if constexpr (FUSE_TAIL) {
        if (tid < S_T) {
            const int pa = min(zt, tid), pb = max(zt, tid);
            sTailPtr[tid] = ttab16 + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
        }
    }
#endif
    if (tid == 0) sE0z = e0z ? e0z[zt] : 0.0f;
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    if constexpr (FULL5) {
        if (active && ln == 0) {
            float qi0 = 0.0f, qi1 = 0.0f, vix = 0.0f, viy = 0.0f, viz = 0.0f;
            if constexpr (PACK16) {
                const uint4 bi = __ldg(b2p16_in + i);
                float dum;
                unp_h2(bi.x, vix, viy); unp_h2(bi.y, viz, dum);
                unp_h2(bi.z, qi0, qi1);
            } else {
                const float2 qi2 = __ldg(reinterpret_cast<const float2*>(xm_in) + i);
                qi0 = qi2.x; qi1 = qi2.y;
                const float4 vi = __ldg(vs_in + i);
                vix = vi.x; viy = vi.y; viz = vi.z;
            }
            sI4[la] = make_float4(vix, viy, viz, qi0);
            sI1[la] = qi1;
        }
        __syncwarp();
    }
    float e_atom = 0.0f;
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        float qi0_reg = 0.0f, qi1_reg = 0.0f, qi2_reg = 0.0f, qi3_reg = 0.0f;
        if constexpr (!FULL5) {
            if constexpr (CM == 1) {
                qi0_reg = __ldg(xm_in + i);
            } else if constexpr (CM == 2) {
                const float2 q2 = __ldg(reinterpret_cast<const float2*>(xm_in) + i);
                qi0_reg = q2.x; qi1_reg = q2.y;
            } else {
                const float4 q4 = __ldg(reinterpret_cast<const float4*>(xm_in) + i);
                qi0_reg = q4.x; qi1_reg = q4.y; qi2_reg = q4.z; qi3_reg = q4.w;
            }
        }
        const float swi = HAS_SW ? __ldg(sw_in + i) : 1.0f;
        const float two_idu = 2.0f * b2p_idu;
        const int e0 = row2[i], e1 = row2[i + 1];
        float e_acc = 0.0f, e_tail = 0.0f, fx = 0.0f, fy = 0.0f, fz = 0.0f;
        float qb0 = 0.0f, qb1 = 0.0f, qb2 = 0.0f, qb3 = 0.0f;
        float pbx = 0.0f, pby = 0.0f, pbz = 0.0f;
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il2 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const float4 sv = sSh[eid & 31u];
            float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= b2p_rc2) continue;
            [[maybe_unused]] float cap_r = 0.0f;
            if constexpr (kWsStoCap) if (sto_cap) ws_sto_cap_fwd(zt, (int)__float_as_uint(pj.w), sto_cap_w, vx, vy, vz, d2, cap_r);
            const float t = d2 * b2p_idu;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            const float we = HAS_SW ? (0.5f * (swi + __ldg(sw_in + j))) : 1.0f;
            float qj0 = 0.0f, qj1 = 0.0f, qj2 = 0.0f, qj3 = 0.0f;
            float vjx = 0.0f, vjy = 0.0f, vjz = 0.0f;
            if constexpr (PACK16 && FULL5) {
                const uint4 bj = __ldg(b2p16_in + j);
                float dum;
                unp_h2(bj.x, vjx, vjy); unp_h2(bj.y, vjz, dum);
                unp_h2(bj.z, qj0, qj1);
            } else {
                if constexpr (CM == 4) {
                    const float4 qj4 = __ldg(reinterpret_cast<const float4*>(xm_in) + j);
                    qj0 = qj4.x; qj1 = qj4.y; qj2 = qj4.z; qj3 = qj4.w;
                } else if constexpr (CM == 2) {
                    const float2 qj2 = __ldg(reinterpret_cast<const float2*>(xm_in) + j);
                    qj0 = qj2.x; qj1 = qj2.y;
                } else {
                    qj0 = __ldg(xm_in + j);
                }
                if constexpr (CV == 1) {
                    const float4 vj = __ldg(vs_in + j);
                    vjx = vj.x; vjy = vj.y; vjz = vj.z;
                }
            }
            float k_rad = 0.0f, gvx = 0.0f, gvy = 0.0f, gvz = 0.0f;
            if constexpr (FULL5) {
                const float qi0_s = sI4[la].w, qi1_s = sI1[la];
                const uint4 u01 = B2P_T01(idx);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u01.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u01.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u01.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u01.w));
                float fss0, fss1, dfss0, dfss1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                const float2 f2 = make_float2(f, f);
                const float2 t2 = __ffma2_rn(a3, f2, a2);
                const float2 t1 = __ffma2_rn(t2, f2, a1);
                const float2 v  = __ffma2_rn(t1, f2, a0);
                const float2 dv = __ffma2_rn(__ffma2_rn(a3, f2, t2), f2, t1);
                fss0 = v.x; fss1 = v.y; dfss0 = dv.x; dfss1 = dv.y;
#else
                const float t2x = fmaf(a3.x, f, a2.x), t1x = fmaf(t2x, f, a1.x);
                fss0 = fmaf(t1x, f, a0.x); dfss0 = fmaf(fmaf(a3.x, f, t2x), f, t1x);
                const float t2y = fmaf(a3.y, f, a2.y), t1y = fmaf(t2y, f, a1.y);
                fss1 = fmaf(t1y, f, a0.y); dfss1 = fmaf(fmaf(a3.y, f, t2y), f, t1y);
#endif
                const float qq0 = qi0_s * qj0, qq1 = qi1_s * qj1;
                e_acc = fmaf(fss1, qq1, fmaf(fss0, qq0, e_acc));
                k_rad = fmaf(dfss1, qq1, dfss0 * qq0);
                if constexpr (HAS_SW) {
                    qb0 = fmaf(we * fss0, qj0, qb0);
                    qb1 = fmaf(we * fss1, qj1, qb1);
                } else {
                    qb0 = fmaf(fss0, qj0, qb0);
                    qb1 = fmaf(fss1, qj1, qb1);
                }

                const uint4 u23 = B2P_T23(idx);
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u23.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u23.y));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u23.z));
                const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&u23.w));
                float hsd, fd1, dhsd, dfd1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                const float2 s2 = __ffma2_rn(b3, f2, b2);
                const float2 s1 = __ffma2_rn(s2, f2, b1);
                const float2 sv2 = __ffma2_rn(s1, f2, b0);
                const float2 sdv = __ffma2_rn(__ffma2_rn(b3, f2, s2), f2, s1);
                hsd = sv2.x; fd1 = sv2.y; dhsd = sdv.x; dfd1 = sdv.y;
#else
                const float s2x = fmaf(b3.x, f, b2.x), s1x = fmaf(s2x, f, b1.x);
                hsd = fmaf(s1x, f, b0.x); dhsd = fmaf(fmaf(b3.x, f, s2x), f, s1x);
                const float s2y = fmaf(b3.y, f, b2.y), s1y = fmaf(s2y, f, b1.y);
                fd1 = fmaf(s1y, f, b0.y); dfd1 = fmaf(fmaf(b3.y, f, s2y), f, s1y);
#endif
                const uint2 u4 = B2P_T4(idx);
                float c0, c1, c2, c3;
                unp_h2(u4.x, c0, c1); unp_h2(u4.y, c2, c3);
                const float d2t_h = fmaf(c3, f, c2), d1t_h = fmaf(d2t_h, f, c1);
                const float hd2  = fmaf(d1t_h, f, c0);
                const float dhd2 = fmaf(fmaf(c3, f, d2t_h), f, d1t_h);

                const float4 i4 = sI4[la];
                const float av = i4.x * vx + i4.y * vy + i4.z * vz;
                const float bv = vjx * vx + vjy * vy + vjz * vz;
                const float dp = i4.x * vjx + i4.y * vjy + i4.z * vjz;
                const float sdt = qi0_s * bv - qj0 * av;
                const float d2t = av * bv;
                e_acc = fmaf(hd2, d2t, fmaf(fd1, dp, fmaf(hsd, sdt, e_acc)));
                k_rad = fmaf(dhd2, d2t, fmaf(dfd1, dp, fmaf(dhsd, sdt, k_rad)));
                const float cv_u = fmaf(hd2, bv, -hsd * qj0);
                if constexpr (HAS_SW) {
                    qb0 = fmaf(we * hsd, bv, qb0);
                    pbx = fmaf(we, fmaf(cv_u, vx, fd1 * vjx), pbx);
                    pby = fmaf(we, fmaf(cv_u, vy, fd1 * vjy), pby);
                    pbz = fmaf(we, fmaf(cv_u, vz, fd1 * vjz), pbz);
                } else {
                    qb0 = fmaf(hsd, bv, qb0);
                    pbx = fmaf(cv_u, vx, fmaf(fd1, vjx, pbx));
                    pby = fmaf(cv_u, vy, fmaf(fd1, vjy, pby));
                    pbz = fmaf(cv_u, vz, fmaf(fd1, vjz, pbz));
                }
                const float c_pj = fmaf(hd2, av, hsd * qi0_s);
                gvx = fmaf(c_pj, vjx, cv_u * i4.x);
                gvy = fmaf(c_pj, vjy, cv_u * i4.y);
                gvz = fmaf(c_pj, vjz, cv_u * i4.z);
            } else if constexpr (CM >= 2 && CV == 0) {
                const uint4 u01 = B2P_T01(idx);
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u01.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u01.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u01.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u01.w));
                float fss0, fss1, dfss0, dfss1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                const float2 f2 = make_float2(f, f);
                const float2 t2 = __ffma2_rn(a3, f2, a2);
                const float2 t1 = __ffma2_rn(t2, f2, a1);
                const float2 v  = __ffma2_rn(t1, f2, a0);
                const float2 dv = __ffma2_rn(__ffma2_rn(a3, f2, t2), f2, t1);
                fss0 = v.x; fss1 = v.y; dfss0 = dv.x; dfss1 = dv.y;
#else
                const float t2x = fmaf(a3.x, f, a2.x), t1x = fmaf(t2x, f, a1.x);
                fss0 = fmaf(t1x, f, a0.x); dfss0 = fmaf(fmaf(a3.x, f, t2x), f, t1x);
                const float t2y = fmaf(a3.y, f, a2.y), t1y = fmaf(t2y, f, a1.y);
                fss1 = fmaf(t1y, f, a0.y); dfss1 = fmaf(fmaf(a3.y, f, t2y), f, t1y);
#endif
                const float qq0 = qi0_reg * qj0, qq1 = qi1_reg * qj1;
                e_acc = fmaf(fss1, qq1, fmaf(fss0, qq0, e_acc));
                k_rad = fmaf(dfss1, qq1, dfss0 * qq0);
                qb0 = HAS_SW ? fmaf(we * fss0, qj0, qb0) : fmaf(fss0, qj0, qb0);
                qb1 = HAS_SW ? fmaf(we * fss1, qj1, qb1) : fmaf(fss1, qj1, qb1);
                if constexpr (CM == 4) {
                    const uint4 u23 = B2P_T23(idx);
                    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u23.x));
                    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u23.y));
                    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u23.z));
                    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&u23.w));
                    float fss2, fss3, dfss2, dfss3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                    const float2 s2 = __ffma2_rn(b3, f2, b2);
                    const float2 s1 = __ffma2_rn(s2, f2, b1);
                    const float2 sv2 = __ffma2_rn(s1, f2, b0);
                    const float2 sdv = __ffma2_rn(__ffma2_rn(b3, f2, s2), f2, s1);
                    fss2 = sv2.x; fss3 = sv2.y; dfss2 = sdv.x; dfss3 = sdv.y;
#else
                    const float s2x = fmaf(b3.x, f, b2.x), s1x = fmaf(s2x, f, b1.x);
                    fss2 = fmaf(s1x, f, b0.x); dfss2 = fmaf(fmaf(b3.x, f, s2x), f, s1x);
                    const float s2y = fmaf(b3.y, f, b2.y), s1y = fmaf(s2y, f, b1.y);
                    fss3 = fmaf(s1y, f, b0.y); dfss3 = fmaf(fmaf(b3.y, f, s2y), f, s1y);
#endif
                    const float qq2 = qi2_reg * qj2, qq3 = qi3_reg * qj3;
                    e_acc = fmaf(fss3, qq3, fmaf(fss2, qq2, e_acc));
                    k_rad = fmaf(dfss3, qq3, fmaf(dfss2, qq2, k_rad));
                    qb2 = HAS_SW ? fmaf(we * fss2, qj2, qb2) : fmaf(fss2, qj2, qb2);
                    qb3 = HAS_SW ? fmaf(we * fss3, qj3, qb3) : fmaf(fss3, qj3, qb3);
                }
            } else {
                const uint2 u4 = B2P_T4(idx);
                float c0, c1, c2, c3;
                unp_h2(u4.x, c0, c1); unp_h2(u4.y, c2, c3);
                const float t2 = fmaf(c3, f, c2), t1 = fmaf(t2, f, c1);
                const float fss  = fmaf(t1, f, c0);
                const float dfss = fmaf(fmaf(c3, f, t2), f, t1);
                const float qq0 = qi0_reg * qj0;
                e_acc = fmaf(fss, qq0, e_acc);
                k_rad = dfss * qq0;
                qb0 = HAS_SW ? fmaf(we * fss, qj0, qb0) : fmaf(fss, qj0, qb0);
            }
            const float kr = two_idu * k_rad;
            float efx, efy, efz;
            if constexpr (HAS_SW) {
                efx = -we * fmaf(kr, vx, gvx);
                efy = -we * fmaf(kr, vy, gvy);
                efz = -we * fmaf(kr, vz, gvz);
            } else {
                efx = -kr * vx - gvx;
                efy = -kr * vy - gvy;
                efz = -kr * vz - gvz;
            }
            if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, (int)__float_as_uint(pj.w), sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
            fx += efx; fy += efy; fz += efz;
            if constexpr (FUSE_TAIL) {
                const int sj = (int)__float_as_uint(pj.w);
                int idx_t = idx; float f_t = f, vxp = vx, vyp = vy, vzp = vz;
                if constexpr (kWsStoCap) if (cap_r > 0.0f) {
                    const float tt_t = (cap_r * cap_r) * b2p_idu;
                    idx_t = min((int)tt_t, NI - 1); f_t = tt_t - (float)idx_t;
                    vxp = pi.x - pj.x + sv.x; vyp = pi.y - pj.y + sv.y; vzp = pi.z - pj.z + sv.z;
                }
#if LOUPT_WS_B2P_LDG
                const uint2 tc = __ldg(sTailPtr[sj] + idx_t);
#else
                const uint2 tc = sTail[sj * NI + idx_t];
#endif
                float t0, t1, t2, t3;
                unp_h2(tc.x, t0, t1); unp_h2(tc.y, t2, t3);
                const float tv2 = fmaf(t3, f_t, t2), tv1 = fmaf(tv2, f_t, t1);
                const float V   = fmaf(tv1, f_t, t0);
                const float dV  = fmaf(fmaf(t3, f_t, tv2), f_t, tv1);
                e_tail += 0.5f * V;
                const float kt = two_idu * dV;
                fx = fmaf(-kt, vxp, fx); fy = fmaf(-kt, vyp, fy); fz = fmaf(-kt, vzp, fz);
            }
        }
        for (int off = 4; off > 0; off >>= 1) {
            e_acc += __shfl_down_sync(0xffffffffu, e_acc, off, 8);
            if constexpr (FUSE_TAIL) e_tail += __shfl_down_sync(0xffffffffu, e_tail, off, 8);
            fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
            fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
            fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
            qb0 += __shfl_down_sync(0xffffffffu, qb0, off, 8);
            if constexpr (CM >= 2) qb1 += __shfl_down_sync(0xffffffffu, qb1, off, 8);
            if constexpr (CM == 4) {
                qb2 += __shfl_down_sync(0xffffffffu, qb2, off, 8);
                qb3 += __shfl_down_sync(0xffffffffu, qb3, off, 8);
            }
            if constexpr (CV == 1) {
                pbx += __shfl_down_sync(0xffffffffu, pbx, off, 8);
                pby += __shfl_down_sync(0xffffffffu, pby, off, 8);
                pbz += __shfl_down_sync(0xffffffffu, pbz, off, 8);
            }
        }
        if (ln == 0) {
            const float eml_tot = Eml[i] + 0.5f * e_acc;
            if (Eg_out) e_atom = (HAS_SW ? (swi * eml_tot + __ldg(bez_in + i)) : eml_tot) + sE0z + (FUSE_TAIL ? e_tail : 0.0f);
            else {
                Eml[i] = eml_tot;
                if constexpr (FUSE_TAIL) et_out[i] = e_tail;
            }
            if constexpr (HAS_SW) {
                F[3 * i + 0] = Fzs[3 * i + 0] + fx;
                F[3 * i + 1] = Fzs[3 * i + 1] + fy;
                F[3 * i + 2] = Fzs[3 * i + 2] + fz;
            } else {
                F[3 * i + 0] = fx;
                F[3 * i + 1] = fy;
                F[3 * i + 2] = fz;
            }
            if constexpr (CM == 4) {
                reinterpret_cast<float4*>(dXm_out)[i] = make_float4(qb0, qb1, qb2, qb3);
            } else if constexpr (CM == 2) {
                reinterpret_cast<float2*>(dXm_out)[i] = make_float2(qb0, qb1);
            } else {
                dXm_out[i] = qb0;
            }
            if constexpr (CV == 1) dVs_out[i] = make_float4(pbx, pby, pbz, 0.0f);
        }
    }
    if (Eg_out) {
        float e_lane = (active && ln == 0) ? e_atom : 0.0f;
        for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
        __shared__ float sEg[8];
        if ((tid & 31) == 0) sEg[tid >> 5] = e_lane;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += sEg[w];
            atomicAdd(Eg_out, sum);
        }
    }
}

// =========================================================================
// V15: Zero-Atomic LPA=8 B2-R (Schur-Polar / QMP-2H, o.var==7) Forward & Backward!
//   - Pass 1 (k_ws_b2r_fwd_f16): values-only FP16 SoA splines (0 rsqrtf!) -> 8-lane-parallel
//     MLP2 (H2>0) or quadratic susceptibility (H2==0) -> Eml/Eg, dHh16, rbar_q/z, dsend_dir!
//   - Pass 2 (k_ws_b2r_bwd_f16): symmetrized pair force + optional FUSE_TAIL + sender adjoints
//     -> F, et_out/Eg, dsend_q, dsend_vz (0 atomics on F!). For (CM=2,CV=1), packs send+rbar into 20 B/j!
// =========================================================================
// V24b-K1: Arch-optimal B2-R spline math: __hfma2 wins -2.0..-2.3% on sm_80 (A100) & -6% on sm_120, FP32 wins -0.025 ns on sm_100 (B200)!
#ifndef LOUPT_WS_B2R_H2
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define LOUPT_WS_B2R_H2 0
#else
#define LOUPT_WS_B2R_H2 1
#endif
#endif
WS_DEV float2 ws_sp2_val(const uint4 u, float f) {
#if LOUPT_WS_B2R_H2
    const __half2 fh = __float2half2_rn(f);
    const __half2 a0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 a1 = *reinterpret_cast<const __half2*>(&u.y);
    const __half2 a2 = *reinterpret_cast<const __half2*>(&u.z);
    const __half2 a3 = *reinterpret_cast<const __half2*>(&u.w);
    return __half22float2(__hfma2(__hfma2(__hfma2(a3, fh, a2), fh, a1), fh, a0));
#else
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    const float2 f2 = make_float2(f, f);
    return f2_fma(f2_fma(f2_fma(a3, f2, a2), f2, a1), f2, a0);
#endif
}
WS_DEV void ws_sp2_vd(const uint4 u, float f, float2& v, float2& dv) {
#if LOUPT_WS_B2R_H2
    const __half2 fh = __float2half2_rn(f);
    const __half2 a0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 a1 = *reinterpret_cast<const __half2*>(&u.y);
    const __half2 a2 = *reinterpret_cast<const __half2*>(&u.z);
    const __half2 a3 = *reinterpret_cast<const __half2*>(&u.w);
    const __half2 t2 = __hfma2(a3, fh, a2);
    const __half2 t1 = __hfma2(t2, fh, a1);
    v  = __half22float2(__hfma2(t1, fh, a0));
    dv = __half22float2(__hfma2(__hfma2(a3, fh, t2), fh, t1));
#else
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
    const float2 f2 = make_float2(f, f);
    const float2 t2 = f2_fma(a3, f2, a2);
    const float2 t1 = f2_fma(t2, f2, a1);
    v  = f2_fma(t1, f2, a0);
    dv = f2_fma(f2_fma(a3, f2, t2), f2, t1);
#endif
}
WS_DEV float ws_sp1_val(const uint2 u, float f) {
    float c0, c1, c2, c3;
    unp_h2(u.x, c0, c1); unp_h2(u.y, c2, c3);
    return fmaf(fmaf(fmaf(c3, f, c2), f, c1), f, c0);
}
WS_DEV void ws_sp1_vd(const uint2 u, float f, float& v, float& dv) {
    float c0, c1, c2, c3;
    unp_h2(u.x, c0, c1); unp_h2(u.y, c2, c3);
    const float t2 = fmaf(c3, f, c2), t1 = fmaf(t2, f, c1);
    v  = fmaf(t1, f, c0);
    dv = fmaf(fmaf(c3, f, t2), f, t1);
}

// V16-B2: Split B2-R Pass 1 into (1a) pure high-occupancy 8-blk/SM edge gather (single-uint4 send for CM=2,CV=1
// + coalesced SoA b2r_f) and (1b) 1-thread/atom 100%-coalesced zero-shuffle MLP / Schur-Polar readout!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ >= 1200)
#define WS_B2RG_MINB (((CQ > 0 && CM > 2 && B2R_DQ) || (EFG_CT > 0 && (CM > 2 || CV == 2))) ? 3 : (((CQ > 0 || EFG_CT > 0) && (CM > 2 || B2R_DQ || EFG_CT > 0)) ? 4 : ((CV == 2 || CQ > 0) ? 5 : 6)))
#else
#define WS_B2RG_MINB (((CQ > 0 && CM > 2 && B2R_DQ) || (EFG_CT > 0 && (CM > 2 || CV == 2)) || (CM > 2 && CV == 2)) ? 3 : (((CQ > 0 || EFG_CT > 0) && (CM > 2 || B2R_DQ || EFG_CT > 0)) ? 4 : ((CV == 2 || CQ > 0) ? 6 : 8)))
#endif
#ifndef WS_B2RB_MINB_CV2
#define WS_B2RB_MINB_CV2 3
#endif
#define WS_B2RB_MINB ((((CM > 2 && CV == 2)) || (CQ > 0 && (CM > 2 || B2R_DQ || B2R_SP)) || (EFG_CT >= 2 || (EFG_CT > 0 && CM > 2))) ? 2 : ((CV == 2 || CQ > 0 || EFG_CT > 0 || (CV == 1 && B2R_SP)) ? WS_B2RB_MINB_CV2 : ((CV == 1) ? 4 : 5)))

// V23-K1: Arch-optimal split B2-R spline caching:
//   gather: __ldg on sm_100+ (-0.04 ns B200, -19% 5060 Ti), smem on sm_80 (-0.16..-0.23 ns A100-80GB!)
//   bwd:    smem on sm_100 (-0.09..-0.12 ns B200!), __ldg on sm_80/sm_120 (-0.03 ns A100!)
#ifndef LOUPT_WS_B2RG_LDG
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define LOUPT_WS_B2RG_LDG 1
#else
#define LOUPT_WS_B2RG_LDG 0
#endif
#endif
#ifndef LOUPT_WS_B2RB_LDG
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define LOUPT_WS_B2RB_LDG 0
#else
#define LOUPT_WS_B2RB_LDG 1
#endif
#endif

template <int CM, int CV, int NI, bool B2R_SP = false, int CQ = 0, int S_T = 3, bool B2R_DQ = false, int EFG_CT = 0>
__global__ void __launch_bounds__(256, WS_B2RG_MINB) k_ws_b2r_gather_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row2, const uint32_t* __restrict__ il2,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ send_Q,
    WsWeights W, float4* __restrict__ b2r_f_out,
    const int* __restrict__ b2r_near = nullptr) {
    constexpr bool USE_EFG = (CQ == 0 && EFG_CT > 0);
    constexpr int  CT      = (CQ > 0) ? CQ : EFG_CT;
    constexpr bool USE_SMEM_T = (!LOUPT_WS_B2RG_LDG) && (!(B2R_SP && CV == 2 && (CQ == 1 || USE_EFG) && S_T == 3));
    constexpr int  NS_T    = B2R_SP ? S_T : 1;
    constexpr bool USE_T23 = (CM == 4) || (CV == 1);
    constexpr bool USE_T45 = (CV == 2) || (CM == 4 && CV == 1);
    constexpr bool USE_CV2 = (CV == 2);
    constexpr bool USE_CV1 = (CV == 1);
    constexpr bool USE_CQ1 = (CQ == 1);
    constexpr bool USE_SQ  = (CQ == 1 || USE_EFG);
    constexpr bool USE_DQ  = (B2R_DQ && CQ == 1 && CV >= 1);
    constexpr bool USE_DQ0 = USE_DQ || (USE_EFG && CV >= 1);
    constexpr bool USE_DQ1 = (USE_EFG && CV == 2);
    __shared__ float4 sSh[32];
    __shared__ int sPairOff[(B2R_SP && !USE_SMEM_T) ? S_T : 1];
    __shared__ __align__(16) uint4 sT01[USE_SMEM_T ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT23[(USE_SMEM_T && USE_T23) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT45[(USE_SMEM_T && USE_T45) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT67[(USE_SMEM_T && USE_CV2) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT89[(USE_SMEM_T && USE_CV2) ? (NS_T * NI) : 1];
    __shared__ __align__(8)  uint2 sTu2[(USE_SMEM_T && USE_CV1) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sTq01[(USE_SMEM_T && USE_SQ) ? (NS_T * NI) : 1];
    __shared__ __align__(8)  uint2 sTqu2[(USE_SMEM_T && USE_CQ1) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sTdq[(USE_SMEM_T && USE_DQ0) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sTdq1[(USE_SMEM_T && USE_DQ1) ? (NS_T * NI) : 1];
    __shared__ __align__(16) float4 sO0[32];
    __shared__ __align__(16) float4 sO1[(CV >= 1 || CT > 0) ? 32 : 1];
    __shared__ __align__(16) float4 sO2[((CM == 4 && CV == 2) || (CV == 1 && CT > 0) || (CM == 2 && CV == 2 && EFG_CT == 2)) ? 32 : 1];
    __shared__ __align__(16) float4 sO3[((CV == 2 && CT > 0) || (CM == 2 && CV == 1 && EFG_CT == 2)) ? 32 : 1];
    __shared__ __align__(16) float4 sO4[(CV == 2 && EFG_CT == 2) ? 32 : 1];
    __shared__ uint8_t sAct[32];
    const int tid = threadIdx.x;
    if (tid < 32) sSh[tid] = sh_in[tid];
    if constexpr (USE_SMEM_T) {
        const int zt = B2R_SP ? blk_z[blockIdx.x >> 2] : 0;
        for (int s = 0; s < NS_T; ++s) {
            const int p_off = B2R_SP ? ((W.b2r_sp == 2 ? (zt * S_T + s) : (min(zt, s) * S_T - min(zt, s) * (min(zt, s) - 1) / 2 + (max(zt, s) - min(zt, s)))) * NI) : 0;
            if (tid < NI) {
                sT01[s * NI + tid] = W.b2rtab16_01[p_off + tid];
                if constexpr (USE_T23) sT23[s * NI + tid] = W.b2rtab16_23[p_off + tid];
                if constexpr (USE_T45) sT45[s * NI + tid] = W.b2rtab16_45[p_off + tid];
                if constexpr (USE_CV2) {
                    sT67[s * NI + tid] = W.b2rtab16_67[p_off + tid];
                    sT89[s * NI + tid] = W.b2rtab16_89[p_off + tid];
                }
                if constexpr (USE_CV1) sTu2[s * NI + tid] = W.b2rtab16_u2[p_off + tid];
                if constexpr (USE_SQ)  sTq01[s * NI + tid] = W.b2rtab16_q01[p_off + tid];
                if constexpr (USE_CQ1) sTqu2[s * NI + tid] = W.b2rtab16_qu2[p_off + tid];
                if constexpr (USE_DQ0) sTdq[s * NI + tid]  = W.b2rtab16_dq[p_off + tid];
                if constexpr (USE_DQ1) sTdq1[s * NI + tid] = W.b2rtab16_dq1[p_off + tid];
            }
        }
    } else if constexpr (B2R_SP) {
        const int zt = blk_z[blockIdx.x >> 2];
        if (tid < S_T) {
            const int pa = min(zt, tid), pb = max(zt, tid);
            sPairOff[tid] = ((W.b2r_sp == 2) ? (zt * S_T + tid) : (pa * S_T - pa * (pa - 1) / 2 + (pb - pa))) * NI;
        }
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    [[maybe_unused]] const int zt_cap = (kWsStoCap && W.sto_cap) ? blk_z[blockIdx.x >> 2] : 0;

    float ph[CM] = {};
    float Ex[CV > 0 ? CV : 1] = {}, Ey[CV > 0 ? CV : 1] = {}, Ez[CV > 0 ? CV : 1] = {};
    float Tv[CT > 0 ? CT : 1][5] = {};
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        const int e0 = row2[i], e1 = b2r_near ? min(row2[i + 1], e0 + __ldg(b2r_near + i)) : row2[i + 1];
        const float rc2_sq = W.b2r_rc2, idu = W.b2r_idu;
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il2 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const float4 sv = sSh[eid & 31u];
            float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= rc2_sq) continue;
            if constexpr (kWsStoCap) if (W.sto_cap) {
                float cr;
                ws_sto_cap_fwd(zt_cap, (int)__float_as_uint(pj.w), W.sto_cap_w, vx, vy, vz, d2, cr);
            }
            const float t = d2 * idu;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            const int sj = B2R_SP ? (int)__float_as_uint(pj.w) : 0;
            const int tidx = B2R_SP ? (USE_SMEM_T ? (sj * NI + idx) : (sPairOff[sj] + idx)) : idx;
            const uint4 sq = __ldg(send_q + ((CQ == 1) ? ((size_t)2 * j) : (size_t)j));
            const uint4 qQu = (CQ == 1) ? __ldg(send_q + (size_t)2 * j + 1) : make_uint4(0u, 0u, 0u, 0u);
            float qj0, qj1;
            unp_h2(sq.x, qj0, qj1);
            const uint4 u01 = USE_SMEM_T ? sT01[tidx] : __ldg(W.b2rtab16_01 + tidx);
            const float2 f01 = ws_sp2_val(u01, f);
            ph[0] = fmaf(f01.x, qj0, ph[0]);
            ph[1] = fmaf(f01.y, qj1, ph[1]);
            if constexpr (CM == 4) {
                float qj2, qj3;
                unp_h2(sq.y, qj2, qj3);
                const uint4 u23 = USE_SMEM_T ? sT23[tidx] : __ldg(W.b2rtab16_23 + tidx);
                const float2 f23 = ws_sp2_val(u23, f);
                ph[2] = fmaf(f23.x, qj2, ph[2]);
                ph[3] = fmaf(f23.y, qj3, ph[3]);
            }
            float pjx0_sv = 0.0f, pjy0_sv = 0.0f, pjz0_sv = 0.0f, bv0_sv = 0.0f;
            float pjx1_sv = 0.0f, pjy1_sv = 0.0f, pjz1_sv = 0.0f, bv1_sv = 0.0f;
            if constexpr (CV == 1) {
                float pjx, pjy, pjz, dum;
                unp_h2(sq.z, pjx, dum); unp_h2(sq.w, pjy, dum);
                unp_h2((CM == 2) ? sq.y : ((CQ == 1) ? qQu.w : __ldg(send_vz + j)), pjz, dum);
                const uint4 u23 = (CM == 4)
                    ? (USE_SMEM_T ? sT45[tidx] : __ldg(W.b2rtab16_45 + tidx))
                    : (USE_SMEM_T ? sT23[tidx] : __ldg(W.b2rtab16_23 + tidx));
                const uint2 uu2 = USE_SMEM_T ? sTu2[tidx] : __ldg(W.b2rtab16_u2 + tidx);
                const float2 f23 = ws_sp2_val(u23, f);
                const float hsd = f23.x, fd1 = f23.y;
                const float hd2 = ws_sp1_val(uu2, f);
                const float bv = pjx * vx + pjy * vy + pjz * vz;
                pjx0_sv = pjx; pjy0_sv = pjy; pjz0_sv = pjz; bv0_sv = bv;
                ph[0] = fmaf(hsd, bv, ph[0]);
                const float cu = fmaf(hd2, bv, -hsd * qj0);
                Ex[0] = fmaf(cu, vx, fmaf(fd1, pjx, Ex[0]));
                Ey[0] = fmaf(cu, vy, fmaf(fd1, pjy, Ey[0]));
                Ez[0] = fmaf(cu, vz, fmaf(fd1, pjz, Ez[0]));
            } else if constexpr (CV == 2) {
                float pjx0, pjx1, pjy0, pjy1, pjz0, pjz1;
                unp_h2(sq.z, pjx0, pjx1); unp_h2(sq.w, pjy0, pjy1);
                unp_h2((CM == 2) ? sq.y : ((CQ == 1) ? qQu.w : __ldg(send_vz + j)), pjz0, pjz1);
                const float2 hsd = ws_sp2_val(USE_SMEM_T ? sT45[tidx] : __ldg(W.b2rtab16_45 + tidx), f);
                const float2 fd1 = ws_sp2_val(USE_SMEM_T ? sT67[tidx] : __ldg(W.b2rtab16_67 + tidx), f);
                const float2 hd2 = ws_sp2_val(USE_SMEM_T ? sT89[tidx] : __ldg(W.b2rtab16_89 + tidx), f);
                {
                    const float bv = pjx0 * vx + pjy0 * vy + pjz0 * vz;
                    pjx0_sv = pjx0; pjy0_sv = pjy0; pjz0_sv = pjz0; bv0_sv = bv;
                    ph[0] = fmaf(hsd.x, bv, ph[0]);
                    const float cu = fmaf(hd2.x, bv, -hsd.x * qj0);
                    Ex[0] = fmaf(cu, vx, fmaf(fd1.x, pjx0, Ex[0]));
                    Ey[0] = fmaf(cu, vy, fmaf(fd1.x, pjy0, Ey[0]));
                    Ez[0] = fmaf(cu, vz, fmaf(fd1.x, pjz0, Ez[0]));
                }
                {
                    const float bv = pjx1 * vx + pjy1 * vy + pjz1 * vz;
                    pjx1_sv = pjx1; pjy1_sv = pjy1; pjz1_sv = pjz1; bv1_sv = bv;
                    ph[1] = fmaf(hsd.y, bv, ph[1]);
                    const float cu = fmaf(hd2.y, bv, -hsd.y * qj1);
                    Ex[1] = fmaf(cu, vx, fmaf(fd1.y, pjx1, Ex[1]));
                    Ey[1] = fmaf(cu, vy, fmaf(fd1.y, pjy1, Ey[1]));
                    Ez[1] = fmaf(cu, vz, fmaf(fd1.y, pjz1, Ez[1]));
                }
            }
            if constexpr (CQ == 1) {
                float Qj[5], dum;
                unp_h2(qQu.x, Qj[0], Qj[1]); unp_h2(qQu.y, Qj[2], Qj[3]); unp_h2(qQu.z, Qj[4], dum);
                float s2[5]; ws_eval_s2(vx, vy, vz, s2);
                const float2 fq01 = ws_sp2_val(USE_SMEM_T ? sTq01[tidx] : __ldg(W.b2rtab16_q01 + tidx), f);
                const float hsq = fq01.x, fqq1 = fq01.y;
                const float hqq2 = ws_sp1_val(USE_SMEM_T ? sTqu2[tidx] : __ldg(W.b2rtab16_qu2 + tidx), f);
                const float bq = fmaf(Qj[0], s2[0], fmaf(Qj[1], s2[1], fmaf(Qj[2], s2[2], fmaf(Qj[3], s2[3], Qj[4] * s2[4]))));
                ph[0] = fmaf(hsq, bq, ph[0]);
                float cuq = fmaf(hqq2, bq, hsq * qj0);
                if constexpr (USE_DQ) {
                    const float2 fdq = ws_sp2_val(USE_SMEM_T ? sTdq[tidx] : __ldg(W.b2rtab16_dq + tidx), f);
                    const float hdq1 = fdq.x, hdq2 = fdq.y;
                    float hq[3]; ws_eval_half_M(Qj, vx, vy, vz, hq);
                    const float cdq_q = -hdq2 * bq;
                    Ex[0] = fmaf(-hdq1, hq[0], fmaf(cdq_q, vx, Ex[0]));
                    Ey[0] = fmaf(-hdq1, hq[1], fmaf(cdq_q, vy, Ey[0]));
                    Ez[0] = fmaf(-hdq1, hq[2], fmaf(cdq_q, vz, Ez[0]));
                    cuq = fmaf(hdq2, bv0_sv, cuq);
                    constexpr float H3 = 0.8660254037844386f;
                    const float h1s = hdq1 * H3;
                    Tv[0][0] = fmaf(h1s, pjx0_sv * vz + pjz0_sv * vx, Tv[0][0]);
                    Tv[0][1] = fmaf(h1s, pjx0_sv * vy + pjy0_sv * vx, Tv[0][1]);
                    Tv[0][2] = fmaf(hdq1, pjy0_sv * vy - 0.5f * (pjx0_sv * vx + pjz0_sv * vz), Tv[0][2]);
                    Tv[0][3] = fmaf(h1s, pjy0_sv * vz + pjz0_sv * vy, Tv[0][3]);
                    Tv[0][4] = fmaf(h1s, pjz0_sv * vz - pjx0_sv * vx, Tv[0][4]);
                }
#pragma unroll
                for (int m = 0; m < 5; ++m) Tv[0][m] = fmaf(cuq, s2[m], fmaf(fqq1, Qj[m], Tv[0][m]));
            } else if constexpr (USE_EFG) {
                float s2[5]; ws_eval_s2(vx, vy, vz, s2);
                const float2 hsq01 = ws_sp2_val(USE_SMEM_T ? sTq01[tidx] : __ldg(W.b2rtab16_q01 + tidx), f);
                constexpr float H3 = 0.8660254037844386f;
                {
                    float cuq0 = hsq01.x * qj0;
                    if constexpr (CV >= 1) {
                        const float2 fdq = ws_sp2_val(USE_SMEM_T ? sTdq[tidx] : __ldg(W.b2rtab16_dq + tidx), f);
                        const float hdq1 = fdq.x, hdq2 = fdq.y;
                        cuq0 = fmaf(hdq2, bv0_sv, cuq0);
                        const float h1s = hdq1 * H3;
                        Tv[0][0] = fmaf(h1s, pjx0_sv * vz + pjz0_sv * vx, Tv[0][0]);
                        Tv[0][1] = fmaf(h1s, pjx0_sv * vy + pjy0_sv * vx, Tv[0][1]);
                        Tv[0][2] = fmaf(hdq1, pjy0_sv * vy - 0.5f * (pjx0_sv * vx + pjz0_sv * vz), Tv[0][2]);
                        Tv[0][3] = fmaf(h1s, pjy0_sv * vz + pjz0_sv * vy, Tv[0][3]);
                        Tv[0][4] = fmaf(h1s, pjz0_sv * vz - pjx0_sv * vx, Tv[0][4]);
                    }
#pragma unroll
                    for (int m = 0; m < 5; ++m) Tv[0][m] = fmaf(cuq0, s2[m], Tv[0][m]);
                }
                if constexpr (EFG_CT == 2) {
                    float cuq1 = hsq01.y * qj1;
                    if constexpr (CV == 2) {
                        const float2 fdq = ws_sp2_val(USE_SMEM_T ? sTdq1[tidx] : __ldg(W.b2rtab16_dq1 + tidx), f);
                        const float hdq1 = fdq.x, hdq2 = fdq.y;
                        cuq1 = fmaf(hdq2, bv1_sv, cuq1);
                        const float h1s = hdq1 * H3;
                        Tv[1][0] = fmaf(h1s, pjx1_sv * vz + pjz1_sv * vx, Tv[1][0]);
                        Tv[1][1] = fmaf(h1s, pjx1_sv * vy + pjy1_sv * vx, Tv[1][1]);
                        Tv[1][2] = fmaf(hdq1, pjy1_sv * vy - 0.5f * (pjx1_sv * vx + pjz1_sv * vz), Tv[1][2]);
                        Tv[1][3] = fmaf(h1s, pjy1_sv * vz + pjz1_sv * vy, Tv[1][3]);
                        Tv[1][4] = fmaf(h1s, pjz1_sv * vz - pjx1_sv * vx, Tv[1][4]);
                    }
#pragma unroll
                    for (int m = 0; m < 5; ++m) Tv[1][m] = fmaf(cuq1, s2[m], Tv[1][m]);
                }
            }
        }
    }
    for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
        for (int c = 0; c < CM; ++c) ph[c] += __shfl_down_sync(0xffffffffu, ph[c], off, 8);
        if constexpr (CV > 0) {
#pragma unroll
            for (int k = 0; k < CV; ++k) {
                Ex[k] += __shfl_down_sync(0xffffffffu, Ex[k], off, 8);
                Ey[k] += __shfl_down_sync(0xffffffffu, Ey[k], off, 8);
                Ez[k] += __shfl_down_sync(0xffffffffu, Ez[k], off, 8);
            }
        }
        if constexpr (CT > 0) {
#pragma unroll
            for (int k = 0; k < CT; ++k)
#pragma unroll
                for (int m = 0; m < 5; ++m) Tv[k][m] += __shfl_down_sync(0xffffffffu, Tv[k][m], off, 8);
        }
    }
    if (ln == 0) {
        sAct[la] = active ? 1u : 0u;
        if (active) {
            if constexpr (CM == 2 && CV == 1 && CT == 1) {
                sO0[la] = make_float4(ph[0], ph[1], Ex[0], Ey[0]);
                sO1[la] = make_float4(Ez[0], Tv[0][0], Tv[0][1], Tv[0][2]);
                sO2[la] = make_float4(Tv[0][3], Tv[0][4], 0.0f, 0.0f);
            } else if constexpr (CM == 2 && CV == 1 && EFG_CT == 2) {
                sO0[la] = make_float4(ph[0], ph[1], Ex[0], Ey[0]);
                sO1[la] = make_float4(Ez[0], Tv[0][0], Tv[0][1], Tv[0][2]);
                sO2[la] = make_float4(Tv[0][3], Tv[0][4], Tv[1][0], Tv[1][1]);
                sO3[la] = make_float4(Tv[1][2], Tv[1][3], Tv[1][4], 0.0f);
            } else if constexpr (CM == 4 && CV == 2 && CQ == 1) {
                sO0[la] = make_float4(ph[0], ph[1], ph[2], ph[3]);
                sO1[la] = make_float4(Ex[0], Ey[0], Ez[0], Ex[1]);
                sO2[la] = make_float4(Ey[1], Ez[1], Tv[0][0], Tv[0][1]);
                sO3[la] = make_float4(Tv[0][2], Tv[0][3], Tv[0][4], 0.0f);
            } else if constexpr (CM == 4 && CV == 2 && EFG_CT == 2) {
                sO0[la] = make_float4(ph[0], ph[1], ph[2], ph[3]);
                sO1[la] = make_float4(Ex[0], Ey[0], Ez[0], Ex[1]);
                sO2[la] = make_float4(Ey[1], Ez[1], Tv[0][0], Tv[0][1]);
                sO3[la] = make_float4(Tv[0][2], Tv[0][3], Tv[0][4], Tv[1][0]);
                sO4[la] = make_float4(Tv[1][1], Tv[1][2], Tv[1][3], Tv[1][4]);
            } else if constexpr (CM == 2 && CV == 2 && EFG_CT == 2) {
                sO0[la] = make_float4(ph[0], ph[1], Ex[0], Ey[0]);
                sO1[la] = make_float4(Ez[0], Ex[1], Ey[1], Ez[1]);
                sO2[la] = make_float4(Tv[0][0], Tv[0][1], Tv[0][2], Tv[0][3]);
                sO3[la] = make_float4(Tv[0][4], Tv[1][0], Tv[1][1], Tv[1][2]);
                sO4[la] = make_float4(Tv[1][3], Tv[1][4], 0.0f, 0.0f);
            } else if constexpr (CM == 4 && CV == 1 && EFG_CT == 1) {
                sO0[la] = make_float4(ph[0], ph[1], ph[2], ph[3]);
                sO1[la] = make_float4(Ex[0], Ey[0], Ez[0], Tv[0][0]);
                sO2[la] = make_float4(Tv[0][1], Tv[0][2], Tv[0][3], Tv[0][4]);
            } else if constexpr (CM == 2 && CV == 1) {
                sO0[la] = make_float4(ph[0], ph[1], Ex[0], Ey[0]);
                sO1[la].x = Ez[0];
            } else if constexpr (CM == 2 && CV == 0) {
                sO0[la] = make_float4(ph[0], ph[1], 0.0f, 0.0f);
            } else if constexpr (CM == 4 && CV == 0) {
                sO0[la] = make_float4(ph[0], ph[1], ph[2], ph[3]);
            } else if constexpr (CM == 4 && CV == 1) {
                sO0[la] = make_float4(ph[0], ph[1], ph[2], ph[3]);
                sO1[la] = make_float4(Ex[0], Ey[0], Ez[0], 0.0f);
            } else if constexpr (CM == 2 && CV == 2) {
                sO0[la] = make_float4(ph[0], ph[1], Ex[0], Ey[0]);
                sO1[la] = make_float4(Ez[0], Ex[1], Ey[1], Ez[1]);
            } else if constexpr (CM == 4 && CV == 2) {
                sO0[la] = make_float4(ph[0], ph[1], ph[2], ph[3]);
                sO1[la] = make_float4(Ex[0], Ey[0], Ez[0], Ex[1]);
                sO2[la] = make_float4(Ey[1], Ez[1], 0.0f, 0.0f);
            }
        }
    }
    __syncthreads();
    const int w = tid >> 5, wl = tid & 31;
    const int ia = blockIdx.x * 32 + wl;
    if (w == 0) {
        if (sAct[wl]) {
            if constexpr (CM == 2 && CV == 0) reinterpret_cast<float2*>(b2r_f_out)[ia] = make_float2(sO0[wl].x, sO0[wl].y);
            else b2r_f_out[ia] = sO0[wl];
        }
    } else if (w == 1) {
        if constexpr (CV >= 1 || CT > 0) {
            if (sAct[wl]) {
                if constexpr (CM == 2 && CV == 1 && CT == 0) reinterpret_cast<float*>(b2r_f_out + (size_t)Np)[ia] = sO1[wl].x;
                else b2r_f_out[(size_t)Np + ia] = sO1[wl];
            }
        }
    } else if (w == 2) {
        if constexpr ((CM == 4 && CV == 2) || (CV == 1 && CT > 0) || (CM == 2 && CV == 2 && EFG_CT == 2)) {
            if (sAct[wl]) {
                if constexpr ((CV == 2 && CT > 0) || (CM == 2 && CV == 1 && EFG_CT == 2) || (CM == 4 && CV == 1 && EFG_CT == 1)) b2r_f_out[(size_t)2 * Np + ia] = sO2[wl];
                else reinterpret_cast<float2*>(b2r_f_out + (size_t)2 * Np)[ia] = make_float2(sO2[wl].x, sO2[wl].y);
            }
        }
    } else if (w == 3) {
        if constexpr ((CV == 2 && CT > 0) || (CM == 2 && CV == 1 && EFG_CT == 2)) {
            if (sAct[wl]) b2r_f_out[(size_t)3 * Np + ia] = sO3[wl];
        }
    } else if (w == 4) {
        if constexpr (CV == 2 && EFG_CT == 2) {
            if (sAct[wl]) {
                if constexpr (CM == 4) b2r_f_out[(size_t)4 * Np + ia] = sO4[wl];
                else reinterpret_cast<float2*>(b2r_f_out + (size_t)4 * Np)[ia] = make_float2(sO4[wl].x, sO4[wl].y);
            }
        }
    }
}

// Lightweight scalar-only far-band B2-R gather kernel (FMR-3 Part A, CM=2, CV=0, CQ=0):
// Loops only over [row2[i] + b2r_near[i], row2[i+1]), reading 4 B/edge from send_q[j].x and 6 KB sT01.
template <int CQ, bool B2R_SP, int S_T>
__global__ void __launch_bounds__(256, 6) k_ws_b2r_gather_far_s2_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row2, const int* __restrict__ b2r_near, const uint32_t* __restrict__ il2,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint4* __restrict__ send_q, WsWeights W, float4* __restrict__ b2r_f_out) {
    constexpr int NI = 128;
    constexpr int NS_T = B2R_SP ? S_T : 1;
    __shared__ float4 sSh[32];
    __shared__ __align__(16) uint4 sT01[NS_T * NI];
    __shared__ __align__(8) float2 sO0[32];
    __shared__ uint8_t sAct[32];
    const int tid = threadIdx.x;
    if (tid < 32) sSh[tid] = sh_in[tid];
    const int zt = B2R_SP ? blk_z[blockIdx.x >> 2] : 0;
    for (int s = 0; s < NS_T; ++s) {
        const int p_off = B2R_SP ? ((W.b2r_sp == 2 ? (zt * S_T + s) : (min(zt, s) * S_T - min(zt, s) * (min(zt, s) - 1) / 2 + (max(zt, s) - min(zt, s)))) * NI) : 0;
        if (tid < NI) sT01[s * NI + tid] = W.b2rtab16_01[p_off + tid];
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    [[maybe_unused]] const int zt_cap = (kWsStoCap && W.sto_cap) ? zt : 0;
    float ph0 = 0.0f, ph1 = 0.0f;
    bool has_far = false;
    if (active) {
        const int e_far = b2r_near ? (row2[i] + __ldg(b2r_near + i)) : row2[i], e1 = row2[i + 1];
        if (e_far < e1) {
            has_far = true;
            const float4 pi = __ldg(pos_s + i);
            const float rc2_sq = W.b2r_rc2, idu = W.b2r_idu;
#pragma unroll 1
            for (int e = e_far + ln; e < e1; e += 8) {
                const uint32_t eid = __ldg(il2 + e);
                const int j = (int)(eid >> 5);
                const float4 pj = __ldg(pos_s + j);
                const float4 sv = sSh[eid & 31u];
                float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
                float d2 = vx * vx + vy * vy + vz * vz;
                if (d2 >= rc2_sq) continue;
                if constexpr (kWsStoCap) if (W.sto_cap) {
                    float cr;
                    ws_sto_cap_fwd(zt_cap, (int)__float_as_uint(pj.w), W.sto_cap_w, vx, vy, vz, d2, cr);
                }
                const float t = d2 * idu;
                const int idx = min((int)t, NI - 1);
                const float f = t - (float)idx;
                const int sj = B2R_SP ? (int)__float_as_uint(pj.w) : 0;
                const int tidx = B2R_SP ? (sj * NI + idx) : idx;
                const uint32_t sqx = __ldg(reinterpret_cast<const uint32_t*>(send_q + ((CQ == 1) ? ((size_t)2 * j) : (size_t)j)));
                float qj0, qj1;
                unp_h2(sqx, qj0, qj1);
                const float2 f01 = ws_sp2_val(sT01[tidx], f);
                ph0 = fmaf(f01.x, qj0, ph0);
                ph1 = fmaf(f01.y, qj1, ph1);
            }
        }
    }
    for (int off = 4; off > 0; off >>= 1) {
        ph0 += __shfl_down_sync(0xffffffffu, ph0, off, 8);
        ph1 += __shfl_down_sync(0xffffffffu, ph1, off, 8);
    }
    if (ln == 0) {
        sAct[la] = has_far ? 1u : 0u;
        if (has_far) sO0[la] = make_float2(ph0, ph1);
    }
    __syncthreads();
    if (tid < 32 && sAct[tid]) {
        const int ia = blockIdx.x * 32 + tid;
        float4 cur = b2r_f_out[ia];
        cur.x += sO0[tid].x;
        cur.y += sO0[tid].y;
        b2r_f_out[ia] = cur;
    }
}

template <int CM, int CV, int H, int H2, bool HAS_SW = true, bool B2R_X = false, int CQ = 0, bool B2R_DQ = false, bool B2R_VR = false, bool EXT_RX = false, int EFG_CT = 0>
__global__ void __launch_bounds__(128, EXT_RX ? 2 : ((CM > 2 && (CV == 2 || CQ > 0)) ? 2 : ((H2 > 0 || CV == 2 || CQ > 0) ? 4 : 6))) k_ws_b2r_atom_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const float4* __restrict__ b2r_f,
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ send_Q, const uint4* __restrict__ Vr16,
    const uint4* __restrict__ Hh16,
    const float* __restrict__ sw_in, const float* __restrict__ bez_in, const float* __restrict__ e0z,
    WsWeights W,
    float* __restrict__ Eml, float* __restrict__ Eg_out,
    uint4* __restrict__ dHh16_out,
    uint4* __restrict__ rbar_q_out, uint32_t* __restrict__ rbar_z_out,
    float4* __restrict__ dsend_dir_out, uint4* __restrict__ dVr16_out) {
    constexpr int HB = H / 8;
    constexpr int CT = (CQ > 0) ? CQ : EFG_CT;
    constexpr bool USE_DQ = (B2R_DQ && CV > 0 && CQ == 1);
    constexpr bool HAS_T_TRI = USE_DQ || (CQ == 0 && EFG_CT > 0 && CV > 0);
    constexpr int MAX_D2F = 128, MAX_NPOL = 112;
    constexpr int D2f = (H2 > 0)
        ? (2 * CM + CV * CV + CV * (CV + 1) / 2 + (B2R_X ? (CM * (CM + 1) / 2 + CM * (CM - 1)) : 0)
           + CQ * CQ + CQ * (CQ + 1) / 2 + (USE_DQ ? 4 * CV : 0))
        : 0;
    constexpr int Npol = (H2 == 0)
        ? (CM * (CM + 1) / 2 + CV * (CV + 1) / 2 + CV * CV + (B2R_X ? CM : 0)
           + CQ * (CQ + 1) / 2 + CQ * CQ + (USE_DQ ? 4 * CV : 0))
        : 0;
    constexpr bool PACK20     = (CM == 2 && CV == 1 && CQ == 0 && EFG_CT == 0);
    constexpr bool PACK32EFG1 = (CM == 2 && CV == 1 && CQ == 0 && EFG_CT == 1);
    constexpr bool PACK40EFG2 = (CM == 2 && CV == 1 && CQ == 0 && EFG_CT == 2);
    constexpr bool PACK40Q4D1 = (CM == 4 && CV == 1 && CQ == 0 && EFG_CT == 1);
    constexpr bool PACK64EFG2 = (CV == 2 && CQ == 0 && EFG_CT == 2);
    constexpr bool PACK40Q    = (CM == 2 && CV == 1 && CQ == 1);
    __shared__ float sW3[(H2 > 0) ? ((H + (EXT_RX ? MAX_D2F : D2f)) * H2) : 1];
    __shared__ float sAl2[(H2 > 0) ? H2 : 1];
    __shared__ float sU2[(H2 > 0) ? H2 : 1];
    __shared__ float sU2lin[(EXT_RX && H2 > 0) ? MAX_D2F : 1];
    __shared__ float sWpol[(H2 == 0) ? (H * (EXT_RX ? MAX_NPOL : Npol)) : 1];
    __shared__ float sBpol[(H2 == 0) ? (EXT_RX ? MAX_NPOL : Npol) : 1];
    __shared__ float sDh[(EXT_RX && H2 == 0) ? H : 1][(EXT_RX && H2 == 0) ? 128 : 1];
    __shared__ float sU1[H];
    __shared__ float sE0z;
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x];
    const int d2f_r  = EXT_RX ? W.D2f : D2f;
    const int npol_r = EXT_RX ? W.b2r_npol_v : Npol;
    if constexpr (H2 > 0) {
        for (int k = tid; k < (H + d2f_r) * H2; k += 128) sW3[k] = W.W3[k];
        if (tid < H2) { sAl2[tid] = W.al2[zt * H2 + tid]; sU2[tid] = W.u2[zt * H2 + tid]; }
        if constexpr (EXT_RX) {
            if (W.l2_skip) {
                for (int k = tid; k < d2f_r; k += 128) sU2lin[k] = W.u2lin[zt * d2f_r + k];
            }
        }
    } else {
        if constexpr (EXT_RX) {
            for (int k = tid; k < H * npol_r; k += 128) {
                const int hh = k / npol_r, pp = k - hh * npol_r;
                sWpol[pp * H + hh] = W.Wpol[k];
            }
        } else {
            for (int k = tid; k < H * npol_r; k += 128) sWpol[k] = W.Wpol[k];
        }
        for (int k = tid; k < npol_r; k += 128) sBpol[k] = W.bpol[zt * npol_r + k];
    }
    if (tid < H) sU1[tid] = W.u1[zt * H + tid];
    if (tid == 0) sE0z = e0z ? e0z[zt] : 0.0f;
    __syncthreads();

    const int i = blockIdx.x * 128 + tid;
    const bool active = (i < Np && orig_of[i] >= 0);

    float e_atom = 0.0f;
    if (active) {
        float ph[CM];
        float Ex[CV > 0 ? CV : 1], Ey[CV > 0 ? CV : 1], Ez[CV > 0 ? CV : 1];
        float Tv[CT > 0 ? CT : 1][5];
        if constexpr (CM == 2 && CV == 1 && CT == 1) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float2 f2 = __ldg(reinterpret_cast<const float2*>(b2r_f + (size_t)2 * Np) + i);
            ph[0] = f0.x; ph[1] = f0.y; Ex[0] = f0.z; Ey[0] = f0.w;
            Ez[0] = f1.x; Tv[0][0] = f1.y; Tv[0][1] = f1.z; Tv[0][2] = f1.w;
            Tv[0][3] = f2.x; Tv[0][4] = f2.y;
        } else if constexpr (CM == 2 && CV == 1 && EFG_CT == 2) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float4 f2 = __ldg(b2r_f + (size_t)2 * Np + i), f3 = __ldg(b2r_f + (size_t)3 * Np + i);
            ph[0] = f0.x; ph[1] = f0.y; Ex[0] = f0.z; Ey[0] = f0.w;
            Ez[0] = f1.x; Tv[0][0] = f1.y; Tv[0][1] = f1.z; Tv[0][2] = f1.w;
            Tv[0][3] = f2.x; Tv[0][4] = f2.y; Tv[1][0] = f2.z; Tv[1][1] = f2.w;
            Tv[1][2] = f3.x; Tv[1][3] = f3.y; Tv[1][4] = f3.z;
        } else if constexpr (CM == 4 && CV == 2 && CQ == 1) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float4 f2 = __ldg(b2r_f + (size_t)2 * Np + i), f3 = __ldg(b2r_f + (size_t)3 * Np + i);
            ph[0] = f0.x; ph[1] = f0.y; ph[2] = f0.z; ph[3] = f0.w;
            Ex[0] = f1.x; Ey[0] = f1.y; Ez[0] = f1.z; Ex[1] = f1.w;
            Ey[1] = f2.x; Ez[1] = f2.y; Tv[0][0] = f2.z; Tv[0][1] = f2.w;
            Tv[0][2] = f3.x; Tv[0][3] = f3.y; Tv[0][4] = f3.z;
        } else if constexpr (CM == 4 && CV == 2 && EFG_CT == 2) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float4 f2 = __ldg(b2r_f + (size_t)2 * Np + i), f3 = __ldg(b2r_f + (size_t)3 * Np + i);
            const float4 f4 = __ldg(b2r_f + (size_t)4 * Np + i);
            ph[0] = f0.x; ph[1] = f0.y; ph[2] = f0.z; ph[3] = f0.w;
            Ex[0] = f1.x; Ey[0] = f1.y; Ez[0] = f1.z; Ex[1] = f1.w;
            Ey[1] = f2.x; Ez[1] = f2.y; Tv[0][0] = f2.z; Tv[0][1] = f2.w;
            Tv[0][2] = f3.x; Tv[0][3] = f3.y; Tv[0][4] = f3.z; Tv[1][0] = f3.w;
            Tv[1][1] = f4.x; Tv[1][2] = f4.y; Tv[1][3] = f4.z; Tv[1][4] = f4.w;
        } else if constexpr (CM == 2 && CV == 2 && EFG_CT == 2) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float4 f2 = __ldg(b2r_f + (size_t)2 * Np + i), f3 = __ldg(b2r_f + (size_t)3 * Np + i);
            const float2 f4 = __ldg(reinterpret_cast<const float2*>(b2r_f + (size_t)4 * Np) + i);
            ph[0] = f0.x; ph[1] = f0.y; Ex[0] = f0.z; Ey[0] = f0.w;
            Ez[0] = f1.x; Ex[1] = f1.y; Ey[1] = f1.z; Ez[1] = f1.w;
            Tv[0][0] = f2.x; Tv[0][1] = f2.y; Tv[0][2] = f2.z; Tv[0][3] = f2.w;
            Tv[0][4] = f3.x; Tv[1][0] = f3.y; Tv[1][1] = f3.z; Tv[1][2] = f3.w;
            Tv[1][3] = f4.x; Tv[1][4] = f4.y;
        } else if constexpr (CM == 4 && CV == 1 && EFG_CT == 1) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float4 f2 = __ldg(b2r_f + (size_t)2 * Np + i);
            ph[0] = f0.x; ph[1] = f0.y; ph[2] = f0.z; ph[3] = f0.w;
            Ex[0] = f1.x; Ey[0] = f1.y; Ez[0] = f1.z; Tv[0][0] = f1.w;
            Tv[0][1] = f2.x; Tv[0][2] = f2.y; Tv[0][3] = f2.z; Tv[0][4] = f2.w;
        } else if constexpr (CM == 2 && CV == 1) {
            const float4 f0 = __ldg(b2r_f + i);
            ph[0] = f0.x; ph[1] = f0.y; Ex[0] = f0.z; Ey[0] = f0.w;
            Ez[0] = __ldg(reinterpret_cast<const float*>(b2r_f + (size_t)Np) + i);
        } else if constexpr (CM == 2 && CV == 0) {
            const float2 f0 = __ldg(reinterpret_cast<const float2*>(b2r_f) + i);
            ph[0] = f0.x; ph[1] = f0.y;
        } else if constexpr (CM == 4 && CV == 0) {
            const float4 f0 = __ldg(b2r_f + i);
            ph[0] = f0.x; ph[1] = f0.y; ph[2] = f0.z; ph[3] = f0.w;
        } else if constexpr (CM == 4 && CV == 1) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            ph[0] = f0.x; ph[1] = f0.y; ph[2] = f0.z; ph[3] = f0.w;
            Ex[0] = f1.x; Ey[0] = f1.y; Ez[0] = f1.z;
        } else if constexpr (CM == 2 && CV == 2) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            ph[0] = f0.x; ph[1] = f0.y; Ex[0] = f0.z; Ey[0] = f0.w;
            Ez[0] = f1.x; Ex[1] = f1.y; Ey[1] = f1.z; Ez[1] = f1.w;
        } else if constexpr (CM == 4 && CV == 2) {
            const float4 f0 = __ldg(b2r_f + i), f1 = __ldg(b2r_f + (size_t)Np + i);
            const float2 f2 = __ldg(reinterpret_cast<const float2*>(b2r_f + (size_t)2 * Np) + i);
            ph[0] = f0.x; ph[1] = f0.y; ph[2] = f0.z; ph[3] = f0.w;
            Ex[0] = f1.x; Ey[0] = f1.y; Ez[0] = f1.z; Ex[1] = f1.w;
            Ey[1] = f2.x; Ez[1] = f2.y;
        }

        constexpr int RV_MAX = EXT_RX ? 4 : (CV > 0 ? CV : 1);
        float qi[CM];
        float pix[CV > 0 ? CV : 1], piy[CV > 0 ? CV : 1], piz[CV > 0 ? CV : 1];
        float Qi[CQ > 0 ? 5 : 1];
        float prx[RV_MAX] = {}, pry[RV_MAX] = {}, prz[RV_MAX] = {};
        float Qri[(!EXT_RX && CQ > 0) ? 5 : 1];
        const uint4 sqi = __ldg(send_q + ((CQ == 1) ? ((size_t)2 * i) : (size_t)i));
        const uint4 qQu = (CQ == 1) ? __ldg(send_q + (size_t)2 * i + 1) : make_uint4(0u, 0u, 0u, 0u);
        unp_h2(sqi.x, qi[0], qi[1]);
        if constexpr (CM == 4) unp_h2(sqi.y, qi[2], qi[3]);
        if constexpr (CV == 1) {
            float dum;
            unp_h2(sqi.z, pix[0], dum); unp_h2(sqi.w, piy[0], dum);
            unp_h2((CM == 2) ? sqi.y : ((CQ == 1) ? qQu.w : __ldg(send_vz + i)), piz[0], dum);
        } else if constexpr (CV == 2) {
            unp_h2(sqi.z, pix[0], pix[1]); unp_h2(sqi.w, piy[0], piy[1]);
            unp_h2((CM == 2) ? sqi.y : ((CQ == 1) ? qQu.w : __ldg(send_vz + i)), piz[0], piz[1]);
        }
        if constexpr (CQ == 1) {
            float dum;
            unp_h2(qQu.x, Qi[0], Qi[1]); unp_h2(qQu.y, Qi[2], Qi[3]); unp_h2(qQu.z, Qi[4], dum);
        }
        if constexpr (EXT_RX) {
            if (W.b2r_vr && CV > 0) {
                const uint4 vru = __ldg(Vr16 + i);
                unp_h2(vru.x, prx[0], prx[1]); unp_h2(vru.y, pry[0], pry[1]); unp_h2(vru.z, prz[0], prz[1]);
                if (W.Crv > 2) {
                    const uint4 vr2 = __ldg(Vr16 + (size_t)Np + i);
                    unp_h2(vr2.x, prx[2], prx[3]); unp_h2(vr2.y, pry[2], pry[3]); unp_h2(vr2.z, prz[2], prz[3]);
                }
            } else if constexpr (CV > 0) {
#pragma unroll
                for (int k = 0; k < CV; ++k) { prx[k] = pix[k]; pry[k] = piy[k]; prz[k] = piz[k]; }
            }
        } else {
            if constexpr (B2R_VR && CV > 0) {
                const uint4 vru = __ldg(Vr16 + i);
                if constexpr (CV == 1) {
                    float dum;
                    unp_h2(vru.x, prx[0], dum); unp_h2(vru.y, pry[0], dum); unp_h2(vru.z, prz[0], dum);
                } else {
                    unp_h2(vru.x, prx[0], prx[1]); unp_h2(vru.y, pry[0], pry[1]); unp_h2(vru.z, prz[0], prz[1]);
                }
            } else if constexpr (CV > 0) {
#pragma unroll
                for (int k = 0; k < CV; ++k) { prx[k] = pix[k]; pry[k] = piy[k]; prz[k] = piz[k]; }
            }
            if constexpr (B2R_VR && CQ == 1) {
                const uint4 qRu = __ldg(W.b2r_Qr + i);
                float dum;
                unp_h2(qRu.x, Qri[0], Qri[1]); unp_h2(qRu.y, Qri[2], Qri[3]); unp_h2(qRu.z, Qri[4], dum);
            } else if constexpr (CQ == 1) {
#pragma unroll
                for (int m = 0; m < 5; ++m) Qri[m] = Qi[m];
            }
        }

        const float swi = HAS_SW ? __ldg(sw_in + i) : 1.0f;
        const float sc_sw = W.scale * swi;
        float bphi[CM] = {}, dq_dir[CM] = {};
        float bEx[CV > 0 ? CV : 1] = {}, bEy[CV > 0 ? CV : 1] = {}, bEz[CV > 0 ? CV : 1] = {};
        float dp_dirx[CV > 0 ? CV : 1] = {}, dp_diry[CV > 0 ? CV : 1] = {}, dp_dirz[CV > 0 ? CV : 1] = {};
        float dprx[RV_MAX] = {}, dpry[RV_MAX] = {}, dprz[RV_MAX] = {};
        float bT[CT > 0 ? CT : 1][5] = {}, dQ_dir[CQ > 0 ? 5 : 1] = {}, dQr[(!EXT_RX && CQ > 0) ? 5 : 1] = {};
        float dQr_ext[EXT_RX ? 3 : 1][5] = {};

        if constexpr (EXT_RX) {
            const int rv = W.Crv, rq = W.Crq;
            auto load_qr = [&](int b, float (&Q)[5]) {
                if (W.b2r_use_qr) {
                    const uint4 qRu = __ldg(W.b2r_Qr + (size_t)b * Np + i);
                    float dum;
                    unp_h2(qRu.x, Q[0], Q[1]); unp_h2(qRu.y, Q[2], Q[3]); unp_h2(qRu.z, Q[4], dum);
                } else if constexpr (CQ == 1) {
#pragma unroll
                    for (int m = 0; m < 5; ++m) Q[m] = Qi[m];
                } else {
#pragma unroll
                    for (int m = 0; m < 5; ++m) Q[m] = 0.0f;
                }
            };
            if constexpr (H2 > 0) {
                float z[H2];
#pragma unroll
                for (int h = 0; h < H2; ++h) z[h] = sAl2[h];
#pragma unroll 1
                for (int hb = 0; hb < HB; ++hb) {
                    const uint4 hu = __ldg(Hh16 + (size_t)hb * Np + i);
                    float a[8];
                    unp_h2(hu.x, a[0], a[1]); unp_h2(hu.y, a[2], a[3]);
                    unp_h2(hu.z, a[4], a[5]); unp_h2(hu.w, a[6], a[7]);
#pragma unroll 1
                    for (int q = 0; q < 8; ++q) {
                        const float* wr = sW3 + (hb * 8 + q) * H2;
                        const float aq = a[q];
#pragma unroll
                        for (int h = 0; h < H2; ++h) z[h] = fmaf(aq, wr[h], z[h]);
                    }
                }
                float e_skip = 0.0f;
                int d_idx = 0;
                auto emit_mv = [&](float val) {
                    const float* wr = sW3 + (H + d_idx) * H2;
#pragma unroll
                    for (int h = 0; h < H2; ++h) z[h] = fmaf(val, wr[h], z[h]);
                    if (W.l2_skip) e_skip = fmaf(sU2lin[d_idx], val, e_skip);
                    ++d_idx;
                };
#pragma unroll
                for (int c = 0; c < CM; ++c) emit_mv(ph[c]);
#pragma unroll
                for (int c = 0; c < CM; ++c) emit_mv(qi[c] * ph[c]);
                if constexpr (CV > 0) {
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        if (a >= rv) break;
#pragma unroll
                        for (int b = 0; b < CV; ++b)
                            emit_mv(prx[a] * Ex[b] + pry[a] * Ey[b] + prz[a] * Ez[b]);
                    }
#pragma unroll
                    for (int a = 0; a < CV; ++a)
#pragma unroll
                        for (int b = a; b < CV; ++b)
                            emit_mv(Ex[a] * Ex[b] + Ey[a] * Ey[b] + Ez[a] * Ez[b]);
                }
                if constexpr (B2R_X) {
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = a; b < CM; ++b)
                            emit_mv(ph[a] * ph[b]);
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = 0; b < CM; ++b)
                            if (a != b) emit_mv(qi[a] * ph[b]);
                }
                if constexpr (CT > 0) {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        if (a >= rq) break;
                        float Qa[5]; load_qr(a, Qa);
#pragma unroll
                        for (int b = 0; b < CT; ++b)
                            emit_mv(Qa[0]*Tv[b][0] + Qa[1]*Tv[b][1] + Qa[2]*Tv[b][2] + Qa[3]*Tv[b][3] + Qa[4]*Tv[b][4]);
                    }
#pragma unroll
                    for (int a = 0; a < CT; ++a)
#pragma unroll
                        for (int b = a; b < CT; ++b)
                            emit_mv(Tv[a][0]*Tv[b][0] + Tv[a][1]*Tv[b][1] + Tv[a][2]*Tv[b][2] + Tv[a][3]*Tv[b][3] + Tv[a][4]*Tv[b][4]);
                }
                if (!W.l2_rv_on && !W.l2_rq_on && EFG_CT == 0) {
                    if constexpr (USE_DQ) {
                        float Q0[5]; load_qr(0, Q0);
#pragma unroll
                        for (int a = 0; a < CV; ++a) {
                            float sEE[5], spp[5], spE[5];
                            ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
                            ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
                            ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[a], Ey[a], Ez[a], spE);
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                v0 = fmaf(sEE[m], Q0[m], v0); v1 = fmaf(spp[m], Tv[0][m], v1);
                                v2 = fmaf(spE[m], Tv[0][m], v2); v3 = fmaf(spE[m], Q0[m], v3);
                            }
                            emit_mv(v0); emit_mv(v1); emit_mv(v2); emit_mv(v3);
                        }
                    }
                } else if constexpr (CV > 0) {
                    if (HAS_T_TRI || (CQ == 0 && rq > 0)) {
#pragma unroll
                        for (int a = 0; a < CV; ++a) {
                            float sEE[5];
                            ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                            for (int b = 0; b < 3; ++b) {
                                if (b >= rq) break;
                                float Qb[5]; load_qr(b, Qb);
                                float s = 0.0f;
#pragma unroll
                                for (int m = 0; m < 5; ++m) s = fmaf(sEE[m], Qb[m], s);
                                emit_mv(s);
                            }
                        }
                        if constexpr (HAS_T_TRI) {
#pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                if (a >= rv) break;
                                float spp[5];
                                ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(spp[m], Tv[b][m], s);
                                    emit_mv(s);
                                }
                            }
#pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                if (a >= rv) break;
#pragma unroll
                                for (int c = 0; c < CV; ++c) {
                                    float spE[5];
                                    ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[c], Ey[c], Ez[c], spE);
#pragma unroll
                                    for (int b = 0; b < CT; ++b) {
                                        float s = 0.0f;
#pragma unroll
                                        for (int m = 0; m < 5; ++m) s = fmaf(spE[m], Tv[b][m], s);
                                        emit_mv(s);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int a = 0; a < 4; ++a) {
                            if (a >= rv) break;
#pragma unroll
                            for (int c = 0; c < CV; ++c) {
                                float spE[5];
                                ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[c], Ey[c], Ez[c], spE);
#pragma unroll
                                for (int b = 0; b < 3; ++b) {
                                    if (b >= rq) break;
                                    float Qb[5]; load_qr(b, Qb);
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(spE[m], Qb[m], s);
                                    emit_mv(s);
                                }
                            }
                        }
                        if constexpr (EFG_CT > 0) {
#pragma unroll
                            for (int a = 0; a < CV; ++a) {
                                float sEE[5];
                                ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(sEE[m], Tv[b][m], s);
                                    emit_mv(s);
                                }
                            }
                        }
                    }
                }
                if (W.b2r_t3) {
                    if constexpr (CQ > 0 && B2R_DQ && CV > 0 && EFG_CT == 0) {
                        if (W.l2_rv_on || W.l2_rq_on) {
#pragma unroll
                            for (int a = 0; a < CV; ++a) {
                                float sEE[5];
                                ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(sEE[m], Tv[b][m], s);
                                    emit_mv(s);
                                }
                            }
                        }
                    }
                    if constexpr (CT > 0) {
#pragma unroll 1
                        for (int a = 0; a < CT; ++a) emit_mv(0.1f * ws_eval_t3_val(Tv[a], Tv[a], Tv[a]));
                        if constexpr (CT >= 2) {
                            emit_mv(0.1f * ws_eval_t3_val(Tv[0], Tv[0], Tv[1]));
                            emit_mv(0.1f * ws_eval_t3_val(Tv[0], Tv[1], Tv[1]));
                        }
#pragma unroll 1
                        for (int b = 0; b < rq; ++b) {
                            float Qb[5]; load_qr(b, Qb);
#pragma unroll 1
                            for (int a = 0; a < CT; ++a) {
                                emit_mv(0.1f * ws_eval_t3_val(Qb, Tv[a], Tv[a]));
                                emit_mv(0.1f * ws_eval_t3_val(Qb, Qb, Tv[a]));
                            }
                        }
                    }
                }
                float e2 = e_skip;
#pragma unroll
                for (int h = 0; h < H2; ++h) {
                    const float zv = z[h];
                    const float sg = 1.0f / (1.0f + __expf(-zv));
                    const float act = zv * sg;
                    const float u2v = sU2[h];
                    e2 = fmaf(u2v, act, e2);
                    z[h] = sc_sw * u2v * (sg + act * (1.0f - sg));
                }
                const float eml_tot = Eml[i] + W.scale * e2;
                if (Eg_out) e_atom = (HAS_SW ? (swi * eml_tot + __ldg(bez_in + i)) : eml_tot) + sE0z;
                else        Eml[i] = eml_tot;
#pragma unroll 1
                for (int hb = 0; hb < HB; ++hb) {
                    float dh[8];
#pragma unroll 1
                    for (int q = 0; q < 8; ++q) {
                        const int hh = hb * 8 + q;
                        float v = sc_sw * sU1[hh];
                        const float* wr = sW3 + hh * H2;
#pragma unroll
                        for (int h = 0; h < H2; ++h) v = fmaf(wr[h], z[h], v);
                        dh[q] = v;
                    }
                    dHh16_out[(size_t)hb * Np + i] = make_uint4(
                        pk_h2(dh[0], dh[1]), pk_h2(dh[2], dh[3]), pk_h2(dh[4], dh[5]), pk_h2(dh[6], dh[7]));
                }
                d_idx = 0;
                auto next_dm = [&]() -> float {
                    const float* wr = sW3 + (H + d_idx) * H2;
                    float w = W.l2_skip ? (sc_sw * sU2lin[d_idx]) : 0.0f;
#pragma unroll
                    for (int h = 0; h < H2; ++h) w = fmaf(wr[h], z[h], w);
                    ++d_idx;
                    return w;
                };
#pragma unroll
                for (int c = 0; c < CM; ++c) bphi[c] = next_dm();
#pragma unroll
                for (int c = 0; c < CM; ++c) {
                    const float w = next_dm();
                    bphi[c] = fmaf(w, qi[c], bphi[c]);
                    dq_dir[c] = w * ph[c];
                }
                if constexpr (CV > 0) {
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        if (a >= rv) break;
#pragma unroll
                        for (int b = 0; b < CV; ++b) {
                            const float w = next_dm();
                            dprx[a] = fmaf(w, Ex[b], dprx[a]); dpry[a] = fmaf(w, Ey[b], dpry[a]); dprz[a] = fmaf(w, Ez[b], dprz[a]);
                            bEx[b] = fmaf(w, prx[a], bEx[b]); bEy[b] = fmaf(w, pry[a], bEy[b]); bEz[b] = fmaf(w, prz[a], bEz[b]);
                        }
                    }
#pragma unroll
                    for (int a = 0; a < CV; ++a)
#pragma unroll
                        for (int b = a; b < CV; ++b) {
                            const float w = next_dm();
                            bEx[a] = fmaf(w, Ex[b], bEx[a]); bEy[a] = fmaf(w, Ey[b], bEy[a]); bEz[a] = fmaf(w, Ez[b], bEz[a]);
                            bEx[b] = fmaf(w, Ex[a], bEx[b]); bEy[b] = fmaf(w, Ey[a], bEy[b]); bEz[b] = fmaf(w, Ez[a], bEz[b]);
                        }
                }
                if constexpr (B2R_X) {
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = a; b < CM; ++b) {
                            const float w = next_dm();
                            bphi[a] = fmaf(w, ph[b], bphi[a]);
                            bphi[b] = fmaf(w, ph[a], bphi[b]);
                        }
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = 0; b < CM; ++b)
                            if (a != b) {
                                const float w = next_dm();
                                dq_dir[a] = fmaf(w, ph[b], dq_dir[a]);
                                bphi[b]   = fmaf(w, qi[a], bphi[b]);
                            }
                }
                if constexpr (CT > 0) {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        if (a >= rq) break;
                        float Qa[5]; load_qr(a, Qa);
#pragma unroll
                        for (int b = 0; b < CT; ++b) {
                            const float wqt = next_dm();
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                dQr_ext[a][m] = fmaf(wqt, Tv[b][m], dQr_ext[a][m]);
                                bT[b][m] = fmaf(wqt, Qa[m], bT[b][m]);
                            }
                        }
                    }
#pragma unroll
                    for (int a = 0; a < CT; ++a)
#pragma unroll
                        for (int b = a; b < CT; ++b) {
                            const float wtt = next_dm();
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                bT[a][m] = fmaf(wtt, Tv[b][m], bT[a][m]);
                                bT[b][m] = fmaf(wtt, Tv[a][m], bT[b][m]);
                            }
                        }
                }
                auto add_dqr = [&](int b, float w, const float (&v)[5]) {
                    if (b == 0) {
#pragma unroll
                        for (int m = 0; m < 5; ++m) dQr_ext[0][m] = fmaf(w, v[m], dQr_ext[0][m]);
                    } else if (b == 1) {
#pragma unroll
                        for (int m = 0; m < 5; ++m) dQr_ext[1][m] = fmaf(w, v[m], dQr_ext[1][m]);
                    } else {
#pragma unroll
                        for (int m = 0; m < 5; ++m) dQr_ext[2][m] = fmaf(w, v[m], dQr_ext[2][m]);
                    }
                };
                auto get_pr = [&](int a, float& px, float& py, float& pz) {
                    if (a == 0)      { px = prx[0]; py = pry[0]; pz = prz[0]; }
                    else if (a == 1) { px = prx[1]; py = pry[1]; pz = prz[1]; }
                    else if (a == 2) { px = prx[2]; py = pry[2]; pz = prz[2]; }
                    else             { px = prx[3]; py = pry[3]; pz = prz[3]; }
                };
                auto add_dpr = [&](int a, float w, float gx, float gy, float gz) {
                    if (a == 0)      { dprx[0] = fmaf(w, gx, dprx[0]); dpry[0] = fmaf(w, gy, dpry[0]); dprz[0] = fmaf(w, gz, dprz[0]); }
                    else if (a == 1) { dprx[1] = fmaf(w, gx, dprx[1]); dpry[1] = fmaf(w, gy, dpry[1]); dprz[1] = fmaf(w, gz, dprz[1]); }
                    else if (a == 2) { dprx[2] = fmaf(w, gx, dprx[2]); dpry[2] = fmaf(w, gy, dpry[2]); dprz[2] = fmaf(w, gz, dprz[2]); }
                    else             { dprx[3] = fmaf(w, gx, dprx[3]); dpry[3] = fmaf(w, gy, dpry[3]); dprz[3] = fmaf(w, gz, dprz[3]); }
                };
                if (!W.l2_rv_on && !W.l2_rq_on && EFG_CT == 0) {
                    if constexpr (USE_DQ) {
                        float Q0[5]; load_qr(0, Q0);
#pragma unroll
                        for (int a = 0; a < CV; ++a) {
                            const float w0 = next_dm(), w1 = next_dm(), w2 = next_dm(), w3 = next_dm();
                            float sEE[5], spp[5], spE[5];
                            ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
                            ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
                            ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[a], Ey[a], Ez[a], spE);
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                dQr_ext[0][m] = fmaf(w0, sEE[m], fmaf(w3, spE[m], dQr_ext[0][m]));
                                bT[0][m] = fmaf(w1, spp[m], fmaf(w2, spE[m], bT[0][m]));
                            }
                            float hQE[3], hQp[3], hTE[3], hTp[3];
                            ws_eval_half_M(Q0, Ex[a], Ey[a], Ez[a], hQE);
                            ws_eval_half_M(Q0, prx[a], pry[a], prz[a], hQp);
                            ws_eval_half_M(Tv[0], Ex[a], Ey[a], Ez[a], hTE);
                            ws_eval_half_M(Tv[0], prx[a], pry[a], prz[a], hTp);
                            bEx[a]  = fmaf(2.0f * w0, hQE[0], fmaf(w2, hTp[0], fmaf(w3, hQp[0], bEx[a])));
                            bEy[a]  = fmaf(2.0f * w0, hQE[1], fmaf(w2, hTp[1], fmaf(w3, hQp[1], bEy[a])));
                            bEz[a]  = fmaf(2.0f * w0, hQE[2], fmaf(w2, hTp[2], fmaf(w3, hQp[2], bEz[a])));
                            dprx[a] = fmaf(2.0f * w1, hTp[0], fmaf(w2, hTE[0], fmaf(w3, hQE[0], dprx[a])));
                            dpry[a] = fmaf(2.0f * w1, hTp[1], fmaf(w2, hTE[1], fmaf(w3, hQE[1], dpry[a])));
                            dprz[a] = fmaf(2.0f * w1, hTp[2], fmaf(w2, hTE[2], fmaf(w3, hQE[2], dprz[a])));
                        }
                    }
                } else if constexpr (CV > 0) {
                    if (HAS_T_TRI || (CQ == 0 && rq > 0)) {
#pragma unroll 1
                        for (int a = 0; a < CV; ++a) {
                            float sEE[5];
                            ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll 1
                            for (int b = 0; b < rq; ++b) {
                                const float w = next_dm();
                                float Qb[5], hQE[3]; load_qr(b, Qb);
                                ws_eval_half_M(Qb, Ex[a], Ey[a], Ez[a], hQE);
                                add_dqr(b, w, sEE);
                                bEx[a] = fmaf(2.0f * w, hQE[0], bEx[a]);
                                bEy[a] = fmaf(2.0f * w, hQE[1], bEy[a]);
                                bEz[a] = fmaf(2.0f * w, hQE[2], bEz[a]);
                            }
                        }
                        if constexpr (HAS_T_TRI) {
#pragma unroll 1
                            for (int a = 0; a < rv; ++a) {
                                float px, py, pz; get_pr(a, px, py, pz);
                                float spp[5];
                                ws_eval_s2_ab(px, py, pz, px, py, pz, spp);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    const float w = next_dm();
                                    float hTp[3];
                                    ws_eval_half_M(Tv[b], px, py, pz, hTp);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(w, spp[m], bT[b][m]);
                                    add_dpr(a, 2.0f * w, hTp[0], hTp[1], hTp[2]);
                                }
                            }
#pragma unroll 1
                            for (int a = 0; a < rv; ++a) {
                                float px, py, pz; get_pr(a, px, py, pz);
#pragma unroll 1
                                for (int c = 0; c < CV; ++c) {
                                    float spE[5];
                                    ws_eval_s2_ab(px, py, pz, Ex[c], Ey[c], Ez[c], spE);
#pragma unroll
                                    for (int b = 0; b < CT; ++b) {
                                        const float w = next_dm();
                                        float hTp[3], hTE[3];
                                        ws_eval_half_M(Tv[b], px, py, pz, hTp);
                                        ws_eval_half_M(Tv[b], Ex[c], Ey[c], Ez[c], hTE);
#pragma unroll
                                        for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(w, spE[m], bT[b][m]);
                                        bEx[c] = fmaf(w, hTp[0], bEx[c]); bEy[c] = fmaf(w, hTp[1], bEy[c]); bEz[c] = fmaf(w, hTp[2], bEz[c]);
                                        add_dpr(a, w, hTE[0], hTE[1], hTE[2]);
                                    }
                                }
                            }
                        }
#pragma unroll 1
                        for (int a = 0; a < rv; ++a) {
                            float px, py, pz; get_pr(a, px, py, pz);
#pragma unroll 1
                            for (int c = 0; c < CV; ++c) {
                                float spE[5];
                                ws_eval_s2_ab(px, py, pz, Ex[c], Ey[c], Ez[c], spE);
#pragma unroll 1
                                for (int b = 0; b < rq; ++b) {
                                    const float w = next_dm();
                                    float Qb[5], hQp[3], hQE[3]; load_qr(b, Qb);
                                    ws_eval_half_M(Qb, px, py, pz, hQp);
                                    ws_eval_half_M(Qb, Ex[c], Ey[c], Ez[c], hQE);
                                    add_dqr(b, w, spE);
                                    bEx[c] = fmaf(w, hQp[0], bEx[c]); bEy[c] = fmaf(w, hQp[1], bEy[c]); bEz[c] = fmaf(w, hQp[2], bEz[c]);
                                    add_dpr(a, w, hQE[0], hQE[1], hQE[2]);
                                }
                            }
                        }
                        if constexpr (EFG_CT > 0) {
#pragma unroll 1
                            for (int a = 0; a < CV; ++a) {
                                float sEE[5];
                                ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    const float w = next_dm();
                                    float hTE[3];
                                    ws_eval_half_M(Tv[b], Ex[a], Ey[a], Ez[a], hTE);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(w, sEE[m], bT[b][m]);
                                    bEx[a] = fmaf(2.0f * w, hTE[0], bEx[a]);
                                    bEy[a] = fmaf(2.0f * w, hTE[1], bEy[a]);
                                    bEz[a] = fmaf(2.0f * w, hTE[2], bEz[a]);
                                }
                            }
                        }
                    }
                }
                if (W.b2r_t3) {
                    if constexpr (CQ > 0 && B2R_DQ && CV > 0 && EFG_CT == 0) {
                        if (W.l2_rv_on || W.l2_rq_on) {
#pragma unroll 1
                            for (int a = 0; a < CV; ++a) {
                                float sEE[5];
                                ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    const float w = next_dm();
                                    float hTE[3];
                                    ws_eval_half_M(Tv[b], Ex[a], Ey[a], Ez[a], hTE);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(w, sEE[m], bT[b][m]);
                                    bEx[a] = fmaf(2.0f * w, hTE[0], bEx[a]);
                                    bEy[a] = fmaf(2.0f * w, hTE[1], bEy[a]);
                                    bEz[a] = fmaf(2.0f * w, hTE[2], bEz[a]);
                                }
                            }
                        }
                    }
                    if constexpr (CT > 0) {
#pragma unroll 1
                        for (int a = 0; a < CT; ++a) {
                            const float w = 0.1f * next_dm();
                            float g[5]; ws_eval_t3_adj(Tv[a], Tv[a], g);
#pragma unroll
                            for (int m = 0; m < 5; ++m) bT[a][m] = fmaf(3.0f * w, g[m], bT[a][m]);
                        }
                        if constexpr (CT >= 2) {
                            {
                                const float w = 0.1f * next_dm();
                                float g01[5], g00[5];
                                ws_eval_t3_adj(Tv[0], Tv[1], g01); ws_eval_t3_adj(Tv[0], Tv[0], g00);
#pragma unroll
                                for (int m = 0; m < 5; ++m) {
                                    bT[0][m] = fmaf(2.0f * w, g01[m], bT[0][m]);
                                    bT[1][m] = fmaf(w, g00[m], bT[1][m]);
                                }
                            }
                            {
                                const float w = 0.1f * next_dm();
                                float g11[5], g01[5];
                                ws_eval_t3_adj(Tv[1], Tv[1], g11); ws_eval_t3_adj(Tv[0], Tv[1], g01);
#pragma unroll
                                for (int m = 0; m < 5; ++m) {
                                    bT[0][m] = fmaf(w, g11[m], bT[0][m]);
                                    bT[1][m] = fmaf(2.0f * w, g01[m], bT[1][m]);
                                }
                            }
                        }
#pragma unroll 1
                        for (int b = 0; b < rq; ++b) {
                            float Qb[5]; load_qr(b, Qb);
#pragma unroll 1
                            for (int a = 0; a < CT; ++a) {
                                {
                                    const float w = 0.1f * next_dm();
                                    float gTT[5], gQT[5];
                                    ws_eval_t3_adj(Tv[a], Tv[a], gTT); ws_eval_t3_adj(Qb, Tv[a], gQT);
                                    add_dqr(b, w, gTT);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[a][m] = fmaf(2.0f * w, gQT[m], bT[a][m]);
                                }
                                {
                                    const float w = 0.1f * next_dm();
                                    float gQT[5], gQQ[5];
                                    ws_eval_t3_adj(Qb, Tv[a], gQT); ws_eval_t3_adj(Qb, Qb, gQQ);
                                    add_dqr(b, 2.0f * w, gQT);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[a][m] = fmaf(w, gQQ[m], bT[a][m]);
                                }
                            }
                        }
                    }
                }
            } else {
                // EXT_RX + H2 == 0: zero-stack streaming Schur-Polar (hh_u in 8-16 regs, sDh in smem, transposed sWpol!)
                uint4 hh_u[HB];
#pragma unroll
                for (int hb = 0; hb < HB; ++hb) hh_u[hb] = __ldg(Hh16 + (size_t)hb * Np + i);
#pragma unroll
                for (int hh = 0; hh < H; ++hh) sDh[hh][tid] = sc_sw * sU1[hh];
                float e2 = 0.0f;
#pragma unroll
                for (int c = 0; c < CM; ++c) {
                    e2 = fmaf(0.5f * qi[c], ph[c], e2);
                    dq_dir[c] = 0.5f * sc_sw * ph[c];
                    bphi[c]   = 0.5f * sc_sw * qi[c];
                }
                if constexpr (CV > 0) {
#pragma unroll
                    for (int k = 0; k < CV; ++k) {
                        e2 = fmaf(0.5f, pix[k] * Ex[k] + piy[k] * Ey[k] + piz[k] * Ez[k], e2);
                        dp_dirx[k] = 0.5f * sc_sw * Ex[k]; dp_diry[k] = 0.5f * sc_sw * Ey[k]; dp_dirz[k] = 0.5f * sc_sw * Ez[k];
                        bEx[k] = 0.5f * sc_sw * pix[k]; bEy[k] = 0.5f * sc_sw * piy[k]; bEz[k] = 0.5f * sc_sw * piz[k];
                    }
                }
                if constexpr (CQ == 1) {
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        e2 = fmaf(0.5f * Qi[m], Tv[0][m], e2);
                        dQ_dir[m] = 0.5f * sc_sw * Tv[0][m];
                        bT[0][m]  = 0.5f * sc_sw * Qi[m];
                    }
                }
                auto add_dqr = [&](int b, float w, const float (&v)[5]) {
                    if (b == 0) {
#pragma unroll
                        for (int m = 0; m < 5; ++m) dQr_ext[0][m] = fmaf(w, v[m], dQr_ext[0][m]);
                    } else if (b == 1) {
#pragma unroll
                        for (int m = 0; m < 5; ++m) dQr_ext[1][m] = fmaf(w, v[m], dQr_ext[1][m]);
                    } else {
#pragma unroll
                        for (int m = 0; m < 5; ++m) dQr_ext[2][m] = fmaf(w, v[m], dQr_ext[2][m]);
                    }
                };
                auto get_pr = [&](int a, float& px, float& py, float& pz) {
                    if (a == 0)      { px = prx[0]; py = pry[0]; pz = prz[0]; }
                    else if (a == 1) { px = prx[1]; py = pry[1]; pz = prz[1]; }
                    else if (a == 2) { px = prx[2]; py = pry[2]; pz = prz[2]; }
                    else             { px = prx[3]; py = pry[3]; pz = prz[3]; }
                };
                auto add_dpr = [&](int a, float w, float gx, float gy, float gz) {
                    if (a == 0)      { dprx[0] = fmaf(w, gx, dprx[0]); dpry[0] = fmaf(w, gy, dpry[0]); dprz[0] = fmaf(w, gz, dprz[0]); }
                    else if (a == 1) { dprx[1] = fmaf(w, gx, dprx[1]); dpry[1] = fmaf(w, gy, dpry[1]); dprz[1] = fmaf(w, gz, dprz[1]); }
                    else if (a == 2) { dprx[2] = fmaf(w, gx, dprx[2]); dpry[2] = fmaf(w, gy, dpry[2]); dprz[2] = fmaf(w, gz, dprz[2]); }
                    else             { dprx[3] = fmaf(w, gx, dprx[3]); dpry[3] = fmaf(w, gy, dpry[3]); dprz[3] = fmaf(w, gz, dprz[3]); }
                };
                int p_idx = 0;
                auto step_pol = [&](float cf, float val) -> float {
                    const float* wp = sWpol + p_idx * H;
                    float w = sBpol[p_idx];
                    const float dpol = cf * sc_sw * val;
#pragma unroll
                    for (int hb = 0; hb < HB; ++hb) {
                        const uint4 hu = hh_u[hb];
                        float a0, a1, a2, a3, a4, a5, a6, a7;
                        unp_h2(hu.x, a0, a1); unp_h2(hu.y, a2, a3);
                        unp_h2(hu.z, a4, a5); unp_h2(hu.w, a6, a7);
                        const int b = hb * 8;
                        const float w0 = wp[b + 0], w1 = wp[b + 1], w2 = wp[b + 2], w3 = wp[b + 3];
                        const float w4 = wp[b + 4], w5 = wp[b + 5], w6 = wp[b + 6], w7 = wp[b + 7];
                        w = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, fmaf(a3, w3,
                            fmaf(a4, w4, fmaf(a5, w5, fmaf(a6, w6, fmaf(a7, w7, w))))))));
                        sDh[b + 0][tid] = fmaf(w0, dpol, sDh[b + 0][tid]);
                        sDh[b + 1][tid] = fmaf(w1, dpol, sDh[b + 1][tid]);
                        sDh[b + 2][tid] = fmaf(w2, dpol, sDh[b + 2][tid]);
                        sDh[b + 3][tid] = fmaf(w3, dpol, sDh[b + 3][tid]);
                        sDh[b + 4][tid] = fmaf(w4, dpol, sDh[b + 4][tid]);
                        sDh[b + 5][tid] = fmaf(w5, dpol, sDh[b + 5][tid]);
                        sDh[b + 6][tid] = fmaf(w6, dpol, sDh[b + 6][tid]);
                        sDh[b + 7][tid] = fmaf(w7, dpol, sDh[b + 7][tid]);
                    }
                    e2 = fmaf(cf * w, val, e2);
                    ++p_idx;
                    return cf * sc_sw * w;
                };
#pragma unroll 1
                for (int a = 0; a < CM; ++a)
#pragma unroll 1
                    for (int b = a; b < CM; ++b) {
                        const float aw = step_pol((a == b) ? 0.005f : 0.01f, ph[a] * ph[b]);
                        bphi[a] = fmaf(aw, ph[b], bphi[a]);
                        bphi[b] = fmaf(aw, ph[a], bphi[b]);
                    }
                if constexpr (CV > 0) {
#pragma unroll 1
                    for (int a = 0; a < CV; ++a)
#pragma unroll 1
                        for (int b = a; b < CV; ++b) {
                            const float aw = step_pol((a == b) ? 0.005f : 0.01f, Ex[a]*Ex[b] + Ey[a]*Ey[b] + Ez[a]*Ez[b]);
                            bEx[a] = fmaf(aw, Ex[b], bEx[a]); bEy[a] = fmaf(aw, Ey[b], bEy[a]); bEz[a] = fmaf(aw, Ez[b], bEz[a]);
                            bEx[b] = fmaf(aw, Ex[a], bEx[b]); bEy[b] = fmaf(aw, Ey[a], bEy[b]); bEz[b] = fmaf(aw, Ez[a], bEz[b]);
                        }
#pragma unroll 1
                    for (int a = 0; a < rv; ++a) {
                        float px, py, pz; get_pr(a, px, py, pz);
#pragma unroll 1
                        for (int b = 0; b < CV; ++b) {
                            const float aw = step_pol(0.1f, px*Ex[b] + py*Ey[b] + pz*Ez[b]);
                            add_dpr(a, aw, Ex[b], Ey[b], Ez[b]);
                            bEx[b] = fmaf(aw, px, bEx[b]); bEy[b] = fmaf(aw, py, bEy[b]); bEz[b] = fmaf(aw, pz, bEz[b]);
                        }
                    }
                }
                if constexpr (B2R_X) {
#pragma unroll 1
                    for (int c = 0; c < CM; ++c) {
                        const float aw = step_pol(0.1f, ph[c]);
                        bphi[c] += aw;
                    }
                }
                if constexpr (CT > 0) {
#pragma unroll 1
                    for (int a = 0; a < CT; ++a)
#pragma unroll 1
                        for (int b = a; b < CT; ++b) {
                            const float aw = step_pol((a == b) ? 0.005f : 0.01f,
                                Tv[a][0]*Tv[b][0] + Tv[a][1]*Tv[b][1] + Tv[a][2]*Tv[b][2] + Tv[a][3]*Tv[b][3] + Tv[a][4]*Tv[b][4]);
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                bT[a][m] = fmaf(aw, Tv[b][m], bT[a][m]);
                                bT[b][m] = fmaf(aw, Tv[a][m], bT[b][m]);
                            }
                        }
#pragma unroll 1
                    for (int a = 0; a < rq; ++a) {
                        float Qa[5]; load_qr(a, Qa);
#pragma unroll
                        for (int b = 0; b < CT; ++b) {
                            const float aw = step_pol(0.1f, Qa[0]*Tv[b][0] + Qa[1]*Tv[b][1] + Qa[2]*Tv[b][2] + Qa[3]*Tv[b][3] + Qa[4]*Tv[b][4]);
                            add_dqr(a, aw, Tv[b]);
#pragma unroll
                            for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(aw, Qa[m], bT[b][m]);
                        }
                    }
                }
                if (!W.l2_rv_on && !W.l2_rq_on && EFG_CT == 0) {
                    if constexpr (USE_DQ) {
                        float Q0[5]; load_qr(0, Q0);
#pragma unroll 1
                        for (int a = 0; a < CV; ++a) {
                            float sEE[5], spp[5], spE[5];
                            ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
                            ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
                            ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[a], Ey[a], Ez[a], spE);
                            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                v0 = fmaf(sEE[m], Q0[m], v0); v1 = fmaf(spp[m], Tv[0][m], v1);
                                v2 = fmaf(spE[m], Tv[0][m], v2); v3 = fmaf(spE[m], Q0[m], v3);
                            }
                            const float a0 = step_pol(0.01f, v0), a1 = step_pol(0.01f, v1);
                            const float a2 = step_pol(0.01f, v2), a3 = step_pol(0.01f, v3);
#pragma unroll
                            for (int m = 0; m < 5; ++m) {
                                dQr_ext[0][m] = fmaf(a0, sEE[m], fmaf(a3, spE[m], dQr_ext[0][m]));
                                bT[0][m] = fmaf(a1, spp[m], fmaf(a2, spE[m], bT[0][m]));
                            }
                            float hQE[3], hQp[3], hTE[3], hTp[3];
                            ws_eval_half_M(Q0, Ex[a], Ey[a], Ez[a], hQE);
                            ws_eval_half_M(Q0, prx[a], pry[a], prz[a], hQp);
                            ws_eval_half_M(Tv[0], Ex[a], Ey[a], Ez[a], hTE);
                            ws_eval_half_M(Tv[0], prx[a], pry[a], prz[a], hTp);
                            bEx[a]  = fmaf(2.0f * a0, hQE[0], fmaf(a2, hTp[0], fmaf(a3, hQp[0], bEx[a])));
                            bEy[a]  = fmaf(2.0f * a0, hQE[1], fmaf(a2, hTp[1], fmaf(a3, hQp[1], bEy[a])));
                            bEz[a]  = fmaf(2.0f * a0, hQE[2], fmaf(a2, hTp[2], fmaf(a3, hQp[2], bEz[a])));
                            dprx[a] = fmaf(2.0f * a1, hTp[0], fmaf(a2, hTE[0], fmaf(a3, hQE[0], dprx[a])));
                            dpry[a] = fmaf(2.0f * a1, hTp[1], fmaf(a2, hTE[1], fmaf(a3, hQE[1], dpry[a])));
                            dprz[a] = fmaf(2.0f * a1, hTp[2], fmaf(a2, hTE[2], fmaf(a3, hQE[2], dprz[a])));
                        }
                    }
                } else if constexpr (CV > 0) {
                    if (HAS_T_TRI || (CQ == 0 && rq > 0)) {
#pragma unroll 1
                        for (int a = 0; a < CV; ++a) {
                            float sEE[5];
                            ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll 1
                            for (int b = 0; b < rq; ++b) {
                                float Qb[5], hQE[3]; load_qr(b, Qb);
                                float s = 0.0f;
#pragma unroll
                                for (int m = 0; m < 5; ++m) s = fmaf(sEE[m], Qb[m], s);
                                const float aw = step_pol(0.01f, s);
                                ws_eval_half_M(Qb, Ex[a], Ey[a], Ez[a], hQE);
                                add_dqr(b, aw, sEE);
                                bEx[a] = fmaf(2.0f * aw, hQE[0], bEx[a]);
                                bEy[a] = fmaf(2.0f * aw, hQE[1], bEy[a]);
                                bEz[a] = fmaf(2.0f * aw, hQE[2], bEz[a]);
                            }
                        }
                        if constexpr (HAS_T_TRI) {
#pragma unroll 1
                            for (int a = 0; a < rv; ++a) {
                                float px, py, pz; get_pr(a, px, py, pz);
                                float spp[5];
                                ws_eval_s2_ab(px, py, pz, px, py, pz, spp);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(spp[m], Tv[b][m], s);
                                    const float aw = step_pol(0.01f, s);
                                    float hTp[3];
                                    ws_eval_half_M(Tv[b], px, py, pz, hTp);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(aw, spp[m], bT[b][m]);
                                    add_dpr(a, 2.0f * aw, hTp[0], hTp[1], hTp[2]);
                                }
                            }
#pragma unroll 1
                            for (int a = 0; a < rv; ++a) {
                                float px, py, pz; get_pr(a, px, py, pz);
#pragma unroll 1
                                for (int c = 0; c < CV; ++c) {
                                    float spE[5];
                                    ws_eval_s2_ab(px, py, pz, Ex[c], Ey[c], Ez[c], spE);
#pragma unroll
                                    for (int b = 0; b < CT; ++b) {
                                        float s = 0.0f;
#pragma unroll
                                        for (int m = 0; m < 5; ++m) s = fmaf(spE[m], Tv[b][m], s);
                                        const float aw = step_pol(0.01f, s);
                                        float hTp[3], hTE[3];
                                        ws_eval_half_M(Tv[b], px, py, pz, hTp);
                                        ws_eval_half_M(Tv[b], Ex[c], Ey[c], Ez[c], hTE);
#pragma unroll
                                        for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(aw, spE[m], bT[b][m]);
                                        bEx[c] = fmaf(aw, hTp[0], bEx[c]); bEy[c] = fmaf(aw, hTp[1], bEy[c]); bEz[c] = fmaf(aw, hTp[2], bEz[c]);
                                        add_dpr(a, aw, hTE[0], hTE[1], hTE[2]);
                                    }
                                }
                            }
                        }
#pragma unroll 1
                        for (int a = 0; a < rv; ++a) {
                            float px, py, pz; get_pr(a, px, py, pz);
#pragma unroll 1
                            for (int c = 0; c < CV; ++c) {
                                float spE[5];
                                ws_eval_s2_ab(px, py, pz, Ex[c], Ey[c], Ez[c], spE);
#pragma unroll 1
                                for (int b = 0; b < rq; ++b) {
                                    float Qb[5], hQp[3], hQE[3]; load_qr(b, Qb);
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(spE[m], Qb[m], s);
                                    const float aw = step_pol(0.01f, s);
                                    ws_eval_half_M(Qb, px, py, pz, hQp);
                                    ws_eval_half_M(Qb, Ex[c], Ey[c], Ez[c], hQE);
                                    add_dqr(b, aw, spE);
                                    bEx[c] = fmaf(aw, hQp[0], bEx[c]); bEy[c] = fmaf(aw, hQp[1], bEy[c]); bEz[c] = fmaf(aw, hQp[2], bEz[c]);
                                    add_dpr(a, aw, hQE[0], hQE[1], hQE[2]);
                                }
                            }
                        }
                        if constexpr (EFG_CT > 0) {
#pragma unroll 1
                            for (int a = 0; a < CV; ++a) {
                                float sEE[5];
                                ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(sEE[m], Tv[b][m], s);
                                    const float aw = step_pol(0.01f, s);
                                    float hTE[3];
                                    ws_eval_half_M(Tv[b], Ex[a], Ey[a], Ez[a], hTE);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(aw, sEE[m], bT[b][m]);
                                    bEx[a] = fmaf(2.0f * aw, hTE[0], bEx[a]);
                                    bEy[a] = fmaf(2.0f * aw, hTE[1], bEy[a]);
                                    bEz[a] = fmaf(2.0f * aw, hTE[2], bEz[a]);
                                }
                            }
                        }
                    }
                }
                if (W.b2r_t3) {
                    if constexpr (CQ > 0 && B2R_DQ && CV > 0 && EFG_CT == 0) {
                        if (W.l2_rv_on || W.l2_rq_on) {
#pragma unroll 1
                            for (int a = 0; a < CV; ++a) {
                                float sEE[5];
                                ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
#pragma unroll
                                for (int b = 0; b < CT; ++b) {
                                    float s = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) s = fmaf(sEE[m], Tv[b][m], s);
                                    const float aw = step_pol(0.01f, s);
                                    float hTE[3];
                                    ws_eval_half_M(Tv[b], Ex[a], Ey[a], Ez[a], hTE);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[b][m] = fmaf(aw, sEE[m], bT[b][m]);
                                    bEx[a] = fmaf(2.0f * aw, hTE[0], bEx[a]);
                                    bEy[a] = fmaf(2.0f * aw, hTE[1], bEy[a]);
                                    bEz[a] = fmaf(2.0f * aw, hTE[2], bEz[a]);
                                }
                            }
                        }
                    }
                    if constexpr (CT > 0) {
#pragma unroll 1
                        for (int a = 0; a < CT; ++a) {
                            float g[5]; ws_eval_t3_adj(Tv[a], Tv[a], g);
                            float val = 0.0f;
#pragma unroll
                            for (int m = 0; m < 5; ++m) val = fmaf(g[m], Tv[a][m], val);
                            const float aw = step_pol(0.01f, val);
#pragma unroll
                            for (int m = 0; m < 5; ++m) bT[a][m] = fmaf(3.0f * aw, g[m], bT[a][m]);
                        }
                        if constexpr (CT >= 2) {
                            {
                                float g00[5], g01[5];
                                ws_eval_t3_adj(Tv[0], Tv[0], g00); ws_eval_t3_adj(Tv[0], Tv[1], g01);
                                float val = 0.0f;
#pragma unroll
                                for (int m = 0; m < 5; ++m) val = fmaf(g00[m], Tv[1][m], val);
                                const float aw = step_pol(0.01f, val);
#pragma unroll
                                for (int m = 0; m < 5; ++m) {
                                    bT[0][m] = fmaf(2.0f * aw, g01[m], bT[0][m]);
                                    bT[1][m] = fmaf(aw, g00[m], bT[1][m]);
                                }
                            }
                            {
                                float g11[5], g01[5];
                                ws_eval_t3_adj(Tv[1], Tv[1], g11); ws_eval_t3_adj(Tv[0], Tv[1], g01);
                                float val = 0.0f;
#pragma unroll
                                for (int m = 0; m < 5; ++m) val = fmaf(g11[m], Tv[0][m], val);
                                const float aw = step_pol(0.01f, val);
#pragma unroll
                                for (int m = 0; m < 5; ++m) {
                                    bT[0][m] = fmaf(aw, g11[m], bT[0][m]);
                                    bT[1][m] = fmaf(2.0f * aw, g01[m], bT[1][m]);
                                }
                            }
                        }
#pragma unroll 1
                        for (int b = 0; b < rq; ++b) {
                            float Qb[5]; load_qr(b, Qb);
#pragma unroll 1
                            for (int a = 0; a < CT; ++a) {
                                {
                                    float gTT[5], gQT[5];
                                    ws_eval_t3_adj(Tv[a], Tv[a], gTT); ws_eval_t3_adj(Qb, Tv[a], gQT);
                                    float val = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) val = fmaf(gTT[m], Qb[m], val);
                                    const float aw = step_pol(0.01f, val);
                                    add_dqr(b, aw, gTT);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[a][m] = fmaf(2.0f * aw, gQT[m], bT[a][m]);
                                }
                                {
                                    float gQT[5], gQQ[5];
                                    ws_eval_t3_adj(Qb, Tv[a], gQT); ws_eval_t3_adj(Qb, Qb, gQQ);
                                    float val = 0.0f;
#pragma unroll
                                    for (int m = 0; m < 5; ++m) val = fmaf(gQQ[m], Tv[a][m], val);
                                    const float aw = step_pol(0.01f, val);
                                    add_dqr(b, 2.0f * aw, gQT);
#pragma unroll
                                    for (int m = 0; m < 5; ++m) bT[a][m] = fmaf(aw, gQQ[m], bT[a][m]);
                                }
                            }
                        }
                    }
                }
                const float eml_tot = Eml[i] + W.scale * e2;
                if (Eg_out) e_atom = (HAS_SW ? (swi * eml_tot + __ldg(bez_in + i)) : eml_tot) + sE0z;
                else        Eml[i] = eml_tot;
#pragma unroll
                for (int hb = 0; hb < HB; ++hb) {
                    const int b = hb * 8;
                    dHh16_out[(size_t)hb * Np + i] = make_uint4(
                        pk_h2(sDh[b + 0][tid], sDh[b + 1][tid]), pk_h2(sDh[b + 2][tid], sDh[b + 3][tid]),
                        pk_h2(sDh[b + 4][tid], sDh[b + 5][tid]), pk_h2(sDh[b + 6][tid], sDh[b + 7][tid]));
                }
            }
        } else if constexpr (H2 > 0) {
            float z[H2];
#pragma unroll
            for (int h = 0; h < H2; ++h) z[h] = sAl2[h];
#pragma unroll 1
            for (int hb = 0; hb < HB; ++hb) {
                const uint4 hu = __ldg(Hh16 + (size_t)hb * Np + i);
                float a[8];
                unp_h2(hu.x, a[0], a[1]); unp_h2(hu.y, a[2], a[3]);
                unp_h2(hu.z, a[4], a[5]); unp_h2(hu.w, a[6], a[7]);
#pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const float* wr = sW3 + (hb * 8 + q) * H2;
                    const float aq = a[q];
#pragma unroll
                    for (int h = 0; h < H2; ++h) z[h] = fmaf(aq, wr[h], z[h]);
                }
            }
            {
                float mv[D2f];
                int idx = 0;
#pragma unroll
                for (int c = 0; c < CM; ++c) mv[idx++] = ph[c];
#pragma unroll
                for (int c = 0; c < CM; ++c) mv[idx++] = qi[c] * ph[c];
                if constexpr (CV > 0) {
#pragma unroll
                    for (int a = 0; a < CV; ++a)
#pragma unroll
                        for (int b = 0; b < CV; ++b)
                            mv[idx++] = prx[a] * Ex[b] + pry[a] * Ey[b] + prz[a] * Ez[b];
#pragma unroll
                    for (int a = 0; a < CV; ++a)
#pragma unroll
                        for (int b = a; b < CV; ++b)
                            mv[idx++] = Ex[a] * Ex[b] + Ey[a] * Ey[b] + Ez[a] * Ez[b];
                }
                if constexpr (B2R_X) {
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = a; b < CM; ++b)
                            mv[idx++] = ph[a] * ph[b];
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = 0; b < CM; ++b)
                            if (a != b) mv[idx++] = qi[a] * ph[b];
                }
                if constexpr (CQ == 1) {
                    mv[idx++] = Qri[0]*Tv[0][0] + Qri[1]*Tv[0][1] + Qri[2]*Tv[0][2] + Qri[3]*Tv[0][3] + Qri[4]*Tv[0][4];
                    mv[idx++] = Tv[0][0]*Tv[0][0] + Tv[0][1]*Tv[0][1] + Tv[0][2]*Tv[0][2] + Tv[0][3]*Tv[0][3] + Tv[0][4]*Tv[0][4];
                }
                if constexpr (USE_DQ) {
#pragma unroll
                    for (int a = 0; a < CV; ++a) {
                        float sEE[5], spp[5], spE[5];
                        ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
                        ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
                        ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[a], Ey[a], Ez[a], spE);
                        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                        for (int m = 0; m < 5; ++m) {
                            v0 = fmaf(sEE[m], Qri[m], v0);
                            v1 = fmaf(spp[m], Tv[0][m],  v1);
                            v2 = fmaf(spE[m], Tv[0][m],  v2);
                            v3 = fmaf(spE[m], Qri[m], v3);
                        }
                        mv[idx++] = v0; mv[idx++] = v1; mv[idx++] = v2; mv[idx++] = v3;
                    }
                }
#pragma unroll 1
                for (int d = 0; d < D2f; ++d) {
                    const float* wr = sW3 + (H + d) * H2;
                    const float mvd = mv[d];
#pragma unroll
                    for (int h = 0; h < H2; ++h) z[h] = fmaf(mvd, wr[h], z[h]);
                }
            }
            float e2 = 0.0f;
#pragma unroll
            for (int h = 0; h < H2; ++h) {
                const float zv = z[h];
                const float sg = 1.0f / (1.0f + __expf(-zv));
                const float act = zv * sg;
                const float u2v = sU2[h];
                e2 = fmaf(u2v, act, e2);
                z[h] = sc_sw * u2v * (sg + act * (1.0f - sg));  // overwrite z with dz
            }
            const float eml_tot = Eml[i] + W.scale * e2;
            if (Eg_out) e_atom = (HAS_SW ? (swi * eml_tot + __ldg(bez_in + i)) : eml_tot) + sE0z;
            else        Eml[i] = eml_tot;

#pragma unroll 1
            for (int hb = 0; hb < HB; ++hb) {
                float dh[8];
#pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const int hh = hb * 8 + q;
                    float v = sc_sw * sU1[hh];
                    const float* wr = sW3 + hh * H2;
#pragma unroll
                    for (int h = 0; h < H2; ++h) v = fmaf(wr[h], z[h], v);
                    dh[q] = v;
                }
                dHh16_out[(size_t)hb * Np + i] = make_uint4(
                    pk_h2(dh[0], dh[1]), pk_h2(dh[2], dh[3]), pk_h2(dh[4], dh[5]), pk_h2(dh[6], dh[7]));
            }
            {
                float dm[D2f];
#pragma unroll 1
                for (int d = 0; d < D2f; ++d) {
                    const float* wr = sW3 + (H + d) * H2;
                    float w = 0.0f;
#pragma unroll
                    for (int h = 0; h < H2; ++h) w = fmaf(wr[h], z[h], w);
                    dm[d] = w;
                }
                int idx = 0;
#pragma unroll
                for (int c = 0; c < CM; ++c) bphi[c] = dm[idx++];
#pragma unroll
                for (int c = 0; c < CM; ++c) {
                    const float w = dm[idx++];
                    bphi[c] = fmaf(w, qi[c], bphi[c]);
                    dq_dir[c] = w * ph[c];
                }
                if constexpr (CV > 0) {
#pragma unroll
                    for (int a = 0; a < CV; ++a)
#pragma unroll
                        for (int b = 0; b < CV; ++b) {
                            const float w = dm[idx++];
                            dprx[a] = fmaf(w, Ex[b], dprx[a]);
                            dpry[a] = fmaf(w, Ey[b], dpry[a]);
                            dprz[a] = fmaf(w, Ez[b], dprz[a]);
                            bEx[b] = fmaf(w, prx[a], bEx[b]);
                            bEy[b] = fmaf(w, pry[a], bEy[b]);
                            bEz[b] = fmaf(w, prz[a], bEz[b]);
                        }
#pragma unroll
                    for (int a = 0; a < CV; ++a)
#pragma unroll
                        for (int b = a; b < CV; ++b) {
                            const float w = dm[idx++];
                            bEx[a] = fmaf(w, Ex[b], bEx[a]); bEy[a] = fmaf(w, Ey[b], bEy[a]); bEz[a] = fmaf(w, Ez[b], bEz[a]);
                            bEx[b] = fmaf(w, Ex[a], bEx[b]); bEy[b] = fmaf(w, Ey[a], bEy[b]); bEz[b] = fmaf(w, Ez[a], bEz[b]);
                        }
                }
                if constexpr (B2R_X) {
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = a; b < CM; ++b) {
                            const float w = dm[idx++];
                            bphi[a] = fmaf(w, ph[b], bphi[a]);
                            bphi[b] = fmaf(w, ph[a], bphi[b]);
                        }
#pragma unroll
                    for (int a = 0; a < CM; ++a)
#pragma unroll
                        for (int b = 0; b < CM; ++b)
                            if (a != b) {
                                const float w = dm[idx++];
                                dq_dir[a] = fmaf(w, ph[b], dq_dir[a]);
                                bphi[b]   = fmaf(w, qi[a], bphi[b]);
                            }
                }
                if constexpr (CQ == 1) {
                    const float wqt = dm[idx++];
                    const float wtt = dm[idx++];
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        dQr[m] = wqt * Tv[0][m];
                        bT[0][m] = fmaf(2.0f * wtt, Tv[0][m], wqt * Qri[m]);
                    }
                }
                if constexpr (USE_DQ) {
#pragma unroll
                    for (int a = 0; a < CV; ++a) {
                        const float w0 = dm[idx++], w1 = dm[idx++], w2 = dm[idx++], w3 = dm[idx++];
                        float sEE[5], spp[5], spE[5];
                        ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
                        ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
                        ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[a], Ey[a], Ez[a], spE);
#pragma unroll
                        for (int m = 0; m < 5; ++m) {
                            dQr[m]   = fmaf(w0, sEE[m], fmaf(w3, spE[m], dQr[m]));
                            bT[0][m] = fmaf(w1, spp[m], fmaf(w2, spE[m], bT[0][m]));
                        }
                        float hQE[3], hQp[3], hTE[3], hTp[3];
                        ws_eval_half_M(Qri, Ex[a], Ey[a], Ez[a], hQE);
                        ws_eval_half_M(Qri, prx[a], pry[a], prz[a], hQp);
                        ws_eval_half_M(Tv[0], Ex[a], Ey[a], Ez[a], hTE);
                        ws_eval_half_M(Tv[0], prx[a], pry[a], prz[a], hTp);
                        bEx[a]  = fmaf(2.0f * w0, hQE[0], fmaf(w2, hTp[0], fmaf(w3, hQp[0], bEx[a])));
                        bEy[a]  = fmaf(2.0f * w0, hQE[1], fmaf(w2, hTp[1], fmaf(w3, hQp[1], bEy[a])));
                        bEz[a]  = fmaf(2.0f * w0, hQE[2], fmaf(w2, hTp[2], fmaf(w3, hQp[2], bEz[a])));
                        dprx[a] = fmaf(2.0f * w1, hTp[0], fmaf(w2, hTE[0], fmaf(w3, hQE[0], dprx[a])));
                        dpry[a] = fmaf(2.0f * w1, hTp[1], fmaf(w2, hTE[1], fmaf(w3, hQE[1], dpry[a])));
                        dprz[a] = fmaf(2.0f * w1, hTp[2], fmaf(w2, hTE[2], fmaf(w3, hQE[2], dprz[a])));
                    }
                }
            }
        } else {
            // H2 == 0: Pure Zero-MLP Schur-Polar quadratic susceptibility readout
            float pol[Npol];
#pragma unroll
            for (int p = 0; p < Npol; ++p) pol[p] = sBpol[p];
#pragma unroll 1
            for (int hb = 0; hb < HB; ++hb) {
                const uint4 hu = __ldg(Hh16 + (size_t)hb * Np + i);
                float a[8];
                unp_h2(hu.x, a[0], a[1]); unp_h2(hu.y, a[2], a[3]);
                unp_h2(hu.z, a[4], a[5]); unp_h2(hu.w, a[6], a[7]);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float* wr = sWpol + (hb * 8 + q) * Npol;
                    const float aq = a[q];
#pragma unroll
                    for (int p = 0; p < Npol; ++p) pol[p] = fmaf(aq, wr[p], pol[p]);
                }
            }
            float e2 = 0.0f;
#pragma unroll
            for (int c = 0; c < CM; ++c) {
                e2 = fmaf(0.5f * qi[c], ph[c], e2);
                dq_dir[c] = 0.5f * sc_sw * ph[c];
                bphi[c]   = 0.5f * sc_sw * qi[c];
            }
            if constexpr (CV > 0) {
#pragma unroll
                for (int k = 0; k < CV; ++k) {
                    e2 = fmaf(0.5f, pix[k] * Ex[k] + piy[k] * Ey[k] + piz[k] * Ez[k], e2);
                    dp_dirx[k] = 0.5f * sc_sw * Ex[k]; dp_diry[k] = 0.5f * sc_sw * Ey[k]; dp_dirz[k] = 0.5f * sc_sw * Ez[k];
                    bEx[k] = 0.5f * sc_sw * pix[k]; bEy[k] = 0.5f * sc_sw * piy[k]; bEz[k] = 0.5f * sc_sw * piz[k];
                }
            }
            if constexpr (CQ == 1) {
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    e2 = fmaf(0.5f * Qi[m], Tv[0][m], e2);
                    dQ_dir[m] = 0.5f * sc_sw * Tv[0][m];
                    bT[0][m]  = 0.5f * sc_sw * Qi[m];
                }
            }
            int idx = 0;
#pragma unroll
            for (int a = 0; a < CM; ++a)
#pragma unroll
                for (int b = a; b < CM; ++b) {
                    const float cf = (a == b) ? 0.005f : 0.01f;
                    const float w = pol[idx];
                    const float pa = ph[a], pb = ph[b];
                    e2 = fmaf(cf * w, pa * pb, e2);
                    pol[idx] = cf * sc_sw * pa * pb;
                    const float aw = cf * sc_sw * w;
                    bphi[a] = fmaf(aw, pb, bphi[a]);
                    bphi[b] = fmaf(aw, pa, bphi[b]);
                    ++idx;
                }
            if constexpr (CV > 0) {
#pragma unroll
                for (int a = 0; a < CV; ++a)
#pragma unroll
                    for (int b = a; b < CV; ++b) {
                        const float cf = (a == b) ? 0.005f : 0.01f;
                        const float w = pol[idx];
                        const float s = Ex[a] * Ex[b] + Ey[a] * Ey[b] + Ez[a] * Ez[b];
                        e2 = fmaf(cf * w, s, e2);
                        pol[idx] = cf * sc_sw * s;
                        const float aw = cf * sc_sw * w;
                        bEx[a] = fmaf(aw, Ex[b], bEx[a]); bEy[a] = fmaf(aw, Ey[b], bEy[a]); bEz[a] = fmaf(aw, Ez[b], bEz[a]);
                        bEx[b] = fmaf(aw, Ex[a], bEx[b]); bEy[b] = fmaf(aw, Ey[a], bEy[b]); bEz[b] = fmaf(aw, Ez[a], bEz[b]);
                        ++idx;
                    }
#pragma unroll
                for (int a = 0; a < CV; ++a)
#pragma unroll
                    for (int b = 0; b < CV; ++b) {
                        const float cf = 0.1f;
                        const float w = pol[idx];
                        const float s = prx[a] * Ex[b] + pry[a] * Ey[b] + prz[a] * Ez[b];
                        e2 = fmaf(cf * w, s, e2);
                        pol[idx] = cf * sc_sw * s;
                        const float aw = cf * sc_sw * w;
                        dprx[a] = fmaf(aw, Ex[b], dprx[a]); dpry[a] = fmaf(aw, Ey[b], dpry[a]); dprz[a] = fmaf(aw, Ez[b], dprz[a]);
                        bEx[b] = fmaf(aw, prx[a], bEx[b]); bEy[b] = fmaf(aw, pry[a], bEy[b]); bEz[b] = fmaf(aw, prz[a], bEz[b]);
                        ++idx;
                    }
            }
            if constexpr (B2R_X) {
#pragma unroll
                for (int c = 0; c < CM; ++c) {
                    const float cf = 0.1f;
                    const float w = pol[idx];
                    e2 = fmaf(cf * w, ph[c], e2);
                    pol[idx] = cf * sc_sw * ph[c];
                    bphi[c]  = fmaf(cf * sc_sw, w, bphi[c]);
                    ++idx;
                }
            }
            if constexpr (CQ == 1) {
                {
                    const float cf = 0.005f;
                    const float w = pol[idx];
                    const float s = Tv[0][0]*Tv[0][0] + Tv[0][1]*Tv[0][1] + Tv[0][2]*Tv[0][2] + Tv[0][3]*Tv[0][3] + Tv[0][4]*Tv[0][4];
                    e2 = fmaf(cf * w, s, e2);
                    pol[idx] = cf * sc_sw * s;
                    const float aw2 = 2.0f * cf * sc_sw * w;
#pragma unroll
                    for (int m = 0; m < 5; ++m) bT[0][m] = fmaf(aw2, Tv[0][m], bT[0][m]);
                    ++idx;
                }
                {
                    const float cf = 0.1f;
                    const float w = pol[idx];
                    const float s = Qri[0]*Tv[0][0] + Qri[1]*Tv[0][1] + Qri[2]*Tv[0][2] + Qri[3]*Tv[0][3] + Qri[4]*Tv[0][4];
                    e2 = fmaf(cf * w, s, e2);
                    pol[idx] = cf * sc_sw * s;
                    const float aw = cf * sc_sw * w;
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        dQr[m]   = fmaf(aw, Tv[0][m], dQr[m]);
                        bT[0][m] = fmaf(aw, Qri[m], bT[0][m]);
                    }
                    ++idx;
                }
            }
            if constexpr (USE_DQ) {
#pragma unroll
                for (int a = 0; a < CV; ++a) {
                    const float cf = 0.01f;
                    float sEE[5], spp[5], spE[5];
                    ws_eval_s2_ab(Ex[a], Ey[a], Ez[a], Ex[a], Ey[a], Ez[a], sEE);
                    ws_eval_s2_ab(prx[a], pry[a], prz[a], prx[a], pry[a], prz[a], spp);
                    ws_eval_s2_ab(prx[a], pry[a], prz[a], Ex[a], Ey[a], Ez[a], spE);
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        v0 = fmaf(sEE[m], Qri[m], v0);
                        v1 = fmaf(spp[m], Tv[0][m], v1);
                        v2 = fmaf(spE[m], Tv[0][m], v2);
                        v3 = fmaf(spE[m], Qri[m], v3);
                    }
                    const float w0 = pol[idx + 0], w1 = pol[idx + 1], w2 = pol[idx + 2], w3 = pol[idx + 3];
                    e2 = fmaf(cf, w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3, e2);
                    pol[idx + 0] = cf * sc_sw * v0;
                    pol[idx + 1] = cf * sc_sw * v1;
                    pol[idx + 2] = cf * sc_sw * v2;
                    pol[idx + 3] = cf * sc_sw * v3;
                    const float a0 = cf * sc_sw * w0, a1 = cf * sc_sw * w1, a2 = cf * sc_sw * w2, a3 = cf * sc_sw * w3;
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        dQr[m]   = fmaf(a0, sEE[m], fmaf(a3, spE[m], dQr[m]));
                        bT[0][m] = fmaf(a1, spp[m], fmaf(a2, spE[m], bT[0][m]));
                    }
                    float hQE[3], hQp[3], hTE[3], hTp[3];
                    ws_eval_half_M(Qri, Ex[a], Ey[a], Ez[a], hQE);
                    ws_eval_half_M(Qri, prx[a], pry[a], prz[a], hQp);
                    ws_eval_half_M(Tv[0], Ex[a], Ey[a], Ez[a], hTE);
                    ws_eval_half_M(Tv[0], prx[a], pry[a], prz[a], hTp);
                    bEx[a]  = fmaf(2.0f * a0, hQE[0], fmaf(a2, hTp[0], fmaf(a3, hQp[0], bEx[a])));
                    bEy[a]  = fmaf(2.0f * a0, hQE[1], fmaf(a2, hTp[1], fmaf(a3, hQp[1], bEy[a])));
                    bEz[a]  = fmaf(2.0f * a0, hQE[2], fmaf(a2, hTp[2], fmaf(a3, hQp[2], bEz[a])));
                    dprx[a] = fmaf(2.0f * a1, hTp[0], fmaf(a2, hTE[0], fmaf(a3, hQE[0], dprx[a])));
                    dpry[a] = fmaf(2.0f * a1, hTp[1], fmaf(a2, hTE[1], fmaf(a3, hQE[1], dpry[a])));
                    dprz[a] = fmaf(2.0f * a1, hTp[2], fmaf(a2, hTE[2], fmaf(a3, hQE[2], dprz[a])));
                    idx += 4;
                }
            }
            const float eml_tot = Eml[i] + W.scale * e2;
            if (Eg_out) e_atom = (HAS_SW ? (swi * eml_tot + __ldg(bez_in + i)) : eml_tot) + sE0z;
            else        Eml[i] = eml_tot;

#pragma unroll 1
            for (int hb = 0; hb < HB; ++hb) {
                float dh[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int hh = hb * 8 + q;
                    float v = sc_sw * sU1[hh];
                    const float* wr = sWpol + hh * Npol;
#pragma unroll
                    for (int p = 0; p < Npol; ++p) v = fmaf(wr[p], pol[p], v);
                    dh[q] = v;
                }
                dHh16_out[(size_t)hb * Np + i] = make_uint4(
                    pk_h2(dh[0], dh[1]), pk_h2(dh[2], dh[3]), pk_h2(dh[4], dh[5]), pk_h2(dh[6], dh[7]));
            }
        }

        if constexpr (EXT_RX) {
            if (W.b2r_vr) {
                if constexpr (CV > 0) {
                    dVr16_out[i] = make_uint4(
                        pk_h2(dprx[0], (W.Crv >= 2) ? dprx[1] : 0.0f),
                        pk_h2(dpry[0], (W.Crv >= 2) ? dpry[1] : 0.0f),
                        pk_h2(dprz[0], (W.Crv >= 2) ? dprz[1] : 0.0f), 0u);
                    if (W.Crv > 2) {
                        dVr16_out[(size_t)Np + i] = make_uint4(
                            pk_h2(dprx[2], (W.Crv >= 4) ? dprx[3] : 0.0f),
                            pk_h2(dpry[2], (W.Crv >= 4) ? dpry[3] : 0.0f),
                            pk_h2(dprz[2], (W.Crv >= 4) ? dprz[3] : 0.0f), 0u);
                    }
                }
            } else if constexpr (CV > 0) {
#pragma unroll
                for (int k = 0; k < CV; ++k) { dp_dirx[k] += dprx[k]; dp_diry[k] += dpry[k]; dp_dirz[k] += dprz[k]; }
            }
            if (W.b2r_use_qr) {
                if (W.Crq >= 1) W.b2r_dQr[i] = make_uint4(pk_h2(dQr_ext[0][0], dQr_ext[0][1]), pk_h2(dQr_ext[0][2], dQr_ext[0][3]), pk_h2(dQr_ext[0][4], 0.0f), 0u);
                if (W.Crq >= 2) W.b2r_dQr[(size_t)Np + i] = make_uint4(pk_h2(dQr_ext[1][0], dQr_ext[1][1]), pk_h2(dQr_ext[1][2], dQr_ext[1][3]), pk_h2(dQr_ext[1][4], 0.0f), 0u);
                if (W.Crq >= 3) W.b2r_dQr[(size_t)2 * Np + i] = make_uint4(pk_h2(dQr_ext[2][0], dQr_ext[2][1]), pk_h2(dQr_ext[2][2], dQr_ext[2][3]), pk_h2(dQr_ext[2][4], 0.0f), 0u);
            } else if constexpr (CQ == 1) {
#pragma unroll
                for (int m = 0; m < 5; ++m) dQ_dir[m] += dQr_ext[0][m];
            }
        } else if constexpr (B2R_VR) {
            if constexpr (CV > 0) {
                dVr16_out[i] = make_uint4(
                    pk_h2(dprx[0], (CV == 2) ? dprx[1] : 0.0f),
                    pk_h2(dpry[0], (CV == 2) ? dpry[1] : 0.0f),
                    pk_h2(dprz[0], (CV == 2) ? dprz[1] : 0.0f), 0u);
            }
            if constexpr (CQ == 1) {
                W.b2r_dQr[i] = make_uint4(pk_h2(dQr[0], dQr[1]), pk_h2(dQr[2], dQr[3]), pk_h2(dQr[4], 0.0f), 0u);
            }
        } else {
            if constexpr (CV > 0) {
#pragma unroll
                for (int k = 0; k < CV; ++k) { dp_dirx[k] += dprx[k]; dp_diry[k] += dpry[k]; dp_dirz[k] += dprz[k]; }
            }
            if constexpr (CQ == 1) {
#pragma unroll
                for (int m = 0; m < 5; ++m) dQ_dir[m] += dQr[m];
            }
        }

        if constexpr (PACK20) {
            rbar_q_out[i] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(pix[0], piy[0]),
                                       pk_h2(piz[0], bphi[0]), pk_h2(bphi[1], bEx[0]));
            rbar_z_out[i] = pk_h2(bEy[0], bEz[0]);
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dp_dirx[0], dp_diry[0]);
            reinterpret_cast<float*>(dsend_dir_out + (size_t)Np)[i] = dp_dirz[0];
        } else if constexpr (PACK32EFG1) {
            // V30 PACK32EFG1: 15 halfs = 30 B inside ONE 32B cache sector (ZERO Qi!)
            rbar_q_out[(size_t)2 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(bphi[0], bphi[1]),
                                                       pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]));
            rbar_q_out[(size_t)2 * i + 1] = make_uint4(pk_h2(bEy[0], bEz[0]), pk_h2(bT[0][0], bT[0][1]),
                                                       pk_h2(bT[0][2], bT[0][3]), pk_h2(bT[0][4], 0.0f));
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dp_dirx[0], dp_diry[0]);
            reinterpret_cast<float*>(dsend_dir_out + (size_t)Np)[i] = dp_dirz[0];
        } else if constexpr (PACK40EFG2) {
            // V30 PACK40EFG2: 20 halfs = 40 B inside 48B cacheline (bT[0..1], ZERO Qi!)
            rbar_q_out[(size_t)3 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(bphi[0], bphi[1]),
                                                       pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]));
            rbar_q_out[(size_t)3 * i + 1] = make_uint4(pk_h2(bEy[0], bEz[0]), pk_h2(bT[0][0], bT[0][1]),
                                                       pk_h2(bT[0][2], bT[0][3]), pk_h2(bT[0][4], bT[1][0]));
            rbar_q_out[(size_t)3 * i + 2] = make_uint4(pk_h2(bT[1][1], bT[1][2]), pk_h2(bT[1][3], bT[1][4]), 0u, 0u);
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dp_dirx[0], dp_diry[0]);
            reinterpret_cast<float*>(dsend_dir_out + (size_t)Np)[i] = dp_dirz[0];
        } else if constexpr (PACK40Q) {
            // V25 PACK40Q: 20 halfs = 40 B inside 48 B cacheline (exact same bandwidth as PACK40!)
            rbar_q_out[(size_t)3 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(bphi[0], bphi[1]),
                                                       pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]));
            rbar_q_out[(size_t)3 * i + 1] = make_uint4(pk_h2(bEy[0], bEz[0]), pk_h2(Qi[0], Qi[1]),
                                                       pk_h2(Qi[2], Qi[3]), pk_h2(Qi[4], bT[0][0]));
            rbar_q_out[(size_t)3 * i + 2] = make_uint4(pk_h2(bT[0][1], bT[0][2]), pk_h2(bT[0][3], bT[0][4]), 0u, 0u);
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dp_dirx[0], dp_diry[0]);
            dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirz[0], dQ_dir[0], dQ_dir[1], dQ_dir[2]);
            reinterpret_cast<float2*>(dsend_dir_out + (size_t)2 * Np)[i] = make_float2(dQ_dir[3], dQ_dir[4]);
        } else if constexpr (PACK40Q4D1) {
            // V31 PACK40Q4D1: CM=4, CV=1, EFG_CT=1 -> 19 halfs (38 B) in 48B cacheline!
            rbar_q_out[(size_t)3 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(qi[2], qi[3]),
                                                       pk_h2(bphi[0], bphi[1]), pk_h2(bphi[2], bphi[3]));
            rbar_q_out[(size_t)3 * i + 1] = make_uint4(pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]),
                                                       pk_h2(bEy[0], bEz[0]), pk_h2(bT[0][0], bT[0][1]));
            rbar_q_out[(size_t)3 * i + 2] = make_uint4(pk_h2(bT[0][2], bT[0][3]), pk_h2(bT[0][4], 0.0f), 0u, 0u);
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
            dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirx[0], dp_diry[0], dp_dirz[0], 0.0f);
        } else if constexpr (PACK64EFG2) {
            // V30/V31 PACK64EFG2: CV=2, EFG_CT=2 (CM=4 or CM=2) in ONE 64-byte aligned cacheline (bT[0..1], ZERO Qi!)
            const float q2v = (CM == 4) ? qi[2] : 0.0f, q3v = (CM == 4) ? qi[3] : 0.0f;
            const float b2v = (CM == 4) ? bphi[2] : 0.0f, b3v = (CM == 4) ? bphi[3] : 0.0f;
            rbar_q_out[(size_t)4 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(q2v, q3v),
                                                       pk_h2(bphi[0], bphi[1]), pk_h2(b2v, b3v));
            rbar_q_out[(size_t)4 * i + 1] = make_uint4(pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]),
                                                       pk_h2(bEy[0], bEz[0]), pk_h2(pix[1], piy[1]));
            rbar_q_out[(size_t)4 * i + 2] = make_uint4(pk_h2(piz[1], bEx[1]), pk_h2(bEy[1], bEz[1]),
                                                       pk_h2(bT[0][0], bT[0][1]), pk_h2(bT[0][2], bT[0][3]));
            rbar_q_out[(size_t)4 * i + 3] = make_uint4(pk_h2(bT[0][4], bT[1][0]), pk_h2(bT[1][1], bT[1][2]),
                                                       pk_h2(bT[1][3], bT[1][4]), 0u);
            if constexpr (CM == 4) {
                dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
                dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirx[0], dp_dirx[1], dp_diry[0], dp_diry[1]);
                reinterpret_cast<float2*>(dsend_dir_out + (size_t)2 * Np)[i] = make_float2(dp_dirz[0], dp_dirz[1]);
            } else {
                dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dp_dirx[0], dp_dirx[1]);
                dsend_dir_out[(size_t)Np + i] = make_float4(dp_diry[0], dp_diry[1], dp_dirz[0], dp_dirz[1]);
            }
        } else if constexpr (CM == 4 && CV == 2 && CQ == 1) {
            // V26 PACK64Q: all 30 halfs (60 B) in ONE single 64-byte aligned cacheline rbar_q[4*i + 0..3] (halves L2/DRAM misses!)
            rbar_q_out[(size_t)4 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(qi[2], qi[3]),
                                                       pk_h2(bphi[0], bphi[1]), pk_h2(bphi[2], bphi[3]));
            rbar_q_out[(size_t)4 * i + 1] = make_uint4(pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]),
                                                       pk_h2(bEy[0], bEz[0]), pk_h2(pix[1], piy[1]));
            rbar_q_out[(size_t)4 * i + 2] = make_uint4(pk_h2(piz[1], bEx[1]), pk_h2(bEy[1], bEz[1]),
                                                       pk_h2(Qi[0], Qi[1]), pk_h2(Qi[2], Qi[3]));
            rbar_q_out[(size_t)4 * i + 3] = make_uint4(pk_h2(Qi[4], bT[0][0]), pk_h2(bT[0][1], bT[0][2]),
                                                       pk_h2(bT[0][3], bT[0][4]), 0u);
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
            dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirx[0], dp_dirx[1], dp_diry[0], dp_diry[1]);
            dsend_dir_out[(size_t)2 * Np + i] = make_float4(dp_dirz[0], dp_dirz[1], dQ_dir[0], dQ_dir[1]);
            dsend_dir_out[(size_t)3 * Np + i] = make_float4(dQ_dir[2], dQ_dir[3], dQ_dir[4], 0.0f);
        } else if constexpr (CM == 4 && CV == 2) {
            // V18 PACK40: 48-byte compact cacheline (15.9 MB for 331k atoms -> stays inside L2!)
            rbar_q_out[(size_t)3 * i + 0] = make_uint4(pk_h2(qi[0], qi[1]), pk_h2(qi[2], qi[3]),
                                                       pk_h2(bphi[0], bphi[1]), pk_h2(bphi[2], bphi[3]));
            rbar_q_out[(size_t)3 * i + 1] = make_uint4(pk_h2(pix[0], piy[0]), pk_h2(piz[0], bEx[0]),
                                                       pk_h2(bEy[0], bEz[0]), pk_h2(pix[1], piy[1]));
            rbar_q_out[(size_t)3 * i + 2] = make_uint4(pk_h2(piz[1], bEx[1]), pk_h2(bEy[1], bEz[1]), 0u, 0u);
            dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
            dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirx[0], dp_dirx[1], dp_diry[0], dp_diry[1]);
            reinterpret_cast<float2*>(dsend_dir_out + (size_t)2 * Np)[i] = make_float2(dp_dirz[0], dp_dirz[1]);
        } else {
            const float bp2 = (CM == 4) ? bphi[2] : 0.0f;
            const float bp3 = (CM == 4) ? bphi[3] : 0.0f;
            const float bx0 = (CV >= 1) ? bEx[0] : 0.0f, bx1 = (CV == 2) ? bEx[1] : 0.0f;
            const float by0 = (CV >= 1) ? bEy[0] : 0.0f, by1 = (CV == 2) ? bEy[1] : 0.0f;
            rbar_q_out[i] = make_uint4(pk_h2(bphi[0], bphi[1]), pk_h2(bp2, bp3), pk_h2(bx0, bx1), pk_h2(by0, by1));
            if constexpr (CV > 0) rbar_z_out[i] = pk_h2(bEz[0], (CV == 2) ? bEz[1] : 0.0f);
            if constexpr (CM == 2 && CV == 0) {
                reinterpret_cast<float2*>(dsend_dir_out)[i] = make_float2(dq_dir[0], dq_dir[1]);
            } else if constexpr (CM == 4 && CV == 0) {
                dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
            } else if constexpr (CM == 4 && CV == 1) {
                dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
                dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirx[0], dp_diry[0], dp_dirz[0], 0.0f);
            } else if constexpr (CM == 2 && CV == 2) {
                dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dp_dirx[0], dp_dirx[1]);
                dsend_dir_out[(size_t)Np + i] = make_float4(dp_diry[0], dp_diry[1], dp_dirz[0], dp_dirz[1]);
            } else if constexpr (CM == 4 && CV == 2) {
                dsend_dir_out[i] = make_float4(dq_dir[0], dq_dir[1], dq_dir[2], dq_dir[3]);
                dsend_dir_out[(size_t)Np + i] = make_float4(dp_dirx[0], dp_dirx[1], dp_diry[0], dp_diry[1]);
                reinterpret_cast<float2*>(dsend_dir_out + (size_t)2 * Np)[i] = make_float2(dp_dirz[0], dp_dirz[1]);
            }
        }
    }
    if (Eg_out) {
        float e_lane = active ? e_atom : 0.0f;
        for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
        __shared__ float sEg[4];
        if ((tid & 31) == 0) sEg[tid >> 5] = e_lane;
        __syncthreads();
        if (tid == 0) {
            atomicAdd(Eg_out, sEg[0] + sEg[1] + sEg[2] + sEg[3]);
        }
    }
}

template <int CM, int CV, int NI, bool HAS_SW = true, bool FUSE_TAIL = false, int S_T = 3, bool B2R_SP = false, int CQ = 0, bool B2R_DQ = false, int EFG_CT = 0, int CH_TILE = 0>
__global__ void __launch_bounds__(256, (CH_TILE > 0) ? 3 : WS_B2RB_MINB) k_ws_b2r_bwd_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row2, const uint32_t* __restrict__ il2,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ rbar_q, const uint32_t* __restrict__ rbar_z,
    const float4* __restrict__ dsend_dir,
    const uint2* __restrict__ ttab16,
    const float* __restrict__ Fzs,
    WsWeights W,
    float* __restrict__ et_out, float* __restrict__ Eg_out,
    uint4* __restrict__ dsend_q_out, uint32_t* __restrict__ dsend_vz_out,
    uint4* __restrict__ dsend_Q_out,
    float* __restrict__ F,
    const int* __restrict__ b2r_near = nullptr) {
    constexpr bool USE_EFG    = (CQ == 0 && EFG_CT > 0);
    constexpr bool PACK20     = (CM == 2 && CV == 1 && CQ == 0 && EFG_CT == 0);
    constexpr bool PACK32EFG1 = (CM == 2 && CV == 1 && CQ == 0 && EFG_CT == 1);
    constexpr bool PACK40EFG2 = (CM == 2 && CV == 1 && CQ == 0 && EFG_CT == 2);
    constexpr bool PACK40Q4D1 = (CM == 4 && CV == 1 && CQ == 0 && EFG_CT == 1);
    constexpr bool PACK40Q    = (CM == 2 && CV == 1 && CQ == 1);
    constexpr bool PACK64Q    = (CM == 4 && CV == 2 && CQ == 1);
    constexpr bool PACK64EFG2 = (CV == 2 && CQ == 0 && EFG_CT == 2);
    constexpr bool PACK40     = (CM == 4 && CV == 2 && CQ == 0 && EFG_CT == 0);
    constexpr bool DO_SD       = (CH_TILE != 2);
    constexpr bool DO_QE       = (CH_TILE != 1);
    constexpr bool USE_DQ      = (B2R_DQ && CQ == 1 && CV >= 1);
    constexpr bool USE_SQ      = (CQ == 1 || USE_EFG) && DO_QE;
    constexpr bool USE_DQ0     = (USE_DQ || (USE_EFG && CV >= 1)) && DO_QE;
    constexpr bool USE_DQ1     = (USE_EFG && CV == 2) && DO_QE;
    constexpr bool USE_IQ      = (CQ == 1 || USE_EFG) && DO_QE;
    constexpr bool FUSE_TAIL_E = FUSE_TAIL && DO_SD;
    constexpr bool HAS_SW_E    = HAS_SW && DO_SD;
    constexpr bool USE_SMEM_T = (!LOUPT_WS_B2RB_LDG) && (!(B2R_SP && CV == 2 && (CQ == 1 || USE_EFG) && S_T == 3));
    constexpr int  NS_T    = B2R_SP ? S_T : 1;
    constexpr bool USE_T01 = DO_SD;
    constexpr bool USE_T23 = ((CM == 4) || (CV == 1)) && DO_SD;
    constexpr bool USE_T45 = ((CV == 2) || (CM == 4 && CV == 1)) && DO_SD;
    constexpr bool USE_CV2_SD = (CV == 2) && DO_SD;
    constexpr bool USE_CV1_SD = (CV == 1) && DO_SD;
    constexpr bool USE_CQ1 = (CQ == 1) && DO_QE;
    __shared__ float4 sSh[32];
    __shared__ int sPairOff[(B2R_SP && !USE_SMEM_T) ? S_T : 1];
    __shared__ int sPairOffJi[B2R_SP ? S_T : 1];
    __shared__ __align__(16) uint4 sT01[(USE_SMEM_T && USE_T01) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT23[(USE_SMEM_T && USE_T23) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT45[(USE_SMEM_T && USE_T45) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT67[(USE_SMEM_T && USE_CV2_SD) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sT89[(USE_SMEM_T && USE_CV2_SD) ? (NS_T * NI) : 1];
    __shared__ __align__(8)  uint2 sTu2[(USE_SMEM_T && USE_CV1_SD) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sTq01[(USE_SMEM_T && USE_SQ) ? (NS_T * NI) : 1];
    __shared__ __align__(8)  uint2 sTqu2[(USE_SMEM_T && USE_CQ1) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sTdq[(USE_SMEM_T && USE_DQ0) ? (NS_T * NI) : 1];
    __shared__ __align__(16) uint4 sTdq1[(USE_SMEM_T && USE_DQ1) ? (NS_T * NI) : 1];
#if !LOUPT_WS_B2RB_LDG
    __shared__ __align__(8)  uint2 sTail[FUSE_TAIL_E ? (S_T * NI) : 1];
#else
    __shared__ const uint2* sTailPtr[FUSE_TAIL_E ? S_T : 1];
#endif
    __shared__ __align__(16) float4 sIq[32], sIbp[(PACK20 || PACK40Q || PACK32EFG1 || PACK40EFG2) ? 1 : 32];
    __shared__ __align__(16) float4 sIp0[(CV > 0) ? 32 : 1], sIp1[(CV > 0) ? 32 : 1], sIE1[(CV == 2) ? 32 : 1];
    __shared__ __align__(16) float4 sIQ0[USE_IQ ? 32 : 1], sIQ1[USE_IQ ? 32 : 1];
    __shared__ __align__(8)  float2 sIQ2[(USE_CQ1 || (DO_QE && EFG_CT == 2)) ? 32 : 1];
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    if constexpr (USE_SMEM_T) {
        for (int s = 0; s < NS_T; ++s) {
            const int p_off = B2R_SP ? ((W.b2r_sp == 2 ? (zt * S_T + s) : (min(zt, s) * S_T - min(zt, s) * (min(zt, s) - 1) / 2 + (max(zt, s) - min(zt, s)))) * NI) : 0;
            if (tid < NI) {
                if constexpr (USE_T01) sT01[s * NI + tid] = W.b2rtab16_01[p_off + tid];
                if constexpr (USE_T23) sT23[s * NI + tid] = W.b2rtab16_23[p_off + tid];
                if constexpr (USE_T45) sT45[s * NI + tid] = W.b2rtab16_45[p_off + tid];
                if constexpr (USE_CV2_SD) {
                    sT67[s * NI + tid] = W.b2rtab16_67[p_off + tid];
                    sT89[s * NI + tid] = W.b2rtab16_89[p_off + tid];
                }
                if constexpr (USE_CV1_SD) sTu2[s * NI + tid] = W.b2rtab16_u2[p_off + tid];
                if constexpr (USE_SQ)  sTq01[s * NI + tid] = W.b2rtab16_q01[p_off + tid];
                if constexpr (USE_CQ1) sTqu2[s * NI + tid] = W.b2rtab16_qu2[p_off + tid];
                if constexpr (USE_DQ0) sTdq[s * NI + tid]  = W.b2rtab16_dq[p_off + tid];
                if constexpr (USE_DQ1) sTdq1[s * NI + tid] = W.b2rtab16_dq1[p_off + tid];
            }
        }
        if constexpr (B2R_SP) {
            if (tid < S_T) {
                const int pa = min(zt, tid), pb = max(zt, tid);
                sPairOffJi[tid] = ((W.b2r_sp == 2) ? (tid * S_T + zt) : (pa * S_T - pa * (pa - 1) / 2 + (pb - pa))) * NI;
            }
        }
    } else if constexpr (B2R_SP) {
        if (tid < S_T) {
            const int pa = min(zt, tid), pb = max(zt, tid);
            const int sym = pa * S_T - pa * (pa - 1) / 2 + (pb - pa);
            sPairOff[tid]   = ((W.b2r_sp == 2) ? (zt * S_T + tid) : sym) * NI;
            sPairOffJi[tid] = ((W.b2r_sp == 2) ? (tid * S_T + zt) : sym) * NI;
        }
    }
#if !LOUPT_WS_B2RB_LDG
    if constexpr (FUSE_TAIL_E) {
        for (int s = 0; s < S_T; ++s) {
            const int pa = min(zt, s), pb = max(zt, s);
            const uint2* tp = ttab16 + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
            for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
        }
    }
#else
    if constexpr (FUSE_TAIL_E) {
        if (tid < S_T) {
            const int pa = min(zt, tid), pb = max(zt, tid);
            sTailPtr[tid] = ttab16 + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
        }
    }
#endif
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    if (active && ln == 0) {
        if constexpr (PACK20) {
            const uint4 rq = __ldg(rbar_q + i);
            const uint32_t rz = __ldg(rbar_z + i);
            float qi0, qi1, pix, piy, piz, bp0, bp1, bEx, bEy, bEz;
            unp_h2(rq.x, qi0, qi1); unp_h2(rq.y, pix, piy);
            unp_h2(rq.z, piz, bp0); unp_h2(rq.w, bp1, bEx);
            unp_h2(rz, bEy, bEz);
            sIq[la]  = make_float4(qi0, qi1, bp0, bp1);
            sIp0[la] = make_float4(pix, piy, piz, 0.0f);
            sIp1[la] = make_float4(bEx, bEy, bEz, 0.0f);
        } else if constexpr (PACK32EFG1) {
            const uint4 sr0 = __ldg(rbar_q + (size_t)2 * i + 0);
            const uint4 sr1 = __ldg(rbar_q + (size_t)2 * i + 1);
            float qi0, qi1, bp0, bp1, pix, piy, piz, bEx, bEy, bEz;
            float bT0, bT1, bT2, bT3, bT4, dum;
            unp_h2(sr0.x, qi0, qi1); unp_h2(sr0.y, bp0, bp1);
            unp_h2(sr0.z, pix, piy); unp_h2(sr0.w, piz, bEx);
            unp_h2(sr1.x, bEy, bEz); unp_h2(sr1.y, bT0, bT1);
            unp_h2(sr1.z, bT2, bT3); unp_h2(sr1.w, bT4, dum);
            sIq[la]  = make_float4(qi0, qi1, bp0, bp1);
            sIp0[la] = make_float4(pix, piy, piz, 0.0f);
            sIp1[la] = make_float4(bEx, bEy, bEz, 0.0f);
            sIQ0[la] = make_float4(bT0, bT1, bT2, bT3);
            sIQ1[la] = make_float4(bT4, 0.0f, 0.0f, 0.0f);
        } else if constexpr (PACK40EFG2) {
            const uint4 sr0 = __ldg(rbar_q + (size_t)3 * i + 0);
            const uint4 sr1 = __ldg(rbar_q + (size_t)3 * i + 1);
            const uint2 sr2 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)3 * i + 2));
            float qi0, qi1, bp0, bp1, pix, piy, piz, bEx, bEy, bEz;
            float t00, t01, t02, t03, t04, t10, t11, t12, t13, t14;
            unp_h2(sr0.x, qi0, qi1); unp_h2(sr0.y, bp0, bp1);
            unp_h2(sr0.z, pix, piy); unp_h2(sr0.w, piz, bEx);
            unp_h2(sr1.x, bEy, bEz); unp_h2(sr1.y, t00, t01);
            unp_h2(sr1.z, t02, t03); unp_h2(sr1.w, t04, t10);
            unp_h2(sr2.x, t11, t12); unp_h2(sr2.y, t13, t14);
            sIq[la]  = make_float4(qi0, qi1, bp0, bp1);
            sIp0[la] = make_float4(pix, piy, piz, 0.0f);
            sIp1[la] = make_float4(bEx, bEy, bEz, 0.0f);
            sIQ0[la] = make_float4(t00, t01, t02, t03);
            sIQ1[la] = make_float4(t04, t10, t11, t12);
            sIQ2[la] = make_float2(t13, t14);
        } else if constexpr (PACK40Q) {
            const uint4 sr0 = __ldg(rbar_q + (size_t)3 * i + 0);
            const uint4 sr1 = __ldg(rbar_q + (size_t)3 * i + 1);
            const uint2 sr2 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)3 * i + 2));
            float qi0, qi1, bp0, bp1, pix, piy, piz, bEx, bEy, bEz;
            float Q0, Q1, Q2, Q3, Q4, bT0, bT1, bT2, bT3, bT4;
            unp_h2(sr0.x, qi0, qi1); unp_h2(sr0.y, bp0, bp1);
            unp_h2(sr0.z, pix, piy); unp_h2(sr0.w, piz, bEx);
            unp_h2(sr1.x, bEy, bEz); unp_h2(sr1.y, Q0,  Q1);
            unp_h2(sr1.z, Q2,  Q3);  unp_h2(sr1.w, Q4,  bT0);
            unp_h2(sr2.x, bT1, bT2); unp_h2(sr2.y, bT3, bT4);
            sIq[la]  = make_float4(qi0, qi1, bp0, bp1);
            sIp0[la] = make_float4(pix, piy, piz, 0.0f);
            sIp1[la] = make_float4(bEx, bEy, bEz, 0.0f);
            sIQ0[la] = make_float4(Q0, Q1, Q2, Q3);
            sIQ1[la] = make_float4(Q4, bT0, bT1, bT2);
            sIQ2[la] = make_float2(bT3, bT4);
        } else if constexpr (PACK40Q4D1) {
            const uint4 sr0 = __ldg(rbar_q + (size_t)3 * i + 0);
            const uint4 sr1 = __ldg(rbar_q + (size_t)3 * i + 1);
            const uint2 sr2 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)3 * i + 2));
            float qi0, qi1, qi2, qi3, bp0, bp1, bp2, bp3;
            float pix, piy, piz, bEx, bEy, bEz, bT0, bT1, bT2, bT3, bT4, dum;
            unp_h2(sr0.x, qi0, qi1); unp_h2(sr0.y, qi2, qi3);
            unp_h2(sr0.z, bp0, bp1); unp_h2(sr0.w, bp2, bp3);
            unp_h2(sr1.x, pix, piy); unp_h2(sr1.y, piz, bEx);
            unp_h2(sr1.z, bEy, bEz); unp_h2(sr1.w, bT0, bT1);
            unp_h2(sr2.x, bT2, bT3); unp_h2(sr2.y, bT4, dum);
            sIq[la]  = make_float4(qi0, qi1, qi2, qi3);
            sIbp[la] = make_float4(bp0, bp1, bp2, bp3);
            sIp0[la] = make_float4(pix, piy, piz, 0.0f);
            sIp1[la] = make_float4(bEx, bEy, bEz, 0.0f);
            sIQ0[la] = make_float4(bT0, bT1, bT2, bT3);
            sIQ1[la] = make_float4(bT4, 0.0f, 0.0f, 0.0f);
        } else if constexpr (PACK64Q || PACK64EFG2) {
            const uint4 sr0 = __ldg(rbar_q + (size_t)4 * i + 0);
            const uint4 sr1 = __ldg(rbar_q + (size_t)4 * i + 1);
            const uint4 sr2 = __ldg(rbar_q + (size_t)4 * i + 2);
            float qi0, qi1, qi2, qi3, bp0, bp1, bp2, bp3;
            unp_h2(sr0.x, qi0, qi1); unp_h2(sr0.y, qi2, qi3);
            unp_h2(sr0.z, bp0, bp1); unp_h2(sr0.w, bp2, bp3);
            sIq[la]  = make_float4(qi0, qi1, qi2, qi3);
            sIbp[la] = make_float4(bp0, bp1, bp2, bp3);
            float px0, py0, pz0, bx0, by0, bz0, px1, py1, pz1, bx1, by1, bz1;
            unp_h2(sr1.x, px0, py0); unp_h2(sr1.y, pz0, bx0); unp_h2(sr1.z, by0, bz0);
            unp_h2(sr1.w, px1, py1); unp_h2(sr2.x, pz1, bx1); unp_h2(sr2.y, by1, bz1);
            sIp0[la] = make_float4(px0, py0, pz0, px1);
            sIp1[la] = make_float4(py1, pz1, bx0, by0);
            sIE1[la] = make_float4(bz0, bx1, by1, bz1);
            if constexpr (DO_QE) {
                const uint4 sr3 = __ldg(rbar_q + (size_t)4 * i + 3);
                float Q0, Q1, Q2, Q3, Q4, bT0, bT1, bT2, bT3, bT4;
                unp_h2(sr2.z, Q0, Q1); unp_h2(sr2.w, Q2, Q3);
                unp_h2(sr3.x, Q4, bT0); unp_h2(sr3.y, bT1, bT2); unp_h2(sr3.z, bT3, bT4);
                sIQ0[la] = make_float4(Q0, Q1, Q2, Q3);
                sIQ1[la] = make_float4(Q4, bT0, bT1, bT2);
                sIQ2[la] = make_float2(bT3, bT4);
            }
        } else if constexpr (PACK40) {
            const uint4 sr0 = __ldg(rbar_q + (size_t)3 * i + 0);
            const uint4 sr1 = __ldg(rbar_q + (size_t)3 * i + 1);
            const uint2 sr2 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)3 * i + 2));
            float qi0, qi1, qi2, qi3, bp0, bp1, bp2, bp3;
            unp_h2(sr0.x, qi0, qi1); unp_h2(sr0.y, qi2, qi3);
            unp_h2(sr0.z, bp0, bp1); unp_h2(sr0.w, bp2, bp3);
            sIq[la]  = make_float4(qi0, qi1, qi2, qi3);
            sIbp[la] = make_float4(bp0, bp1, bp2, bp3);
            float px0, py0, pz0, bx0, by0, bz0, px1, py1, pz1, bx1, by1, bz1;
            unp_h2(sr1.x, px0, py0); unp_h2(sr1.y, pz0, bx0); unp_h2(sr1.z, by0, bz0);
            unp_h2(sr1.w, px1, py1); unp_h2(sr2.x, pz1, bx1); unp_h2(sr2.y, by1, bz1);
            sIp0[la] = make_float4(px0, py0, pz0, px1);
            sIp1[la] = make_float4(py1, pz1, bx0, by0);
            sIE1[la] = make_float4(bz0, bx1, by1, bz1);
        } else {
            const uint4 sq = __ldg(send_q + ((CQ == 1) ? ((size_t)2 * i) : (size_t)i));
            const uint4 rq = __ldg(rbar_q + i);
            float qi0, qi1, qi2 = 0.0f, qi3 = 0.0f, bp0, bp1, bp2 = 0.0f, bp3 = 0.0f;
            unp_h2(sq.x, qi0, qi1); unp_h2(rq.x, bp0, bp1);
            if constexpr (CM == 4) { unp_h2(sq.y, qi2, qi3); unp_h2(rq.y, bp2, bp3); }
            sIq[la]  = make_float4(qi0, qi1, qi2, qi3);
            sIbp[la] = make_float4(bp0, bp1, bp2, bp3);
            if constexpr (CV == 2) {
                float px0, px1, py0, py1, pz0, pz1, bx0, bx1, by0, by1, bz0, bz1;
                unp_h2(sq.z, px0, px1); unp_h2(sq.w, py0, py1); unp_h2(__ldg(send_vz + i), pz0, pz1);
                unp_h2(rq.z, bx0, bx1); unp_h2(rq.w, by0, by1); unp_h2(__ldg(rbar_z + i), bz0, bz1);
                sIp0[la] = make_float4(px0, py0, pz0, px1);
                sIp1[la] = make_float4(py1, pz1, bx0, by0);
                sIE1[la] = make_float4(bz0, bx1, by1, bz1);
            }
        }
    }
    __syncwarp();

    float fx = 0.0f, fy = 0.0f, fz = 0.0f, e_tail = 0.0f;
    float qb[CM] = {};
    float pbx[CV > 0 ? CV : 1] = {}, pby[CV > 0 ? CV : 1] = {}, pbz[CV > 0 ? CV : 1] = {};
    float dQb[CQ > 0 ? 5 : 1] = {};
    if (active) {
        const float4 pi = __ldg(pos_s + i);
        const bool same_rc = (!FUSE_TAIL_E) || (W.tail_rt2 == W.b2r_rc2);
        const int e0 = row2[i], e1 = b2r_near ? min(row2[i + 1], e0 + __ldg(b2r_near + i)) : row2[i + 1];
#pragma unroll 1
        for (int e = e0 + ln; e < e1; e += 8) {
            const uint32_t eid = __ldg(il2 + e);
            const int j = (int)(eid >> 5);
            const float4 pj = __ldg(pos_s + j);
            const float4 sv = sSh[eid & 31u];
            float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
            float d2 = vx * vx + vy * vy + vz * vz;
            if (d2 >= (FUSE_TAIL_E ? W.tail_rt2 : W.b2r_rc2)) continue;
            [[maybe_unused]] float cap_r = 0.0f;
            if constexpr (kWsStoCap) if (W.sto_cap) ws_sto_cap_fwd(zt, (int)__float_as_uint(pj.w), W.sto_cap_w, vx, vy, vz, d2, cap_r);
            float k_rad = 0.0f, gvx = 0.0f, gvy = 0.0f, gvz = 0.0f;
            int b2_idx = 0; float b2_f = 0.0f;
            if (same_rc || d2 < W.b2r_rc2) {
            const float t = d2 * W.b2r_idu;
            const int idx = min((int)t, NI - 1);
            const float f = t - (float)idx;
            b2_idx = idx; b2_f = f;
            const int sj = (B2R_SP || FUSE_TAIL_E) ? (int)__float_as_uint(pj.w) : 0;
            const int tidx = B2R_SP ? (USE_SMEM_T ? (sj * NI + idx) : (sPairOff[sj] + idx)) : idx;
            const bool sp_dir = (B2R_SP && W.b2r_sp == 2 && sj != zt);
            const int tidx_ji = B2R_SP ? (sPairOffJi[sj] + idx) : idx;
            auto ld01 = [&]() -> uint4 { return USE_SMEM_T ? sT01[tidx] : __ldg(W.b2rtab16_01 + tidx); };
            auto ld23 = [&]() -> uint4 { return USE_SMEM_T ? sT23[tidx] : __ldg(W.b2rtab16_23 + tidx); };
            auto ld45 = [&]() -> uint4 { return USE_SMEM_T ? sT45[tidx] : __ldg(W.b2rtab16_45 + tidx); };
            auto ld67 = [&]() -> uint4 { return USE_SMEM_T ? sT67[tidx] : __ldg(W.b2rtab16_67 + tidx); };
            auto ld89 = [&]() -> uint4 { return USE_SMEM_T ? sT89[tidx] : __ldg(W.b2rtab16_89 + tidx); };
            auto ldu2 = [&]() -> uint2 { return USE_SMEM_T ? sTu2[tidx] : __ldg(W.b2rtab16_u2 + tidx); };
            auto ldq01 = [&]() -> uint4 { return USE_SMEM_T ? sTq01[tidx] : __ldg(W.b2rtab16_q01 + tidx); };
            auto ldqu2 = [&]() -> uint2 { return USE_SMEM_T ? sTqu2[tidx] : __ldg(W.b2rtab16_qu2 + tidx); };
            auto lddq  = [&]() -> uint4 { return USE_SMEM_T ? sTdq[tidx]  : __ldg(W.b2rtab16_dq  + tidx); };
            auto lddq1 = [&]() -> uint4 { return USE_SMEM_T ? sTdq1[tidx] : __ldg(W.b2rtab16_dq1 + tidx); };
            auto acc_dip_ij = [&](float hs, float dhs, float f1, float df1, float h2, float dh2,
                                  float qj_k, float bpi_k,
                                  float pjx, float pjy, float pjz,
                                  float bEix, float bEiy, float bEiz) {
                const float aEi = bEix * vx + bEiy * vy + bEiz * vz;
                const float bPj = pjx  * vx + pjy  * vy + pjz  * vz;
                const float sdt = bpi_k * bPj - qj_k * aEi;
                const float dpt = bEix * pjx + bEiy * pjy + bEiz * pjz;
                const float d2t = aEi * bPj;
                k_rad = fmaf(dh2, d2t, fmaf(df1, dpt, fmaf(dhs, sdt, k_rad)));
                const float c_pj = fmaf(h2, aEi,  hs * bpi_k);
                const float c_Ei = fmaf(h2, bPj, -hs * qj_k);
                gvx = fmaf(c_pj, pjx, fmaf(c_Ei, bEix, gvx));
                gvy = fmaf(c_pj, pjy, fmaf(c_Ei, bEiy, gvy));
                gvz = fmaf(c_pj, pjz, fmaf(c_Ei, bEiz, gvz));
            };
            auto acc_dip_ji = [&](int k, float hs, float dhs, float f1, float df1, float h2, float dh2,
                                  float qi_k, float bpj_k,
                                  float pix, float piy, float piz,
                                  float bEjx, float bEjy, float bEjz) {
                const float aEj = bEjx * vx + bEjy * vy + bEjz * vz;
                const float bPi = pix  * vx + piy  * vy + piz  * vz;
                const float sdt = qi_k * aEj - bpj_k * bPi;
                const float dpt = bEjx * pix + bEjy * piy + bEjz * piz;
                const float d2t = aEj * bPi;
                k_rad = fmaf(dh2, d2t, fmaf(df1, dpt, fmaf(dhs, sdt, k_rad)));
                const float c_Ej = fmaf(h2, bPi,  hs * qi_k);
                const float c_pi = fmaf(h2, aEj, -hs * bpj_k);
                gvx = fmaf(c_Ej, bEjx, fmaf(c_pi, pix, gvx));
                gvy = fmaf(c_Ej, bEjy, fmaf(c_pi, piy, gvy));
                gvz = fmaf(c_Ej, bEjz, fmaf(c_pi, piz, gvz));
                qb[k] = fmaf(hs, aEj, qb[k]);
                pbx[k] = fmaf(c_pi, vx, fmaf(f1, bEjx, pbx[k]));
                pby[k] = fmaf(c_pi, vy, fmaf(f1, bEjy, pby[k]));
                pbz[k] = fmaf(c_pi, vz, fmaf(f1, bEjz, pbz[k]));
            };

            auto acc_efg = [&](float qi0, float qj0, float qi1, float qj1,
                               uint32_t u0_01, uint32_t u0_23, uint32_t u0_4_10, uint32_t u1_12, uint32_t u1_34,
                               float pix0, float piy0, float piz0, float pjx0, float pjy0, float pjz0, float bPj0, float bPi0,
                               float pix1, float piy1, float piz1, float pjx1, float pjy1, float pjz1, float bPj1, float bPi1) {
                float s2[5]; ws_eval_s2(vx, vy, vz, s2);
                const float4 iq0 = sIQ0[la], iq1 = sIQ1[la];
                float qeff[5];
                {
                    float2 vhsq, dvhsq;
                    ws_sp2_vd(ldq01(), f, vhsq, dvhsq);
                    const float bTi0[5] = {iq0.x, iq0.y, iq0.z, iq0.w, iq1.x};
                    float bTj0[5], dum;
                    unp_h2(u0_01, bTj0[0], bTj0[1]); unp_h2(u0_23, bTj0[2], bTj0[3]); unp_h2(u0_4_10, bTj0[4], dum);
                    float aTi = 0.0f, aTj = 0.0f;
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        aTi = fmaf(bTi0[m], s2[m], aTi);
                        aTj = fmaf(bTj0[m], s2[m], aTj);
                    }
                    k_rad = fmaf(dvhsq.x, qj0 * aTi, k_rad);
                    float c_Ti = vhsq.x * qj0;
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_q01 + tidx_ji), f, vhsq, dvhsq);
                    k_rad = fmaf(dvhsq.x, qi0 * aTj, k_rad);
                    float c_Tj = vhsq.x * qi0;
                    qb[0] = fmaf(vhsq.x, aTj, qb[0]);
                    if constexpr (CV >= 1) {
                        float2 vdq, dvdq;
                        ws_sp2_vd(lddq(), f, vdq, dvdq);
                        float h[3];
                        ws_eval_half_M(bTi0, pjx0, pjy0, pjz0, h);
                        k_rad = fmaf(dvdq.y, aTi * bPj0, fmaf(dvdq.x, h[0] * vx + h[1] * vy + h[2] * vz, k_rad));
                        gvx = fmaf(vdq.x, h[0], fmaf(vdq.y, aTi * pjx0, gvx));
                        gvy = fmaf(vdq.x, h[1], fmaf(vdq.y, aTi * pjy0, gvy));
                        gvz = fmaf(vdq.x, h[2], fmaf(vdq.y, aTi * pjz0, gvz));
                        c_Ti = fmaf(vdq.y, bPj0, c_Ti);
                        if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_dq + tidx_ji), f, vdq, dvdq);
                        ws_eval_half_M(bTj0, pix0, piy0, piz0, h);
                        k_rad = fmaf(-dvdq.y, aTj * bPi0, fmaf(-dvdq.x, h[0] * vx + h[1] * vy + h[2] * vz, k_rad));
                        gvx = fmaf(-vdq.x, h[0], fmaf(-vdq.y, aTj * pix0, gvx));
                        gvy = fmaf(-vdq.x, h[1], fmaf(-vdq.y, aTj * piy0, gvy));
                        gvz = fmaf(-vdq.x, h[2], fmaf(-vdq.y, aTj * piz0, gvz));
                        c_Tj = fmaf(-vdq.y, bPi0, c_Tj);
                        ws_eval_half_M(bTj0, vx, vy, vz, h);
                        const float c_dq_p = -vdq.y * aTj;
                        pbx[0] = fmaf(-vdq.x, h[0], fmaf(c_dq_p, vx, pbx[0]));
                        pby[0] = fmaf(-vdq.x, h[1], fmaf(c_dq_p, vy, pby[0]));
                        pbz[0] = fmaf(-vdq.x, h[2], fmaf(c_dq_p, vz, pbz[0]));
                    }
#pragma unroll
                    for (int m = 0; m < 5; ++m) qeff[m] = fmaf(c_Ti, bTi0[m], c_Tj * bTj0[m]);
                }
                if constexpr (EFG_CT == 2) {
                    float2 vhsq, dvhsq;
                    ws_sp2_vd(ldq01(), f, vhsq, dvhsq);
                    const float2 iq2 = sIQ2[la];
                    const float bTi1[5] = {iq1.y, iq1.z, iq1.w, iq2.x, iq2.y};
                    float bTj1[5], dum;
                    unp_h2(u0_4_10, dum, bTj1[0]); unp_h2(u1_12, bTj1[1], bTj1[2]); unp_h2(u1_34, bTj1[3], bTj1[4]);
                    float aTi = 0.0f, aTj = 0.0f;
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        aTi = fmaf(bTi1[m], s2[m], aTi);
                        aTj = fmaf(bTj1[m], s2[m], aTj);
                    }
                    k_rad = fmaf(dvhsq.y, qj1 * aTi, k_rad);
                    float c_Ti = vhsq.y * qj1;
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_q01 + tidx_ji), f, vhsq, dvhsq);
                    k_rad = fmaf(dvhsq.y, qi1 * aTj, k_rad);
                    float c_Tj = vhsq.y * qi1;
                    qb[1] = fmaf(vhsq.y, aTj, qb[1]);
                    if constexpr (CV == 2) {
                        float2 vdq, dvdq;
                        ws_sp2_vd(lddq1(), f, vdq, dvdq);
                        float h[3];
                        ws_eval_half_M(bTi1, pjx1, pjy1, pjz1, h);
                        k_rad = fmaf(dvdq.y, aTi * bPj1, fmaf(dvdq.x, h[0] * vx + h[1] * vy + h[2] * vz, k_rad));
                        gvx = fmaf(vdq.x, h[0], fmaf(vdq.y, aTi * pjx1, gvx));
                        gvy = fmaf(vdq.x, h[1], fmaf(vdq.y, aTi * pjy1, gvy));
                        gvz = fmaf(vdq.x, h[2], fmaf(vdq.y, aTi * pjz1, gvz));
                        c_Ti = fmaf(vdq.y, bPj1, c_Ti);
                        if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_dq1 + tidx_ji), f, vdq, dvdq);
                        ws_eval_half_M(bTj1, pix1, piy1, piz1, h);
                        k_rad = fmaf(-dvdq.y, aTj * bPi1, fmaf(-dvdq.x, h[0] * vx + h[1] * vy + h[2] * vz, k_rad));
                        gvx = fmaf(-vdq.x, h[0], fmaf(-vdq.y, aTj * pix1, gvx));
                        gvy = fmaf(-vdq.x, h[1], fmaf(-vdq.y, aTj * piy1, gvy));
                        gvz = fmaf(-vdq.x, h[2], fmaf(-vdq.y, aTj * piz1, gvz));
                        c_Tj = fmaf(-vdq.y, bPi1, c_Tj);
                        ws_eval_half_M(bTj1, vx, vy, vz, h);
                        const float c_dq_p = -vdq.y * aTj;
                        pbx[1] = fmaf(-vdq.x, h[0], fmaf(c_dq_p, vx, pbx[1]));
                        pby[1] = fmaf(-vdq.x, h[1], fmaf(c_dq_p, vy, pby[1]));
                        pbz[1] = fmaf(-vdq.x, h[2], fmaf(c_dq_p, vz, pbz[1]));
                    }
#pragma unroll
                    for (int m = 0; m < 5; ++m) qeff[m] = fmaf(c_Ti, bTi1[m], fmaf(c_Tj, bTj1[m], qeff[m]));
                }
                ws_add_s2_grad(qeff, vx, vy, vz, gvx, gvy, gvz);
            };

            auto acc_q = [&](float qi0, float qj0, float bpi0, float bpj0, const float (&Qj)[5], const float (&bTj)[5],
                             float pix0, float piy0, float piz0, float pjx0, float pjy0, float pjz0,
                             float bEix0, float bEiy0, float bEiz0, float bEjx0, float bEjy0, float bEjz0,
                             float aEi0, float bPj0, float aEj0, float bPi0) {
                float s2[5]; ws_eval_s2(vx, vy, vz, s2);
                const float4 iq0 = sIQ0[la], iq1 = sIQ1[la];
                const float2 iq2 = sIQ2[la];
                const float Qi[5]  = {iq0.x, iq0.y, iq0.z, iq0.w, iq1.x};
                const float bTi[5] = {iq1.y, iq1.z, iq1.w, iq2.x, iq2.y};
                float aTi = 0.0f, bQj = 0.0f, aTj = 0.0f, bQi = 0.0f, q1t_ij = 0.0f, q1t_ji = 0.0f;
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    aTi = fmaf(bTi[m], s2[m], aTi);
                    bQj = fmaf(Qj[m],  s2[m], bQj);
                    aTj = fmaf(bTj[m], s2[m], aTj);
                    bQi = fmaf(Qi[m],  s2[m], bQi);
                    q1t_ij = fmaf(bTi[m], Qj[m], q1t_ij);
                    q1t_ji = fmaf(bTj[m], Qi[m], q1t_ji);
                }
                float2 vq01, dvq01; float hqq2, dhqq2;
                ws_sp2_vd(ldq01(), f, vq01, dvq01);
                ws_sp1_vd(ldqu2(), f, hqq2, dhqq2);
                k_rad = fmaf(dhqq2, aTi * bQj, fmaf(dvq01.y, q1t_ij, fmaf(dvq01.x, bpi0 * bQj + qj0 * aTi, k_rad)));
                float c_Qj = fmaf(hqq2, aTi, vq01.x * bpi0);
                float c_Ti = fmaf(hqq2, bQj, vq01.x * qj0);
                if (sp_dir) {
                    ws_sp2_vd(__ldg(W.b2rtab16_q01 + tidx_ji), f, vq01, dvq01);
                    ws_sp1_vd(__ldg(W.b2rtab16_qu2 + tidx_ji), f, hqq2, dhqq2);
                }
                k_rad = fmaf(dhqq2, aTj * bQi, fmaf(dvq01.y, q1t_ji, fmaf(dvq01.x, bpj0 * bQi + qi0 * aTj, k_rad)));
                float c_Qi = fmaf(hqq2, aTj, vq01.x * bpj0);
                float c_Tj = fmaf(hqq2, bQi, vq01.x * qi0);
                const float hsq_ji = vq01.x, fqq1_ji = vq01.y;
                if constexpr (USE_DQ) {
                    float2 vdq, dvdq;
                    ws_sp2_vd(lddq(), f, vdq, dvdq);
                    float h[3];
                    ws_eval_half_M(bTi, pjx0,  pjy0,  pjz0,  h);
                    float w1x =  h[0], w1y =  h[1], w1z =  h[2];
                    ws_eval_half_M(Qj,  bEix0, bEiy0, bEiz0, h);
                    w1x -= h[0]; w1y -= h[1]; w1z -= h[2];
                    k_rad = fmaf(dvdq.y, aTi * bPj0 - bQj * aEi0, fmaf(dvdq.x, w1x * vx + w1y * vy + w1z * vz, k_rad));
                    gvx = fmaf(vdq.x, w1x, fmaf(vdq.y, aTi * pjx0 - bQj * bEix0, gvx));
                    gvy = fmaf(vdq.x, w1y, fmaf(vdq.y, aTi * pjy0 - bQj * bEiy0, gvy));
                    gvz = fmaf(vdq.x, w1z, fmaf(vdq.y, aTi * pjz0 - bQj * bEiz0, gvz));
                    c_Qj = fmaf(-vdq.y, aEi0, c_Qj);
                    c_Ti = fmaf( vdq.y, bPj0, c_Ti);
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_dq + tidx_ji), f, vdq, dvdq);
                    ws_eval_half_M(bTj, pix0,  piy0,  piz0,  h);
                    w1x = -h[0]; w1y = -h[1]; w1z = -h[2];
                    ws_eval_half_M(Qi,  bEjx0, bEjy0, bEjz0, h);
                    w1x += h[0]; w1y += h[1]; w1z += h[2];
                    k_rad = fmaf(dvdq.y, -aTj * bPi0 + bQi * aEj0, fmaf(dvdq.x, w1x * vx + w1y * vy + w1z * vz, k_rad));
                    gvx = fmaf(vdq.x, w1x, fmaf(vdq.y, -aTj * pix0 + bQi * bEjx0, gvx));
                    gvy = fmaf(vdq.x, w1y, fmaf(vdq.y, -aTj * piy0 + bQi * bEjy0, gvy));
                    gvz = fmaf(vdq.x, w1z, fmaf(vdq.y, -aTj * piz0 + bQi * bEjz0, gvz));
                    c_Qi = fmaf( vdq.y, aEj0, c_Qi);
                    c_Tj = fmaf(-vdq.y, bPi0, c_Tj);
                    ws_eval_half_M(bTj, vx, vy, vz, h);
                    const float c_dq_p = -vdq.y * aTj;
                    pbx[0] = fmaf(-vdq.x, h[0], fmaf(c_dq_p, vx, pbx[0]));
                    pby[0] = fmaf(-vdq.x, h[1], fmaf(c_dq_p, vy, pby[0]));
                    pbz[0] = fmaf(-vdq.x, h[2], fmaf(c_dq_p, vz, pbz[0]));
                    constexpr float H3 = 0.8660254037844386f;
                    const float h1s = vdq.x * H3;
                    dQb[0] = fmaf(h1s, bEjx0 * vz + bEjz0 * vx, dQb[0]);
                    dQb[1] = fmaf(h1s, bEjx0 * vy + bEjy0 * vx, dQb[1]);
                    dQb[2] = fmaf(vdq.x, bEjy0 * vy - 0.5f * (bEjx0 * vx + bEjz0 * vz), dQb[2]);
                    dQb[3] = fmaf(h1s, bEjy0 * vz + bEjz0 * vy, dQb[3]);
                    dQb[4] = fmaf(h1s, bEjz0 * vz - bEjx0 * vx, dQb[4]);
                }
                float qeff[5];
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                    qeff[m] = fmaf(c_Qj, Qj[m], fmaf(c_Ti, bTi[m], fmaf(c_Qi, Qi[m], c_Tj * bTj[m])));
                    dQb[m]  = fmaf(c_Qi, s2[m], fmaf(fqq1_ji, bTj[m], dQb[m]));
                }
                ws_add_s2_grad(qeff, vx, vy, vz, gvx, gvy, gvz);
                qb[0] = fmaf(hsq_ji, aTj, qb[0]);
            };

            if constexpr (PACK20) {
                const uint4 rqj = __ldg(rbar_q + j);
                const uint32_t rzj = __ldg(rbar_z + j);
                float qj0, qj1, pjx, pjy, pjz, bpj0, bpj1, bEjx, bEjy, bEjz;
                unp_h2(rqj.x, qj0, qj1); unp_h2(rqj.y, pjx, pjy);
                unp_h2(rqj.z, pjz, bpj0); unp_h2(rqj.w, bpj1, bEjx);
                unp_h2(rzj, bEjy, bEjz);
                const float4 iq = sIq[la]; // qi0, qi1, bphi0, bphi1
                {
                    float2 v, dv;
                    ws_sp2_vd(ld01(), f, v, dv);
                    k_rad = fmaf(dv.y, iq.w * qj1, dv.x * (iq.z * qj0));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj1 * iq.y, fmaf(dv.x, bpj0 * iq.x, k_rad));
                    qb[0] = fmaf(v.x, bpj0, qb[0]);
                    qb[1] = fmaf(v.y, bpj1, qb[1]);
                }
                {
                    float2 v, dv; float hd2, dhd2;
                    ws_sp2_vd(ld23(), f, v, dv);
                    ws_sp1_vd(ldu2(), f, hd2, dhd2);
                    const float4 ip0 = sIp0[la], ip1 = sIp1[la];
                    acc_dip_ij(v.x, dv.x, v.y, dv.y, hd2, dhd2, qj0, iq.z, pjx, pjy, pjz, ip1.x, ip1.y, ip1.z);
                    if (sp_dir) {
                        ws_sp2_vd(__ldg(W.b2rtab16_23 + tidx_ji), f, v, dv);
                        ws_sp1_vd(__ldg(W.b2rtab16_u2 + tidx_ji), f, hd2, dhd2);
                    }
                    acc_dip_ji(0, v.x, dv.x, v.y, dv.y, hd2, dhd2, iq.x, bpj0, ip0.x, ip0.y, ip0.z, bEjx, bEjy, bEjz);
                }
            } else if constexpr (PACK32EFG1 || PACK40EFG2) {
                const size_t rbase = PACK40EFG2 ? ((size_t)3 * j) : ((size_t)2 * j);
                const uint4 sr0 = __ldg(rbar_q + rbase + 0);
                const uint4 sr1 = __ldg(rbar_q + rbase + 1);
                float qj0, qj1, bpj0, bpj1, pjx, pjy, pjz, bEjx, bEjy, bEjz;
                unp_h2(sr0.x, qj0, qj1); unp_h2(sr0.y, bpj0, bpj1);
                unp_h2(sr0.z, pjx, pjy); unp_h2(sr0.w, pjz, bEjx);
                unp_h2(sr1.x, bEjy, bEjz);
                const float4 iq = sIq[la]; // qi0, qi1, bphi0, bphi1
                {
                    float2 v, dv;
                    ws_sp2_vd(ld01(), f, v, dv);
                    k_rad = fmaf(dv.y, iq.w * qj1, dv.x * (iq.z * qj0));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj1 * iq.y, fmaf(dv.x, bpj0 * iq.x, k_rad));
                    qb[0] = fmaf(v.x, bpj0, qb[0]);
                    qb[1] = fmaf(v.y, bpj1, qb[1]);
                }
                const float4 ip0 = sIp0[la], ip1 = sIp1[la];
                {
                    float2 v, dv; float hd2, dhd2;
                    ws_sp2_vd(ld23(), f, v, dv);
                    ws_sp1_vd(ldu2(), f, hd2, dhd2);
                    acc_dip_ij(v.x, dv.x, v.y, dv.y, hd2, dhd2, qj0, iq.z, pjx, pjy, pjz, ip1.x, ip1.y, ip1.z);
                    if (sp_dir) {
                        ws_sp2_vd(__ldg(W.b2rtab16_23 + tidx_ji), f, v, dv);
                        ws_sp1_vd(__ldg(W.b2rtab16_u2 + tidx_ji), f, hd2, dhd2);
                    }
                    acc_dip_ji(0, v.x, dv.x, v.y, dv.y, hd2, dhd2, iq.x, bpj0, ip0.x, ip0.y, ip0.z, bEjx, bEjy, bEjz);
                }
                {
                    const float bPj = pjx   * vx + pjy   * vy + pjz   * vz;
                    const float bPi = ip0.x * vx + ip0.y * vy + ip0.z * vz;
                    const uint2 sr2 = PACK40EFG2 ? __ldg(reinterpret_cast<const uint2*>(rbar_q + rbase + 2)) : make_uint2(0u, 0u);
                    acc_efg(iq.x, qj0, iq.y, qj1, sr1.y, sr1.z, sr1.w, sr2.x, sr2.y,
                            ip0.x, ip0.y, ip0.z, pjx, pjy, pjz, bPj, bPi,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else if constexpr (PACK40Q4D1) {
                const uint4 sr0 = __ldg(rbar_q + (size_t)3 * j + 0);
                const uint4 sr1 = __ldg(rbar_q + (size_t)3 * j + 1);
                const uint2 sr2 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)3 * j + 2));
                float qj0, qj1, qj2, qj3, bpj0, bpj1, bpj2, bpj3;
                unp_h2(sr0.x, qj0, qj1); unp_h2(sr0.y, qj2, qj3);
                unp_h2(sr0.z, bpj0, bpj1); unp_h2(sr0.w, bpj2, bpj3);
                const float4 iq = sIq[la], ibp = sIbp[la];
                {
                    float2 v, dv;
                    ws_sp2_vd(ld01(), f, v, dv);
                    k_rad = fmaf(dv.y, ibp.y * qj1, dv.x * (ibp.x * qj0));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj1 * iq.y, fmaf(dv.x, bpj0 * iq.x, k_rad));
                    qb[0] = fmaf(v.x, bpj0, qb[0]);
                    qb[1] = fmaf(v.y, bpj1, qb[1]);
                }
                {
                    float2 v, dv;
                    ws_sp2_vd(ld23(), f, v, dv);
                    k_rad = fmaf(dv.y, ibp.w * qj3, fmaf(dv.x, ibp.z * qj2, k_rad));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_23 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj3 * iq.w, fmaf(dv.x, bpj2 * iq.z, k_rad));
                    qb[2] = fmaf(v.x, bpj2, qb[2]);
                    qb[3] = fmaf(v.y, bpj3, qb[3]);
                }
                float pjx, pjy, pjz, bEjx, bEjy, bEjz;
                unp_h2(sr1.x, pjx, pjy); unp_h2(sr1.y, pjz, bEjx); unp_h2(sr1.z, bEjy, bEjz);
                const float4 ip0 = sIp0[la], ip1 = sIp1[la];
                {
                    float2 v, dv; float hd2, dhd2;
                    ws_sp2_vd(ld45(), f, v, dv);
                    ws_sp1_vd(ldu2(), f, hd2, dhd2);
                    acc_dip_ij(v.x, dv.x, v.y, dv.y, hd2, dhd2, qj0, ibp.x, pjx, pjy, pjz, ip1.x, ip1.y, ip1.z);
                    if (sp_dir) {
                        ws_sp2_vd(__ldg(W.b2rtab16_45 + tidx_ji), f, v, dv);
                        ws_sp1_vd(__ldg(W.b2rtab16_u2 + tidx_ji), f, hd2, dhd2);
                    }
                    acc_dip_ji(0, v.x, dv.x, v.y, dv.y, hd2, dhd2, iq.x, bpj0, ip0.x, ip0.y, ip0.z, bEjx, bEjy, bEjz);
                }
                {
                    const float bPj = pjx   * vx + pjy   * vy + pjz   * vz;
                    const float bPi = ip0.x * vx + ip0.y * vy + ip0.z * vz;
                    acc_efg(iq.x, qj0, iq.y, qj1, sr1.w, sr2.x, sr2.y, 0u, 0u,
                            ip0.x, ip0.y, ip0.z, pjx, pjy, pjz, bPj, bPi,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else if constexpr (PACK40Q) {
                const uint4 sr0 = __ldg(rbar_q + (size_t)3 * j + 0);
                const uint4 sr1 = __ldg(rbar_q + (size_t)3 * j + 1);
                float qj0, qj1, bpj0, bpj1, pjx, pjy, pjz, bEjx, bEjy, bEjz;
                unp_h2(sr0.x, qj0, qj1); unp_h2(sr0.y, bpj0, bpj1);
                unp_h2(sr0.z, pjx, pjy); unp_h2(sr0.w, pjz, bEjx);
                unp_h2(sr1.x, bEjy, bEjz);
                const float4 iq = sIq[la]; // qi0, qi1, bphi0, bphi1
                {
                    float2 v, dv;
                    ws_sp2_vd(ld01(), f, v, dv);
                    k_rad = fmaf(dv.y, iq.w * qj1, dv.x * (iq.z * qj0));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj1 * iq.y, fmaf(dv.x, bpj0 * iq.x, k_rad));
                    qb[0] = fmaf(v.x, bpj0, qb[0]);
                    qb[1] = fmaf(v.y, bpj1, qb[1]);
                }
                const float4 ip0 = sIp0[la], ip1 = sIp1[la];
                {
                    float2 v, dv; float hd2, dhd2;
                    ws_sp2_vd(ld23(), f, v, dv);
                    ws_sp1_vd(ldu2(), f, hd2, dhd2);
                    acc_dip_ij(v.x, dv.x, v.y, dv.y, hd2, dhd2, qj0, iq.z, pjx, pjy, pjz, ip1.x, ip1.y, ip1.z);
                    if (sp_dir) {
                        ws_sp2_vd(__ldg(W.b2rtab16_23 + tidx_ji), f, v, dv);
                        ws_sp1_vd(__ldg(W.b2rtab16_u2 + tidx_ji), f, hd2, dhd2);
                    }
                    acc_dip_ji(0, v.x, dv.x, v.y, dv.y, hd2, dhd2, iq.x, bpj0, ip0.x, ip0.y, ip0.z, bEjx, bEjy, bEjz);
                }
                {
                    const float aEi = ip1.x * vx + ip1.y * vy + ip1.z * vz;
                    const float bPj = pjx   * vx + pjy   * vy + pjz   * vz;
                    const float aEj = bEjx  * vx + bEjy  * vy + bEjz  * vz;
                    const float bPi = ip0.x * vx + ip0.y * vy + ip0.z * vz;
                    const uint2 sr2 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)3 * j + 2));
                    float Qj[5], bTj[5];
                    unp_h2(sr1.y, Qj[0], Qj[1]); unp_h2(sr1.z, Qj[2], Qj[3]); unp_h2(sr1.w, Qj[4], bTj[0]);
                    unp_h2(sr2.x, bTj[1], bTj[2]); unp_h2(sr2.y, bTj[3], bTj[4]);
                    acc_q(iq.x, qj0, iq.z, bpj0, Qj, bTj,
                          ip0.x, ip0.y, ip0.z, pjx, pjy, pjz, ip1.x, ip1.y, ip1.z, bEjx, bEjy, bEjz,
                          aEi, bPj, aEj, bPi);
                }
            } else if constexpr (PACK64Q || PACK64EFG2 || PACK40) {
                // V18/V24 PACK40 (48B), V26 PACK64Q & V30/V31 PACK64EFG2 (single 64B aligned cacheline rbar_q[4*j + 0..3]!)
                const size_t rbase = (PACK64Q || PACK64EFG2) ? ((size_t)4 * j) : ((size_t)3 * j);
                const uint4 sr0 = __ldg(rbar_q + rbase + 0);
                float qj0, qj1, bpj0, bpj1;
                unp_h2(sr0.x, qj0, qj1); unp_h2(sr0.z, bpj0, bpj1);
                const float4 iq = sIq[la], ibp = sIbp[la];
                if constexpr (DO_SD) {
                    float2 v, dv;
                    ws_sp2_vd(ld01(), f, v, dv);
                    k_rad = fmaf(dv.y, ibp.y * qj1, dv.x * (ibp.x * qj0));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj1 * iq.y, fmaf(dv.x, bpj0 * iq.x, k_rad));
                    qb[0] = fmaf(v.x, bpj0, qb[0]);
                    qb[1] = fmaf(v.y, bpj1, qb[1]);
                }
                if constexpr (CM == 4 && DO_SD) {
                    float qj2, qj3, bpj2, bpj3;
                    unp_h2(sr0.y, qj2, qj3); unp_h2(sr0.w, bpj2, bpj3);
                    float2 v, dv;
                    ws_sp2_vd(ld23(), f, v, dv);
                    k_rad = fmaf(dv.y, ibp.w * qj3, fmaf(dv.x, ibp.z * qj2, k_rad));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_23 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj3 * iq.w, fmaf(dv.x, bpj2 * iq.z, k_rad));
                    qb[2] = fmaf(v.x, bpj2, qb[2]);
                    qb[3] = fmaf(v.y, bpj3, qb[3]);
                }
                const uint4 sr1 = __ldg(rbar_q + rbase + 1);
                const uint4 sr2 = (PACK64Q || PACK64EFG2) ? __ldg(rbar_q + rbase + 2)
                                                          : make_uint4(__ldg(reinterpret_cast<const uint2*>(rbar_q + rbase + 2)).x,
                                                                       __ldg(reinterpret_cast<const uint2*>(rbar_q + rbase + 2)).y, 0u, 0u);
                const float4 ip0 = sIp0[la], ip1 = sIp1[la], ie1 = sIE1[la];
                if constexpr (DO_SD) {
                    float2 hsd, dhsd, fd1, dfd1, hd2, dhd2;
                    ws_sp2_vd(ld45(), f, hsd, dhsd);
                    ws_sp2_vd(ld67(), f, fd1, dfd1);
                    ws_sp2_vd(ld89(), f, hd2, dhd2);
                    {
                        float pjx0, pjy0, pjz0, dum;
                        unp_h2(sr1.x, pjx0, pjy0); unp_h2(sr1.y, pjz0, dum);
                        acc_dip_ij(hsd.x, dhsd.x, fd1.x, dfd1.x, hd2.x, dhd2.x, qj0, ibp.x, pjx0, pjy0, pjz0, ip1.z, ip1.w, ie1.x);
                    }
                    {
                        float pjx1, pjy1, pjz1, dum;
                        unp_h2(sr1.w, pjx1, pjy1); unp_h2(sr2.x, pjz1, dum);
                        acc_dip_ij(hsd.y, dhsd.y, fd1.y, dfd1.y, hd2.y, dhd2.y, qj1, ibp.y, pjx1, pjy1, pjz1, ie1.y, ie1.z, ie1.w);
                    }
                    if (sp_dir) {
                        ws_sp2_vd(__ldg(W.b2rtab16_45 + tidx_ji), f, hsd, dhsd);
                        ws_sp2_vd(__ldg(W.b2rtab16_67 + tidx_ji), f, fd1, dfd1);
                        ws_sp2_vd(__ldg(W.b2rtab16_89 + tidx_ji), f, hd2, dhd2);
                    }
                    {
                        float dum, bxj0, byj0, bzj0;
                        unp_h2(sr1.y, dum, bxj0); unp_h2(sr1.z, byj0, bzj0);
                        acc_dip_ji(0, hsd.x, dhsd.x, fd1.x, dfd1.x, hd2.x, dhd2.x, iq.x, bpj0, ip0.x, ip0.y, ip0.z, bxj0, byj0, bzj0);
                    }
                    {
                        float dum, bxj1, byj1, bzj1;
                        unp_h2(sr2.x, dum, bxj1); unp_h2(sr2.y, byj1, bzj1);
                        acc_dip_ji(1, hsd.y, dhsd.y, fd1.y, dfd1.y, hd2.y, dhd2.y, iq.y, bpj1, ip0.w, ip1.x, ip1.y, bxj1, byj1, bzj1);
                    }
                }
                if constexpr (DO_QE && (PACK64Q || PACK64EFG2)) {
                    const uint4 sr3 = __ldg(rbar_q + rbase + 3);
                    float pjx0, pjy0, pjz0, bxj0, byj0, bzj0;
                    unp_h2(sr1.x, pjx0, pjy0); unp_h2(sr1.y, pjz0, bxj0); unp_h2(sr1.z, byj0, bzj0);
                    const float bPj0 = pjx0  * vx + pjy0  * vy + pjz0  * vz;
                    const float bPi0 = ip0.x * vx + ip0.y * vy + ip0.z * vz;
                    if constexpr (PACK64Q) {
                        float t0j[5], t1j[5];
                        unp_h2(sr2.z, t0j[0], t0j[1]); unp_h2(sr2.w, t0j[2], t0j[3]);
                        unp_h2(sr3.x, t0j[4], t1j[0]); unp_h2(sr3.y, t1j[1], t1j[2]); unp_h2(sr3.z, t1j[3], t1j[4]);
                        const float aEi0 = ip1.z * vx + ip1.w * vy + ie1.x * vz;
                        const float aEj0 = bxj0  * vx + byj0  * vy + bzj0  * vz;
                        acc_q(iq.x, qj0, ibp.x, bpj0, t0j, t1j,
                              ip0.x, ip0.y, ip0.z, pjx0, pjy0, pjz0, ip1.z, ip1.w, ie1.x, bxj0, byj0, bzj0,
                              aEi0, bPj0, aEj0, bPi0);
                    } else {
                        float pjx1, pjy1, pjz1, dum;
                        unp_h2(sr1.w, pjx1, pjy1); unp_h2(sr2.x, pjz1, dum);
                        const float bPj1 = pjx1  * vx + pjy1  * vy + pjz1  * vz;
                        const float bPi1 = ip0.w * vx + ip1.x * vy + ip1.y * vz;
                        acc_efg(iq.x, qj0, iq.y, qj1, sr2.z, sr2.w, sr3.x, sr3.y, sr3.z,
                                ip0.x, ip0.y, ip0.z, pjx0, pjy0, pjz0, bPj0, bPi0,
                                ip0.w, ip1.x, ip1.y, pjx1, pjy1, pjz1, bPj1, bPi1);
                    }
                }
            } else {
                const uint4 sqj = __ldg(send_q + ((CQ == 1) ? ((size_t)2 * j) : (size_t)j));
                const uint4 rqj = __ldg(rbar_q + j);
                float qj0, qj1, bpj0, bpj1;
                unp_h2(sqj.x, qj0, qj1); unp_h2(rqj.x, bpj0, bpj1);
                const float4 iq = sIq[la], ibp = sIbp[la];
                float2 v01, dv01;
                ws_sp2_vd(ld01(), f, v01, dv01);
                k_rad = fmaf(dv01.y, ibp.y * qj1 + bpj1 * iq.y, dv01.x * (ibp.x * qj0 + bpj0 * iq.x));
                qb[0] = fmaf(v01.x, bpj0, qb[0]);
                qb[1] = fmaf(v01.y, bpj1, qb[1]);
                if constexpr (CM == 4) {
                    float qj2, qj3, bpj2, bpj3;
                    unp_h2(sqj.y, qj2, qj3); unp_h2(rqj.y, bpj2, bpj3);
                    float2 v23, dv23;
                    ws_sp2_vd(ld23(), f, v23, dv23);
                    k_rad = fmaf(dv23.y, ibp.w * qj3 + bpj3 * iq.w, fmaf(dv23.x, ibp.z * qj2 + bpj2 * iq.z, k_rad));
                    qb[2] = fmaf(v23.x, bpj2, qb[2]);
                    qb[3] = fmaf(v23.y, bpj3, qb[3]);
                }
                if constexpr (CV == 2) {
                    float pjx0, pjx1, pjy0, pjy1, pjz0, pjz1;
                    float bxj0, bxj1, byj0, byj1, bzj0, bzj1;
                    unp_h2(sqj.z, pjx0, pjx1); unp_h2(sqj.w, pjy0, pjy1); unp_h2(__ldg(send_vz + j), pjz0, pjz1);
                    unp_h2(rqj.z, bxj0, bxj1); unp_h2(rqj.w, byj0, byj1); unp_h2(__ldg(rbar_z + j), bzj0, bzj1);
                    float2 hsd, dhsd, fd1, dfd1, hd2, dhd2;
                    ws_sp2_vd(ld45(), f, hsd, dhsd);
                    ws_sp2_vd(ld67(), f, fd1, dfd1);
                    ws_sp2_vd(ld89(), f, hd2, dhd2);
                    const float4 ip0 = sIp0[la], ip1 = sIp1[la], ie1 = sIE1[la];
                    auto acc_k = [&](int k, float hs, float dhs, float f1, float df1, float h2, float dh2,
                                     float qi_k, float qj_k, float bpi_k, float bpj_k,
                                     float pix, float piy, float piz, float pjx, float pjy, float pjz,
                                     float bEix, float bEiy, float bEiz, float bEjx, float bEjy, float bEjz) {
                        const float aEi = bEix * vx + bEiy * vy + bEiz * vz;
                        const float bPj = pjx  * vx + pjy  * vy + pjz  * vz;
                        const float aEj = bEjx * vx + bEjy * vy + bEjz * vz;
                        const float bPi = pix  * vx + piy  * vy + piz  * vz;
                        const float sdt = bpi_k * bPj - qj_k * aEi + qi_k * aEj - bpj_k * bPi;
                        const float dpt = (bEix * pjx + bEiy * pjy + bEiz * pjz) + (bEjx * pix + bEjy * piy + bEjz * piz);
                        const float d2t = aEi * bPj + aEj * bPi;
                        k_rad = fmaf(dh2, d2t, fmaf(df1, dpt, fmaf(dhs, sdt, k_rad)));
                        const float c_pj = fmaf(h2, aEi,  hs * bpi_k);
                        const float c_Ei = fmaf(h2, bPj, -hs * qj_k);
                        const float c_Ej = fmaf(h2, bPi,  hs * qi_k);
                        const float c_pi = fmaf(h2, aEj, -hs * bpj_k);
                        gvx = fmaf(c_pj, pjx, fmaf(c_Ei, bEix, fmaf(c_Ej, bEjx, fmaf(c_pi, pix, gvx))));
                        gvy = fmaf(c_pj, pjy, fmaf(c_Ei, bEiy, fmaf(c_Ej, bEjy, fmaf(c_pi, piy, gvy))));
                        gvz = fmaf(c_pj, pjz, fmaf(c_Ei, bEiz, fmaf(c_Ej, bEjz, fmaf(c_pi, piz, gvz))));
                        qb[k] = fmaf(hs, aEj, qb[k]);
                        pbx[k] = fmaf(c_pi, vx, fmaf(f1, bEjx, pbx[k]));
                        pby[k] = fmaf(c_pi, vy, fmaf(f1, bEjy, pby[k]));
                        pbz[k] = fmaf(c_pi, vz, fmaf(f1, bEjz, pbz[k]));
                    };
                    acc_k(0, hsd.x, dhsd.x, fd1.x, dfd1.x, hd2.x, dhd2.x, iq.x, qj0, ibp.x, bpj0,
                          ip0.x, ip0.y, ip0.z, pjx0, pjy0, pjz0, ip1.z, ip1.w, ie1.x, bxj0, byj0, bzj0);
                    acc_k(1, hsd.y, dhsd.y, fd1.y, dfd1.y, hd2.y, dhd2.y, iq.y, qj1, ibp.y, bpj1,
                          ip0.w, ip1.x, ip1.y, pjx1, pjy1, pjz1, ie1.y, ie1.z, ie1.w, bxj1, byj1, bzj1);
                }
            }
            }  // end if (same_rc || d2 < W.b2r_rc2)
            const float kr = (2.0f * W.b2r_idu) * k_rad;
            float efx = -kr * vx - gvx, efy = -kr * vy - gvy, efz = -kr * vz - gvz;
            if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, (int)__float_as_uint(pj.w), W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
            fx += efx; fy += efy; fz += efz;
            if constexpr (FUSE_TAIL_E) {
                const int sj = (int)__float_as_uint(pj.w);
                float V, dV;
                if (same_rc && (!kWsStoCap || cap_r <= 0.0f)) {
#if LOUPT_WS_B2RB_LDG
                    ws_sp1_vd(__ldg(sTailPtr[sj] + b2_idx), b2_f, V, dV);
#else
                    ws_sp1_vd(sTail[sj * NI + b2_idx], b2_f, V, dV);
#endif
                } else {
                    const float tt = ((kWsStoCap && cap_r > 0.0f) ? (cap_r * cap_r) : d2) * W.tail_idu;
                    const int tidx = min((int)tt, NI - 1);
                    const float tf = tt - (float)tidx;
#if LOUPT_WS_B2RB_LDG
                    ws_sp1_vd(__ldg(sTailPtr[sj] + tidx), tf, V, dV);
#else
                    ws_sp1_vd(sTail[sj * NI + tidx], tf, V, dV);
#endif
                }
                e_tail += 0.5f * V;
                float vxp = vx, vyp = vy, vzp = vz;
                if constexpr (kWsStoCap) if (cap_r > 0.0f) { vxp = pi.x - pj.x + sv.x; vyp = pi.y - pj.y + sv.y; vzp = pi.z - pj.z + sv.z; }
                const float kt = (2.0f * W.tail_idu) * dV;
                fx = fmaf(-kt, vxp, fx); fy = fmaf(-kt, vyp, fy); fz = fmaf(-kt, vzp, fz);
            }
        }
    }
    for (int off = 4; off > 0; off >>= 1) {
        fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
        fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
        fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
        if constexpr (FUSE_TAIL_E) e_tail += __shfl_down_sync(0xffffffffu, e_tail, off, 8);
#pragma unroll
        for (int c = 0; c < CM; ++c) qb[c] += __shfl_down_sync(0xffffffffu, qb[c], off, 8);
        if constexpr (CV > 0) {
#pragma unroll
            for (int k = 0; k < CV; ++k) {
                pbx[k] += __shfl_down_sync(0xffffffffu, pbx[k], off, 8);
                pby[k] += __shfl_down_sync(0xffffffffu, pby[k], off, 8);
                pbz[k] += __shfl_down_sync(0xffffffffu, pbz[k], off, 8);
            }
        }
        if constexpr (CQ == 1 && DO_QE) {
#pragma unroll
            for (int m = 0; m < 5; ++m) dQb[m] += __shfl_down_sync(0xffffffffu, dQb[m], off, 8);
        }
    }
    if (active && ln == 0) {
        if constexpr (CH_TILE == 2) {
            F[3 * i + 0] += fx;
            F[3 * i + 1] += fy;
            F[3 * i + 2] += fz;
            uint4 cq = dsend_q_out[i];
            float q0, q1, px0, px1, py0, py1, pz0, pz1;
            unp_h2(cq.x, q0, q1);
            unp_h2(cq.z, px0, px1);
            unp_h2(cq.w, py0, py1);
            unp_h2(dsend_vz_out[i], pz0, pz1);
            cq.x = pk_h2(q0 + qb[0], q1 + qb[1]);
            cq.z = pk_h2(px0 + pbx[0], px1 + pbx[1]);
            cq.w = pk_h2(py0 + pby[0], py1 + pby[1]);
            dsend_q_out[i] = cq;
            dsend_vz_out[i] = pk_h2(pz0 + pbz[0], pz1 + pbz[1]);
            if constexpr (CQ == 1) {
                const float4 dd2 = __ldg(dsend_dir + (size_t)2 * Np + i), dd3 = __ldg(dsend_dir + (size_t)3 * Np + i);
                dQb[0] += dd2.z; dQb[1] += dd2.w; dQb[2] += dd3.x; dQb[3] += dd3.y; dQb[4] += dd3.z;
                dsend_Q_out[i] = make_uint4(pk_h2(dQb[0], dQb[1]), pk_h2(dQb[2], dQb[3]), pk_h2(dQb[4], 0.0f), 0u);
            }
        } else {
        if constexpr (HAS_SW_E) {
            F[3 * i + 0] = Fzs[3 * i + 0] + fx;
            F[3 * i + 1] = Fzs[3 * i + 1] + fy;
            F[3 * i + 2] = Fzs[3 * i + 2] + fz;
        } else {
            F[3 * i + 0] = fx;
            F[3 * i + 1] = fy;
            F[3 * i + 2] = fz;
        }
        if constexpr (PACK20 || PACK32EFG1 || PACK40EFG2) {
            const float4 dd0 = __ldg(dsend_dir + i);
            const float ddz = __ldg(reinterpret_cast<const float*>(dsend_dir + (size_t)Np) + i);
            qb[0] += dd0.x; qb[1] += dd0.y; pbx[0] += dd0.z; pby[0] += dd0.w; pbz[0] += ddz;
        } else if constexpr (PACK40Q) {
            const float4 dd0 = __ldg(dsend_dir + i), dd1 = __ldg(dsend_dir + (size_t)Np + i);
            const float2 dd2 = __ldg(reinterpret_cast<const float2*>(dsend_dir + (size_t)2 * Np) + i);
            qb[0] += dd0.x; qb[1] += dd0.y; pbx[0] += dd0.z; pby[0] += dd0.w; pbz[0] += dd1.x;
            dQb[0] += dd1.y; dQb[1] += dd1.z; dQb[2] += dd1.w; dQb[3] += dd2.x; dQb[4] += dd2.y;
        } else if constexpr (CM == 2 && CV == 0) {
            const float2 dd0 = __ldg(reinterpret_cast<const float2*>(dsend_dir) + i);
            qb[0] += dd0.x; qb[1] += dd0.y;
        } else if constexpr (CM == 4 && CV == 0) {
            const float4 dd0 = __ldg(dsend_dir + i);
            qb[0] += dd0.x; qb[1] += dd0.y; qb[2] += dd0.z; qb[3] += dd0.w;
        } else if constexpr (CM == 4 && CV == 1) {
            const float4 dd0 = __ldg(dsend_dir + i), dd1 = __ldg(dsend_dir + (size_t)Np + i);
            qb[0] += dd0.x; qb[1] += dd0.y; qb[2] += dd0.z; qb[3] += dd0.w;
            pbx[0] += dd1.x; pby[0] += dd1.y; pbz[0] += dd1.z;
        } else if constexpr (CM == 2 && CV == 2) {
            const float4 dd0 = __ldg(dsend_dir + i), dd1 = __ldg(dsend_dir + (size_t)Np + i);
            qb[0] += dd0.x; qb[1] += dd0.y; pbx[0] += dd0.z; pbx[1] += dd0.w;
            pby[0] += dd1.x; pby[1] += dd1.y; pbz[0] += dd1.z; pbz[1] += dd1.w;
        } else if constexpr (CM == 4 && CV == 2 && CQ == 1) {
            const float4 dd0 = __ldg(dsend_dir + i), dd1 = __ldg(dsend_dir + (size_t)Np + i);
            const float4 dd2 = __ldg(dsend_dir + (size_t)2 * Np + i), dd3 = __ldg(dsend_dir + (size_t)3 * Np + i);
            qb[0] += dd0.x; qb[1] += dd0.y; qb[2] += dd0.z; qb[3] += dd0.w;
            pbx[0] += dd1.x; pbx[1] += dd1.y; pby[0] += dd1.z; pby[1] += dd1.w;
            pbz[0] += dd2.x; pbz[1] += dd2.y;
            if constexpr (DO_QE) { dQb[0] += dd2.z; dQb[1] += dd2.w; dQb[2] += dd3.x; dQb[3] += dd3.y; dQb[4] += dd3.z; }
        } else if constexpr (CM == 4 && CV == 2) {
            const float4 dd0 = __ldg(dsend_dir + i), dd1 = __ldg(dsend_dir + (size_t)Np + i);
            const float2 dd2 = __ldg(reinterpret_cast<const float2*>(dsend_dir + (size_t)2 * Np) + i);
            qb[0] += dd0.x; qb[1] += dd0.y; qb[2] += dd0.z; qb[3] += dd0.w;
            pbx[0] += dd1.x; pbx[1] += dd1.y; pby[0] += dd1.z; pby[1] += dd1.w;
            pbz[0] += dd2.x; pbz[1] += dd2.y;
        }
        dsend_q_out[i]  = make_uint4(
            pk_h2(qb[0], qb[1]),
            pk_h2((CM == 4) ? qb[2] : 0.0f, (CM == 4) ? qb[3] : 0.0f),
            pk_h2((CV >= 1) ? pbx[0] : 0.0f, (CV == 2) ? pbx[1] : 0.0f),
            pk_h2((CV >= 1) ? pby[0] : 0.0f, (CV == 2) ? pby[1] : 0.0f));
        dsend_vz_out[i] = pk_h2((CV >= 1) ? pbz[0] : 0.0f, (CV == 2) ? pbz[1] : 0.0f);
        if constexpr (CQ == 1 && DO_QE) {
            dsend_Q_out[i] = make_uint4(pk_h2(dQb[0], dQb[1]), pk_h2(dQb[2], dQb[3]), pk_h2(dQb[4], 0.0f), 0u);
        }
        if constexpr (FUSE_TAIL_E) {
            if (!Eg_out) et_out[i] = e_tail;
        }
        }
    }
    if constexpr (FUSE_TAIL_E) {
        if (Eg_out) {
            float e_lane = (active && ln == 0) ? e_tail : 0.0f;
            for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
            __shared__ float sEt[8];
            if ((tid & 31) == 0) sEt[tid >> 5] = e_lane;
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sEt[w];
                atomicAdd(Eg_out, sum);
            }
        }
    }
}

// Lightweight scalar-only far-band B2-R backward kernel (+ optional fused tail) for FMR-3 Part A:
// Reads only 8 B/edge (qj0, qj1, bpj0, bpj1) + sT01 + sTail, updating F, dsend_q_out.x, and et_out/Eg_out via +=.
template <bool FUSE_TAIL, int S_T, bool B2R_SP, int R_STRIDE, bool OVERWRITE = false>
__global__ void __launch_bounds__(256, 6) k_ws_b2r_bwd_far_s2_f16(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ row2, const int* __restrict__ b2r_near, const uint32_t* __restrict__ il2,
    const float4* __restrict__ pos_s, const float4* __restrict__ sh_in,
    const uint4* __restrict__ rbar_q,
    const uint2* __restrict__ ttab16,
    WsWeights W,
    float* __restrict__ et_out, float* __restrict__ Eg_out,
    uint4* __restrict__ dsend_q_out,
    float* __restrict__ F) {
    constexpr int NI = 128;
    constexpr int NS_T = B2R_SP ? S_T : 1;
    __shared__ float4 sSh[32];
    __shared__ int sPairOffJi[B2R_SP ? S_T : 1];
    __shared__ __align__(16) uint4 sT01[NS_T * NI];
    __shared__ __align__(8)  uint2 sTail[FUSE_TAIL ? (S_T * NI) : 1];
    __shared__ __align__(16) float4 sIq[32];
    const int tid = threadIdx.x;
    const int zt = blk_z[blockIdx.x >> 2];
    if (tid < 32) sSh[tid] = sh_in[tid];
    for (int s = 0; s < NS_T; ++s) {
        const int p_off = B2R_SP ? ((W.b2r_sp == 2 ? (zt * S_T + s) : (min(zt, s) * S_T - min(zt, s) * (min(zt, s) - 1) / 2 + (max(zt, s) - min(zt, s)))) * NI) : 0;
        if (tid < NI) sT01[s * NI + tid] = W.b2rtab16_01[p_off + tid];
    }
    if constexpr (B2R_SP) {
        if (tid < S_T) {
            const int pa = min(zt, tid), pb = max(zt, tid);
            sPairOffJi[tid] = ((W.b2r_sp == 2) ? (tid * S_T + zt) : (pa * S_T - pa * (pa - 1) / 2 + (pb - pa))) * NI;
        }
    }
    if constexpr (FUSE_TAIL) {
        for (int s = 0; s < S_T; ++s) {
            const int pa = min(zt, s), pb = max(zt, s);
            const uint2* tp = ttab16 + (size_t)(pa * S_T - pa * (pa - 1) / 2 + (pb - pa)) * NI;
            for (int k = tid; k < NI; k += 256) sTail[s * NI + k] = tp[k];
        }
    }
    __syncthreads();

    const int la = tid >> 3, ln = tid & 7;
    const int i = blockIdx.x * 32 + la;
    const bool active = (i < Np && orig_of[i] >= 0);
    if (active && ln == 0) {
        float qi0, qi1, bp0, bp1, dum;
        if constexpr (R_STRIDE >= 2) {
            const uint2 sr0 = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)R_STRIDE * i));
            unp_h2(sr0.x, qi0, qi1);
            unp_h2(sr0.y, bp0, bp1);
        } else {
            const uint4 rq = __ldg(rbar_q + i);
            unp_h2(rq.x, qi0, qi1);
            unp_h2(rq.z, dum, bp0);
            unp_h2(rq.w, bp1, dum);
        }
        sIq[la] = make_float4(qi0, qi1, bp0, bp1);
    }
    __syncwarp();

    float fx = 0.0f, fy = 0.0f, fz = 0.0f, e_tail = 0.0f;
    float qb0 = 0.0f, qb1 = 0.0f;
    bool has_far = false;
    if (active) {
        const int e_far = b2r_near ? (row2[i] + __ldg(b2r_near + i)) : row2[i], e1 = row2[i + 1];
        if (e_far < e1) {
            has_far = true;
            const float4 pi = __ldg(pos_s + i);
            const bool same_rc = (!FUSE_TAIL) || (W.tail_rt2 == W.b2r_rc2);
            const float4 iq = sIq[la];
#pragma unroll 1
            for (int e = e_far + ln; e < e1; e += 8) {
                const uint32_t eid = __ldg(il2 + e);
                const int j = (int)(eid >> 5);
                const float4 pj = __ldg(pos_s + j);
                const float4 sv = sSh[eid & 31u];
                float vx = pi.x - pj.x + sv.x, vy = pi.y - pj.y + sv.y, vz = pi.z - pj.z + sv.z;
                float d2 = vx * vx + vy * vy + vz * vz;
                if (d2 >= (FUSE_TAIL ? W.tail_rt2 : W.b2r_rc2)) continue;
                [[maybe_unused]] float cap_r = 0.0f;
                if constexpr (kWsStoCap) if (W.sto_cap) ws_sto_cap_fwd(zt, (int)__float_as_uint(pj.w), W.sto_cap_w, vx, vy, vz, d2, cap_r);
                float k_rad = 0.0f;
                int b2_idx = 0; float b2_f = 0.0f;
                const int sj = (B2R_SP || FUSE_TAIL) ? (int)__float_as_uint(pj.w) : 0;
                if (same_rc || d2 < W.b2r_rc2) {
                    const float t = d2 * W.b2r_idu;
                    const int idx = min((int)t, NI - 1);
                    const float f = t - (float)idx;
                    b2_idx = idx; b2_f = f;
                    const int tidx = B2R_SP ? (sj * NI + idx) : idx;
                    const bool sp_dir = (B2R_SP && W.b2r_sp == 2 && sj != zt);
                    const int tidx_ji = B2R_SP ? (sPairOffJi[sj] + idx) : idx;
                    float qj0, qj1, bpj0, bpj1, dum;
                    if constexpr (R_STRIDE >= 2) {
                        const uint2 srj = __ldg(reinterpret_cast<const uint2*>(rbar_q + (size_t)R_STRIDE * j));
                        unp_h2(srj.x, qj0, qj1);
                        unp_h2(srj.y, bpj0, bpj1);
                    } else {
                        const uint4 rqj = __ldg(rbar_q + j);
                        unp_h2(rqj.x, qj0, qj1);
                        unp_h2(rqj.z, dum, bpj0);
                        unp_h2(rqj.w, bpj1, dum);
                    }
                    float2 v, dv;
                    ws_sp2_vd(sT01[tidx], f, v, dv);
                    k_rad = fmaf(dv.y, iq.w * qj1, dv.x * (iq.z * qj0));
                    if (sp_dir) ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, v, dv);
                    k_rad = fmaf(dv.y, bpj1 * iq.y, fmaf(dv.x, bpj0 * iq.x, k_rad));
                    qb0 = fmaf(v.x, bpj0, qb0);
                    qb1 = fmaf(v.y, bpj1, qb1);
                }
                const float kr = (2.0f * W.b2r_idu) * k_rad;
                float efx = -kr * vx, efy = -kr * vy, efz = -kr * vz;
                if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, sj, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
                fx += efx; fy += efy; fz += efz;
                if constexpr (FUSE_TAIL) {
                    float V, dV;
                    if (same_rc && (!kWsStoCap || cap_r <= 0.0f)) {
                        ws_sp1_vd(sTail[sj * NI + b2_idx], b2_f, V, dV);
                    } else {
                        const float tt = ((kWsStoCap && cap_r > 0.0f) ? (cap_r * cap_r) : d2) * W.tail_idu;
                        const int tidx_t = min((int)tt, NI - 1);
                        const float tf = tt - (float)tidx_t;
                        ws_sp1_vd(sTail[sj * NI + tidx_t], tf, V, dV);
                    }
                    e_tail += 0.5f * V;
                    float vxp = vx, vyp = vy, vzp = vz;
                    if constexpr (kWsStoCap) if (cap_r > 0.0f) { vxp = pi.x - pj.x + sv.x; vyp = pi.y - pj.y + sv.y; vzp = pi.z - pj.z + sv.z; }
                    const float kt = (2.0f * W.tail_idu) * dV;
                    fx = fmaf(-kt, vxp, fx); fy = fmaf(-kt, vyp, fy); fz = fmaf(-kt, vzp, fz);
                }
            }
        }
    }
    for (int off = 4; off > 0; off >>= 1) {
        fx += __shfl_down_sync(0xffffffffu, fx, off, 8);
        fy += __shfl_down_sync(0xffffffffu, fy, off, 8);
        fz += __shfl_down_sync(0xffffffffu, fz, off, 8);
        qb0 += __shfl_down_sync(0xffffffffu, qb0, off, 8);
        qb1 += __shfl_down_sync(0xffffffffu, qb1, off, 8);
        if constexpr (FUSE_TAIL) e_tail += __shfl_down_sync(0xffffffffu, e_tail, off, 8);
    }
    if constexpr (OVERWRITE) {
        if (active && ln == 0) {
            F[3 * i + 0] = fx;
            F[3 * i + 1] = fy;
            F[3 * i + 2] = fz;
            dsend_q_out[i] = make_uint4(pk_h2(qb0, qb1), 0u, 0u, 0u);
        }
    } else if (has_far && ln == 0) {
        F[3 * i + 0] += fx;
        F[3 * i + 1] += fy;
        F[3 * i + 2] += fz;
        uint32_t* qxp = reinterpret_cast<uint32_t*>(dsend_q_out + i);
        float q0, q1;
        unp_h2(*qxp, q0, q1);
        *qxp = pk_h2(q0 + qb0, q1 + qb1);
        if constexpr (FUSE_TAIL) {
            if (!Eg_out) et_out[i] += e_tail;
        }
    }
    if constexpr (FUSE_TAIL) {
        if (Eg_out) {
            float e_lane = (has_far && ln == 0) ? e_tail : 0.0f;
            for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
            __shared__ float sEt[8];
            if ((tid & 31) == 0) sEt[tid >> 5] = e_lane;
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += sEt[w];
                if (sum != 0.0f) atomicAdd(Eg_out, sum);
            }
        }
    }
}

// FMR-3 Part B (--b2r-iter 2) relay kernels for CM=2, CV=1, CQ=1 (Cmr=2, Cvr=0|1):
template <int CVR>
__global__ void k_ws_b2r_relay_fwd_s21(
    int Np, const int* __restrict__ orig_of, const int* __restrict__ zs,
    const float4* __restrict__ b2r_f0, WsWeights W,
    uint4* __restrict__ send_q1, float4* __restrict__ b2r_f_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Np) return;
    if (orig_of[i] < 0) {
        send_q1[i] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (CVR == 0) {
            b2r_f_out[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            b2r_f_out[(size_t)Np + i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            b2r_f_out[(size_t)2 * Np + i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    const int z = zs[i];
    const float4 f0 = b2r_f0[i];
    const float4 f0_1 = b2r_f0[(size_t)Np + i];
    const float u0 = tanhf(f0.x), u1 = tanhf(f0.y);
    const float* Wr_s = W.b2r_Wrels + (size_t)z * 4;
    const float xm1_0 = fmaf(Wr_s[0], u0, Wr_s[1] * u1);
    const float xm1_1 = fmaf(Wr_s[2], u0, Wr_s[3] * u1);
    if constexpr (CVR > 0) {
        const float e0 = f0.z, e1 = f0.w, e2 = f0_1.x;
        const float s = rsqrtf(1.0f + e0 * e0 + e1 * e1 + e2 * e2);
        const float wv = W.b2r_Wrelv[z] * s;
        send_q1[i] = make_uint4(pk_h2(xm1_0, xm1_1), pk_h2(wv * e2, 0.0f), pk_h2(wv * e0, 0.0f), pk_h2(wv * e1, 0.0f));
    } else {
        send_q1[i] = make_uint4(pk_h2(xm1_0, xm1_1), 0u, 0u, 0u);
        b2r_f_out[i] = f0;
        b2r_f_out[(size_t)Np + i] = f0_1;
        b2r_f_out[(size_t)2 * Np + i] = b2r_f0[(size_t)2 * Np + i];
    }
}

template <int = 0>
__global__ void k_ws_b2r_add_f1_s21(
    int Np, const float4* __restrict__ b2r_f0, const float4* __restrict__ b2r_f1,
    float4* __restrict__ b2r_f_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Np) return;
    const float4 a0 = b2r_f0[i], b0 = b2r_f1[i];
    const float4 a1 = b2r_f0[(size_t)Np + i];
    const float bz = reinterpret_cast<const float*>(b2r_f1 + (size_t)Np)[i];
    b2r_f_out[i] = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
    b2r_f_out[(size_t)Np + i] = make_float4(a1.x + bz, a1.y, a1.z, a1.w);
    b2r_f_out[(size_t)2 * Np + i] = b2r_f0[(size_t)2 * Np + i];
}

template <int CVR>
__global__ void k_ws_b2r_prep_rel_bwd_s21(
    int Np, const uint4* __restrict__ send_q1, const uint4* __restrict__ rbar_q,
    uint4* __restrict__ rbar_q1, uint32_t* __restrict__ rbar_z1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Np) return;
    const uint4 sq1 = send_q1[i];
    const uint4 sr0 = rbar_q[(size_t)3 * i + 0];
    if constexpr (CVR > 0) {
        const uint4 sr1 = rbar_q[(size_t)3 * i + 1];
        const uint32_t pix_piy = (sq1.z & 0xffffu) | ((sq1.w & 0xffffu) << 16);
        const uint32_t piz_bp0 = (sq1.y & 0xffffu) | ((sr0.y & 0xffffu) << 16);
        const uint32_t bp1_bEx = (sr0.y >> 16) | (sr0.w & 0xffff0000u);
        rbar_q1[i] = make_uint4(sq1.x, pix_piy, piz_bp0, bp1_bEx);
        rbar_z1[i] = sr1.x;
    } else {
        rbar_q1[i] = make_uint4(sq1.x, 0u, (sr0.y & 0xffffu) << 16, sr0.y >> 16);
    }
}

template <int CVR>
__global__ void k_ws_b2r_relay_bwd_s21(
    int Np, const int* __restrict__ orig_of, const int* __restrict__ zs,
    const float4* __restrict__ b2r_f0, WsWeights W,
    const uint4* __restrict__ dsend_q1, const uint32_t* __restrict__ dsend_vz1,
    uint4* __restrict__ rbar_q) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Np || orig_of[i] < 0) return;
    const int z = zs[i];
    const float4 f0 = b2r_f0[i];
    const uint4 dq1 = dsend_q1[i];
    float xm1b0, xm1b1;
    unp_h2(dq1.x, xm1b0, xm1b1);
    const float* Wr_s = W.b2r_Wrels + (size_t)z * 4;
    const float u0 = tanhf(f0.x), u1 = tanhf(f0.y);
    const float dr0 = (Wr_s[0] * xm1b0 + Wr_s[2] * xm1b1) * (1.0f - u0 * u0);
    const float dr1 = (Wr_s[1] * xm1b0 + Wr_s[3] * xm1b1) * (1.0f - u1 * u1);
    uint4 rq0 = rbar_q[(size_t)3 * i + 0];
    float bp0, bp1;
    unp_h2(rq0.y, bp0, bp1);
    rq0.y = pk_h2(bp0 + dr0, bp1 + dr1);
    if constexpr (CVR > 0) {
        const float e0 = f0.z, e1 = f0.w, e2 = b2r_f0[(size_t)Np + i].x;
        float vx, vy, vz, dum;
        unp_h2(dq1.z, vx, dum);
        unp_h2(dq1.w, vy, dum);
        unp_h2(dsend_vz1[i], vz, dum);
        const float wv = W.b2r_Wrelv[z];
        const float a00 = wv * vx, a01 = wv * vy, a02 = wv * vz;
        const float s2 = 1.0f / (1.0f + e0 * e0 + e1 * e1 + e2 * e2);
        const float s = sqrtf(s2), s3 = s * s2;
        const float ea = e0 * a00 + e1 * a01 + e2 * a02;
        float piz, bEx;
        unp_h2(rq0.w, piz, bEx);
        rq0.w = pk_h2(piz, bEx + (s * a00 - s3 * ea * e0));
        uint32_t* rx1 = reinterpret_cast<uint32_t*>(rbar_q + (size_t)3 * i + 1);
        float bEy, bEz;
        unp_h2(*rx1, bEy, bEz);
        *rx1 = pk_h2(bEy + (s * a01 - s3 * ea * e1), bEz + (s * a02 - s3 * ea * e2));
    }
    rbar_q[(size_t)3 * i + 0] = rq0;
}

template <int = 0>
__global__ void k_ws_add_f3(int Np, const float* __restrict__ src, float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * Np) dst[i] += src[i];
}

// =========================================================================
// KERNEL 1 (L = 1): Warp-Striped E2a L1 Forward (V4 + V23-K2 fused HAS_L0V!)
// =========================================================================
template <int FC, int SP, int C0, int C, int K2, int H, bool TWO_L, int DG_MODE, bool HAS_DIR = false, int B2P_CM = 0, bool R2 = false, bool HAS_L0V = false, bool L1_GRAM = false>
__global__ void __launch_bounds__(128, (C == 8 && TWO_L && !HAS_L0V && SP == 2) ? 4 : ((HAS_DIR && C == 8 && SP == 3) ? 2 : 3)) k_ws_l1_fwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s0_in, const float4* __restrict__ sp0_in,
    const float* __restrict__ sw_in, const float* __restrict__ bez_in, const float* __restrict__ e0z,
    WsWeights W,
    float* __restrict__ Eml, float* __restrict__ Eg_zero, float* __restrict__ Eg_out,
    uint4* __restrict__ Hh16, uint4* __restrict__ Sd16,
    uint4* __restrict__ send_q, uint32_t* __restrict__ send_vz,
    uint4* __restrict__ Vr16, uint4* __restrict__ PQ16,
    float* __restrict__ xm_out,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    constexpr int SNc = FC * 4;
    constexpr int DIN = C + (L1_GRAM ? (K2 * (K2 + 1) / 2) : K2);
    constexpr int K2C = L1_GRAM ? K2 : (2 * K2);
    constexpr int HB = H / 8;
    constexpr int SG_FC = (C0 == 1) ? SP : FC;
    constexpr bool NEED_SAVE = TWO_L || (B2P_CM > 0);
    constexpr int WX_M = TWO_L ? 4 : (B2P_CM > 0 ? B2P_CM : 1);
    __shared__ float sC0[SNc * C];
    __shared__ float sC1[SNc * K2C];
    __shared__ float sC1V[TWO_L ? (SNc * 4) : 1];
    __shared__ float sW1[DIN * H];
    __shared__ float sAl[H], sU1[H];
    __shared__ float sWx[NEED_SAVE ? (WX_M * H) : 1], sBx[WX_M];
    __shared__ float sE0z;
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ float sG[4][SG_FC * 4][4][32];  // [wid][fc*4 + lm][nb][lane]; C0==1 stays in regs b0..b3!
    __shared__ float sGv[HAS_L0V ? 4 : 1][HAS_L0V ? 4 : 1][HAS_L0V ? 4 : 1][HAS_L0V ? 32 : 1];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (Eg_zero && blockIdx.x == 0 && tid == 0) *Eg_zero = 0.0f;
    if constexpr (kWsE4) { if (tid < 32) sSh[tid] = W.sh[tid]; }
    const int zt = blk_z[blockIdx.x];
    {
        const float* c0p = W.C1_0 + (size_t)zt * SNc * C;
        for (int k = tid; k < SNc * C; k += 128) sC0[k] = c0p[k];
        const float* c1p = W.C1F_1 + (size_t)zt * SNc * K2C;
        for (int k = tid; k < SNc * K2C; k += 128) sC1[k] = c1p[k];
        if constexpr (TWO_L) {
            const float* cvp = W.C1V + (size_t)zt * SNc * 4;
            for (int k = tid; k < SNc * 4; k += 128) sC1V[k] = cvp[k];
        }
        if constexpr (NEED_SAVE) {
            for (int k = tid; k < WX_M * H; k += 128) sWx[k] = W.Wx[k];
            if (tid < WX_M) sBx[tid] = W.bx[zt * WX_M + tid];
        }
        for (int k = tid; k < DIN * H; k += 128) sW1[k] = W.W1[k];
        if (tid < H) { sAl[tid] = W.alpha[zt * H + tid]; sU1[tid] = W.u1[zt * H + tid]; }
        if (tid == 0) sE0z = e0z ? e0z[zt] : 0.0f;
    }
    __syncthreads();

    const int i = blockIdx.x * 128 + tid;
    const bool active = (i < Np && orig_of[i] >= 0);
    float e_atom = 0.0f;
    if (active) {
    const int w = i >> 5;
    constexpr float S3 = 1.7320508075688772f;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);

    // 1. Edge sweep -> sG[wid][fc*4 + lm][n][lane]
    float b0[4] = {}, b1[4] = {}, b2[4] = {}, b3[4] = {};  // register accumulator for C0 == 1
    if constexpr (HAS_L0V) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl)
#pragma unroll
            for (int n = 0; n < 4; ++n) sGv[wid][sl][n][lane] = 0.0f;
    }
    if constexpr (C0 > 1) {
#pragma unroll
        for (int c = 0; c < C0; ++c)
#pragma unroll
            for (int lm = 0; lm < 4; ++lm)
#pragma unroll
                for (int n = 0; n < 4; ++n) sG[wid][(SP + c) * 4 + lm][n][lane] = 0.0f;
    }
    const int nruns = SP > 0 ? SP : 1;
    for (int s = 0; s < nruns; ++s) {
        const int e0 = w_off[w * (nruns + 1) + s], e1 = w_off[w * (nruns + 1) + s + 1];
        float a0[4] = {}, a1[4] = {}, a2[4] = {}, a3[4] = {};
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            if constexpr (kWsStoCap) if (W.sto_cap) {
                float r2c = vx * vx + vy * vy + vz * vz, cr;
                const int sj_c = (SP > 0) ? s : (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j]);
                ws_sto_cap_fwd(zt, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cr);
            }
            float ir, ux, uy, uz, phi[4], dphi_u[4];
            float phi_c0[4];
            float r2_p = 0.0f;
            if (W.l1_pair_rtab) {
                r2_p = vx * vx + vy * vy + vz * vz;
                if (r2_p >= W.rc1 * W.rc1) continue;
                if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                else              { ir = rsqrtf(r2_p + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                if constexpr (SP > 0) ws_eval_l1_rtab4<false, R2>(r2_p, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi, dphi_u);
                if constexpr (C0 == 1) ws_eval_l1_rtab4<false, R2>(r2_p, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi_c0, dphi_u);
            } else {
                if (!ws_edge_geo<4, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi_u)) continue;
                if constexpr (C0 == 1) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n];
                }
            }
            const float y1 = S3 * ux, y2 = S3 * uy, y3 = S3 * uz;
            if constexpr (SP > 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
                const float2 y1v = make_float2(y1, y1), y2v = make_float2(y2, y2), y3v = make_float2(y3, y3);
                float2 t0 = __fadd2_rn(make_float2(a0[0], a0[1]), p01), t1 = __fadd2_rn(make_float2(a0[2], a0[3]), p23);
                a0[0]=t0.x; a0[1]=t0.y; a0[2]=t1.x; a0[3]=t1.y;
                t0 = __ffma2_rn(y1v, p01, make_float2(a1[0], a1[1])); t1 = __ffma2_rn(y1v, p23, make_float2(a1[2], a1[3]));
                a1[0]=t0.x; a1[1]=t0.y; a1[2]=t1.x; a1[3]=t1.y;
                t0 = __ffma2_rn(y2v, p01, make_float2(a2[0], a2[1])); t1 = __ffma2_rn(y2v, p23, make_float2(a2[2], a2[3]));
                a2[0]=t0.x; a2[1]=t0.y; a2[2]=t1.x; a2[3]=t1.y;
                t0 = __ffma2_rn(y3v, p01, make_float2(a3[0], a3[1])); t1 = __ffma2_rn(y3v, p23, make_float2(a3[2], a3[3]));
                a3[0]=t0.x; a3[1]=t0.y; a3[2]=t1.x; a3[3]=t1.y;
#else
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    a0[n] += phi[n];
                    a1[n] = fmaf(y1, phi[n], a1[n]);
                    a2[n] = fmaf(y2, phi[n], a2[n]);
                    a3[n] = fmaf(y3, phi[n], a3[n]);
                }
#endif
            }
            if constexpr (C0 == 1) {
                float qc;
                if constexpr (HAS_DIR) {
                    const float4 sp = __ldg(sp0_in + j);
                    qc = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                } else if constexpr (HAS_L0V) {
                    const float4 spj = __ldg(sp0_in + j);
                    qc = spj.w;
                    const float Vx = spj.x, Vy = spj.y, Vz = spj.z;
                    const float uV = ux * Vx + uy * Vy + uz * Vz;
                    const float sVx = S3 * Vx, sVy = S3 * Vy, sVz = S3 * Vz;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float pn = phi_c0[n];
                        sGv[wid][0][n][lane] = fmaf(uV,  pn, sGv[wid][0][n][lane]);
                        sGv[wid][1][n][lane] = fmaf(sVx, pn, sGv[wid][1][n][lane]);
                        sGv[wid][2][n][lane] = fmaf(sVy, pn, sGv[wid][2][n][lane]);
                        sGv[wid][3][n][lane] = fmaf(sVz, pn, sGv[wid][3][n][lane]);
                    }
                } else {
                    qc = __ldg(s0_in + j);
                }
                if (W.l0quad) {
                    float qv[5];
                    if constexpr (DG_MODE == 0) {
                        const float* qp = W.sq0_f + (size_t)j * 5;
                        qv[0]=qp[0]; qv[1]=qp[1]; qv[2]=qp[2]; qv[3]=qp[3]; qv[4]=qp[4];
                    } else {
                        const uint4 qu = __ldg(W.sq0_16 + j);
                        float qd;
                        unp_h2(qu.x, qv[0], qv[1]); unp_h2(qu.y, qv[2], qv[3]); unp_h2(qu.z, qv[4], qd);
                    }
                    float s2[5]; ws_eval_s2(ux, uy, uz, s2);
                    qc = fmaf(qv[0], s2[0], fmaf(qv[1], s2[1], fmaf(qv[2], s2[2], fmaf(qv[3], s2[3], fmaf(qv[4], s2[4], qc)))));
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                const float2 qcv = make_float2(qc, qc);
                const float2 qp01 = __fmul2_rn(qcv, make_float2(phi_c0[0], phi_c0[1]));
                const float2 qp23 = __fmul2_rn(qcv, make_float2(phi_c0[2], phi_c0[3]));
                const float2 y1v = make_float2(y1, y1), y2v = make_float2(y2, y2), y3v = make_float2(y3, y3);
                float2 t0 = __fadd2_rn(make_float2(b0[0], b0[1]), qp01), t1 = __fadd2_rn(make_float2(b0[2], b0[3]), qp23);
                b0[0]=t0.x; b0[1]=t0.y; b0[2]=t1.x; b0[3]=t1.y;
                t0 = __ffma2_rn(y1v, qp01, make_float2(b1[0], b1[1])); t1 = __ffma2_rn(y1v, qp23, make_float2(b1[2], b1[3]));
                b1[0]=t0.x; b1[1]=t0.y; b1[2]=t1.x; b1[3]=t1.y;
                t0 = __ffma2_rn(y2v, qp01, make_float2(b2[0], b2[1])); t1 = __ffma2_rn(y2v, qp23, make_float2(b2[2], b2[3]));
                b2[0]=t0.x; b2[1]=t0.y; b2[2]=t1.x; b2[3]=t1.y;
                t0 = __ffma2_rn(y3v, qp01, make_float2(b3[0], b3[1])); t1 = __ffma2_rn(y3v, qp23, make_float2(b3[2], b3[3]));
                b3[0]=t0.x; b3[1]=t0.y; b3[2]=t1.x; b3[3]=t1.y;
#else
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float qp = qc * phi_c0[n];
                    b0[n] += qp; b1[n] = fmaf(y1, qp, b1[n]); b2[n] = fmaf(y2, qp, b2[n]); b3[n] = fmaf(y3, qp, b3[n]);
                }
#endif
            } else if constexpr (C0 == 4) {
                float qs[4];
                if constexpr (HAS_DIR) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4 sp = __ldg(sp0_in + (size_t)j * 4 + c);
                        qs[c] = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                    }
                } else {
                    const float4 q = __ldg(reinterpret_cast<const float4*>(s0_in + (size_t)j * 4));
                    qs[0] = q.x; qs[1] = q.y; qs[2] = q.z; qs[3] = q.w;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (W.l1_pair_rtab) ws_eval_l1_rtab4<false, R2>(r2_p, ir, W.l1rtab_f + ((size_t)zt * W.Fc + c) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi, dphi_u);
                    const float qc = qs[c];
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float qp = qc * phi[n];
                        sG[wid][(SP + c) * 4 + 0][n][lane] += qp;
                        sG[wid][(SP + c) * 4 + 1][n][lane] = fmaf(y1, qp, sG[wid][(SP + c) * 4 + 1][n][lane]);
                        sG[wid][(SP + c) * 4 + 2][n][lane] = fmaf(y2, qp, sG[wid][(SP + c) * 4 + 2][n][lane]);
                        sG[wid][(SP + c) * 4 + 3][n][lane] = fmaf(y3, qp, sG[wid][(SP + c) * 4 + 3][n][lane]);
                    }
                }
            }
        }
        if constexpr (SP > 0) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                sG[wid][s * 4 + 0][n][lane] = a0[n]; sG[wid][s * 4 + 1][n][lane] = a1[n];
                sG[wid][s * 4 + 2][n][lane] = a2[n]; sG[wid][s * 4 + 3][n][lane] = a3[n];
            }
        }
    }

    // 2. Dense invariants: l=0 -> feat[0..C-1]; l=1 -> P, Q -> feat[C..C+K2-1], plus vs, vr (if TWO_L)
    float feat[DIN] = {};
    for (int fc = 0; fc < SG_FC; ++fc)
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float g = sG[wid][fc * 4 + 0][n][lane];
            const int row = fc * 4 + n;
#pragma unroll
            for (int c = 0; c < C; ++c) feat[c] = fmaf(g, sC0[row * C + c], feat[c]);
        }
    if constexpr (C0 == 1) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float g = b0[n];
            const int row = SP * 4 + n;
#pragma unroll
            for (int c = 0; c < C; ++c) feat[c] = fmaf(g, sC0[row * C + c], feat[c]);
        }
        if constexpr (!HAS_DIR) {
            if constexpr (HAS_L0V) {
                const float* cv0 = W.C1v_0 + (size_t)zt * 4 * C;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float g = sGv[wid][0][n][lane];
#pragma unroll
                    for (int c = 0; c < C; ++c) feat[c] = fmaf(g, __ldg(cv0 + n * C + c), feat[c]);
                }
            } else if (W.l0vec) {
                const int n_ch = (!TWO_L && B2P_CM == 0) ? ((int)W.l0vec_n + (int)W.l0s2_n) : 1;
                for (int ch = 0; ch < n_ch; ++ch) {
                    const float4 gv0 = __ldg(W.Gvx + (size_t)ch * 4 * Np + i);
                    const float gva[4] = {gv0.x, gv0.y, gv0.z, gv0.w};
                    const float* cv0 = W.C1v_0 + ((size_t)ch * W.S + zt) * 4 * C;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float g = gva[n];
#pragma unroll
                        for (int c = 0; c < C; ++c) feat[c] = fmaf(g, __ldg(cv0 + n * C + c), feat[c]);
                    }
                }
            }
        }
    }

    uint32_t vs0 = 0u, vs1 = 0u, vs2 = 0u, vr0 = 0u, vr1 = 0u, vr2 = 0u;
    float P_save[NEED_SAVE ? 1 : 3][K2], Q_save[NEED_SAVE ? 1 : 3][L1_GRAM ? 1 : K2];
#pragma unroll 1
    for (int m = 0; m < 3; ++m) {
        float P[K2] = {}, Q[L1_GRAM ? 1 : K2] = {};
        float vsm0 = 0.0f, vsm1 = 0.0f, vrm0 = 0.0f, vrm1 = 0.0f, vrm2 = 0.0f, vrm3 = 0.0f;
        for (int fc = 0; fc < SG_FC; ++fc)
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float g = sG[wid][fc * 4 + 1 + m][n][lane];
                const int row = fc * 4 + n;
#pragma unroll
                for (int c = 0; c < K2; ++c) {
                    if constexpr (L1_GRAM) {
                        P[c] = fmaf(g, sC1[row * K2 + c], P[c]);
                    } else {
                        P[c] = fmaf(g, sC1[row * 2 * K2 + c], P[c]);
                        Q[c] = fmaf(g, sC1[row * 2 * K2 + K2 + c], Q[c]);
                    }
                }
                if constexpr (TWO_L) {
                    vsm0 = fmaf(g, sC1V[row * 4 + 0], vsm0);
                    vsm1 = fmaf(g, sC1V[row * 4 + 1], vsm1);
                    vrm0 = fmaf(g, sC1V[row * 4 + 2], vrm0);
                    vrm1 = fmaf(g, sC1V[row * 4 + 3], vrm1);
                    if (W.C1Vr2) {
                        const float* c2p = W.C1Vr2 + ((size_t)zt * SNc + row) * 2;
                        vrm2 = fmaf(g, __ldg(c2p + 0), vrm2);
                        vrm3 = fmaf(g, __ldg(c2p + 1), vrm3);
                    }
                }
            }
        if constexpr (C0 == 1) {
            float bm[4];
            if (m == 0)      { bm[0]=b1[0]; bm[1]=b1[1]; bm[2]=b1[2]; bm[3]=b1[3]; }
            else if (m == 1) { bm[0]=b2[0]; bm[1]=b2[1]; bm[2]=b2[2]; bm[3]=b2[3]; }
            else             { bm[0]=b3[0]; bm[1]=b3[1]; bm[2]=b3[2]; bm[3]=b3[3]; }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float g = bm[n];
                const int row = SP * 4 + n;
#pragma unroll
                for (int c = 0; c < K2; ++c) {
                    if constexpr (L1_GRAM) {
                        P[c] = fmaf(g, sC1[row * K2 + c], P[c]);
                    } else {
                        P[c] = fmaf(g, sC1[row * 2 * K2 + c], P[c]);
                        Q[c] = fmaf(g, sC1[row * 2 * K2 + K2 + c], Q[c]);
                    }
                }
                if constexpr (TWO_L) {
                    vsm0 = fmaf(g, sC1V[row * 4 + 0], vsm0);
                    vsm1 = fmaf(g, sC1V[row * 4 + 1], vsm1);
                    vrm0 = fmaf(g, sC1V[row * 4 + 2], vrm0);
                    vrm1 = fmaf(g, sC1V[row * 4 + 3], vrm1);
                    if (W.C1Vr2) {
                        const float* c2p = W.C1Vr2 + ((size_t)zt * SNc + row) * 2;
                        vrm2 = fmaf(g, __ldg(c2p + 0), vrm2);
                        vrm3 = fmaf(g, __ldg(c2p + 1), vrm3);
                    }
                }
            }
            if constexpr (!HAS_DIR) {
                if constexpr (HAS_L0V) {
                    const float* cv1 = W.C1vF_1 + (size_t)zt * 4 * K2C;
                    const float* cvv = TWO_L ? (W.C1vV + (size_t)zt * 4 * 4) : nullptr;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float g = sGv[wid][1 + m][n][lane];
#pragma unroll
                        for (int c = 0; c < K2; ++c) {
                            if constexpr (L1_GRAM) {
                                P[c] = fmaf(g, __ldg(cv1 + n * K2C + c), P[c]);
                            } else {
                                P[c] = fmaf(g, __ldg(cv1 + n * K2C + c), P[c]);
                                Q[c] = fmaf(g, __ldg(cv1 + n * K2C + K2 + c), Q[c]);
                            }
                        }
                        if constexpr (TWO_L) {
                            vsm0 = fmaf(g, __ldg(cvv + n * 4 + 0), vsm0);
                            vsm1 = fmaf(g, __ldg(cvv + n * 4 + 1), vsm1);
                            vrm0 = fmaf(g, __ldg(cvv + n * 4 + 2), vrm0);
                            vrm1 = fmaf(g, __ldg(cvv + n * 4 + 3), vrm1);
                        }
                    }
                } else if (W.l0vec) {
                    const int n_ch = (!TWO_L && B2P_CM == 0) ? ((int)W.l0vec_n + (int)W.l0s2_n) : 1;
                    for (int ch = 0; ch < n_ch; ++ch) {
                        const float4 gvm = __ldg(W.Gvx + (size_t)(ch * 4 + 1 + m) * Np + i);
                        const float gva[4] = {gvm.x, gvm.y, gvm.z, gvm.w};
                        const float* cv1 = W.C1vF_1 + ((size_t)ch * W.S + zt) * 4 * K2C;
                        const float* cvv = (TWO_L && ch == 0) ? (W.C1vV + (size_t)zt * 4 * 4) : nullptr;
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float g = gva[n];
#pragma unroll
                            for (int c = 0; c < K2; ++c) {
                                if constexpr (L1_GRAM) {
                                    P[c] = fmaf(g, __ldg(cv1 + n * K2C + c), P[c]);
                                } else {
                                    P[c] = fmaf(g, __ldg(cv1 + n * K2C + c), P[c]);
                                    Q[c] = fmaf(g, __ldg(cv1 + n * K2C + K2 + c), Q[c]);
                                }
                            }
                            if constexpr (TWO_L) {
                                if (cvv) {
                                    vsm0 = fmaf(g, __ldg(cvv + n * 4 + 0), vsm0);
                                    vsm1 = fmaf(g, __ldg(cvv + n * 4 + 1), vsm1);
                                    vrm0 = fmaf(g, __ldg(cvv + n * 4 + 2), vrm0);
                                    vrm1 = fmaf(g, __ldg(cvv + n * 4 + 3), vrm1);
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (L1_GRAM) {
            int gidx = 0;
#pragma unroll
            for (int a = 0; a < K2; ++a) {
#pragma unroll
                for (int b = a; b < K2; ++b) {
                    feat[C + gidx] = fmaf(P[a], P[b], feat[C + gidx]);
                    ++gidx;
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < K2; ++c) feat[C + c] = fmaf(P[c], Q[c], feat[C + c]);
        }
        if constexpr (NEED_SAVE) {
            if constexpr (L1_GRAM) {
                if constexpr (K2 == 8) {
                    PQ16[(size_t)m * Np + i] = make_uint4(pk_h2(P[0],P[1]), pk_h2(P[2],P[3]), pk_h2(P[4],P[5]), pk_h2(P[6],P[7]));
                } else if constexpr (K2 == 6) {
                    PQ16[(size_t)m * Np + i] = make_uint4(pk_h2(P[0],P[1]), pk_h2(P[2],P[3]), pk_h2(P[4],P[5]), 0u);
                } else {
                    PQ16[(size_t)m * Np + i] = make_uint4(pk_h2(P[0],P[1]), pk_h2(P[2],P[3]), 0u, 0u);
                }
            } else if constexpr (K2 == 8) {
                PQ16[(size_t)(2 * m + 0) * Np + i] = make_uint4(pk_h2(P[0],P[1]), pk_h2(P[2],P[3]), pk_h2(P[4],P[5]), pk_h2(P[6],P[7]));
                PQ16[(size_t)(2 * m + 1) * Np + i] = make_uint4(pk_h2(Q[0],Q[1]), pk_h2(Q[2],Q[3]), pk_h2(Q[4],Q[5]), pk_h2(Q[6],Q[7]));
            } else {
                PQ16[(size_t)m * Np + i] = make_uint4(pk_h2(P[0],P[1]), pk_h2(P[2],P[3]), pk_h2(Q[0],Q[1]), pk_h2(Q[2],Q[3]));
            }
            if constexpr (TWO_L) {
                const uint32_t ps = pk_h2(vsm0, vsm1), pr = pk_h2(vrm0, vrm1);
                if (W.C1Vr2) reinterpret_cast<uint32_t&>(sG[wid][0][m][lane]) = pk_h2(vrm2, vrm3);
                if (m == 0)      { vs0 = ps; vr0 = pr; }
                else if (m == 1) { vs1 = ps; vr1 = pr; }
                else             { vs2 = ps; vr2 = pr; }
                if (W.l1_eqgate) {
                    float ev0 = 0.0f, ev1 = 0.0f, ev2 = 0.0f, ev3 = 0.0f;
                    for (int fc = 0; fc < SG_FC; ++fc) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float g = sG[wid][fc * 4 + 1 + m][n][lane];
                            const float4 cev = __ldg(reinterpret_cast<const float4*>(W.C1Ev + ((size_t)zt * SNc + fc * 4 + n) * 4));
                            ev0 = fmaf(g, cev.x, ev0); ev1 = fmaf(g, cev.y, ev1);
                            ev2 = fmaf(g, cev.z, ev2); ev3 = fmaf(g, cev.w, ev3);
                        }
                    }
                    if constexpr (C0 == 1) {
                        float bm[4];
                        if (m == 0)      { bm[0]=b1[0]; bm[1]=b1[1]; bm[2]=b1[2]; bm[3]=b1[3]; }
                        else if (m == 1) { bm[0]=b2[0]; bm[1]=b2[1]; bm[2]=b2[2]; bm[3]=b2[3]; }
                        else             { bm[0]=b3[0]; bm[1]=b3[1]; bm[2]=b3[2]; bm[3]=b3[3]; }
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float g = bm[n];
                            const float4 cev = __ldg(reinterpret_cast<const float4*>(W.C1Ev + ((size_t)zt * SNc + SP * 4 + n) * 4));
                            ev0 = fmaf(g, cev.x, ev0); ev1 = fmaf(g, cev.y, ev1);
                            ev2 = fmaf(g, cev.z, ev2); ev3 = fmaf(g, cev.w, ev3);
                        }
                    }
                    W.eq_ev16[(size_t)m * Np + i] = make_uint2(pk_h2(ev0, ev1), pk_h2(ev2, ev3));
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < K2; ++c) { P_save[m][c] = P[c]; if constexpr (!L1_GRAM) Q_save[m][c] = Q[c]; }
        }
    }

    // 3. MLP1 forward (+ if !NEED_SAVE: fused MLP1 bwd -> dG + optional fused Eg!)
    if constexpr (NEED_SAVE) {
        if constexpr (TWO_L) {
            Vr16[i] = make_uint4(vr0, vr1, vr2, 0u);
            if (W.C1Vr2) Vr16[(size_t)Np + i] = make_uint4(
                reinterpret_cast<uint32_t&>(sG[wid][0][0][lane]),
                reinterpret_cast<uint32_t&>(sG[wid][0][1][lane]),
                reinterpret_cast<uint32_t&>(sG[wid][0][2][lane]), 0u);
        }
        float xm[WX_M], e1 = 0.0f;
#pragma unroll
        for (int cc = 0; cc < WX_M; ++cc) xm[cc] = sBx[cc];
#pragma unroll 1
        for (int hb = 0; hb < HB; ++hb) {
            float a8[8], sd8[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int h = hb * 8 + q;
                float z = sAl[h];
#pragma unroll
                for (int d = 0; d < DIN; ++d) z = fmaf(feat[d], sW1[d * H + h], z);
                const float sg = 1.0f / (1.0f + __expf(-z)), a = z * sg;
                a8[q] = a; sd8[q] = sg + a * (1.0f - sg);
                e1 = fmaf(sU1[h], a, e1);
#pragma unroll
                for (int cc = 0; cc < WX_M; ++cc) xm[cc] = fmaf(a, sWx[cc * H + h], xm[cc]);
            }
            if constexpr (TWO_L) Hh16[(size_t)hb * Np + i] = make_uint4(pk_h2(a8[0],a8[1]), pk_h2(a8[2],a8[3]), pk_h2(a8[4],a8[5]), pk_h2(a8[6],a8[7]));
            Sd16[(size_t)hb * Np + i] = make_uint4(pk_h2(sd8[0],sd8[1]), pk_h2(sd8[2],sd8[3]), pk_h2(sd8[4],sd8[5]), pk_h2(sd8[6],sd8[7]));
        }
        Eml[i] = W.scale * e1;
        if constexpr (TWO_L) {
            if (!W.b2r && W.b2v_tl && W.Cv == 1) {
                const uint32_t vxy = (vs0 & 0xffffu) | ((vs1 & 0xffffu) << 16);
                send_q[i] = make_uint4(pk_h2(xm[0], xm[1]), pk_h2(xm[2], xm[3]), vxy, vs2);
            } else if (W.b2r && W.Cq == 1) {
                const uint32_t sqy = (W.Cm == 2 && W.Cv >= 1) ? vs2 : pk_h2(xm[2], xm[3]);
                send_q[(size_t)2 * i + 0] = make_uint4(pk_h2(xm[0], xm[1]), sqy, vs0, vs1);
                send_q[(size_t)2 * i + 1] = make_uint4(0u, 0u, 0u, vs2);
            } else {
                const uint32_t sqy = (W.b2r && W.Cm == 2 && W.Cv >= 1) ? vs2 : pk_h2(xm[2], xm[3]);
                send_q[i]  = make_uint4(pk_h2(xm[0], xm[1]), sqy, vs0, vs1);
                send_vz[i] = vs2;
            }
        } else {
#pragma unroll
            for (int cc = 0; cc < B2P_CM; ++cc) xm_out[(size_t)i * B2P_CM + cc] = xm[cc];
        }
    } else {
        const float swi = __ldg(sw_in + i);
        const float sw = swi * W.scale;
        float e1 = 0.0f, df[DIN] = {};
#pragma unroll 1
        for (int h = 0; h < H; ++h) {
            float z = sAl[h];
#pragma unroll
            for (int d = 0; d < DIN; ++d) z = fmaf(feat[d], sW1[d * H + h], z);
            const float sg = 1.0f / (1.0f + __expf(-z)), a = z * sg;
            e1 = fmaf(sU1[h], a, e1);
            const float dz = sw * sU1[h] * (sg + a * (1.0f - sg));
#pragma unroll
            for (int d = 0; d < DIN; ++d) df[d] = fmaf(dz, sW1[d * H + h], df[d]);
        }
        const float eml = W.scale * e1;
        if (Eg_out) e_atom = swi * eml + __ldg(bez_in + i) + sE0z;
        else        Eml[i] = eml;
        // Write dG[fc][4][4]
        for (int fc = 0; fc < FC; ++fc) {
            float dg[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int row = fc * 4 + n;
                float v0 = 0.0f;
#pragma unroll
                for (int c = 0; c < C; ++c) v0 = fmaf(df[c], sC0[row * C + c], v0);
                dg[0][n] = v0;
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    float vm = 0.0f;
                    if constexpr (L1_GRAM) {
                        float dP_g[K2] = {};
                        int gidx = 0;
#pragma unroll
                        for (int a = 0; a < K2; ++a)
#pragma unroll
                            for (int b = a; b < K2; ++b, ++gidx) {
                                dP_g[a] = fmaf(df[C + gidx], P_save[m][b], dP_g[a]);
                                dP_g[b] = fmaf(df[C + gidx], P_save[m][a], dP_g[b]);
                            }
#pragma unroll
                        for (int c = 0; c < K2; ++c) vm = fmaf(dP_g[c], sC1[row * K2 + c], vm);
                    } else {
#pragma unroll
                        for (int c = 0; c < K2; ++c)
                            vm = fmaf(df[C + c] * Q_save[m][c], sC1[row * 2 * K2 + c],
                                      fmaf(df[C + c] * P_save[m][c], sC1[row * 2 * K2 + K2 + c], vm));
                    }
                    dg[1 + m][n] = vm;
                }
            }
            auto store_dg = [&](size_t idx, float4* f32p, uint4* u16p) {
                if constexpr (DG_MODE == 0) {
                    f32p[idx * 4 + 0] = make_float4(dg[0][0], dg[0][1], dg[0][2], dg[0][3]);
                    f32p[idx * 4 + 1] = make_float4(dg[1][0], dg[1][1], dg[1][2], dg[1][3]);
                    f32p[idx * 4 + 2] = make_float4(dg[2][0], dg[2][1], dg[2][2], dg[2][3]);
                    f32p[idx * 4 + 3] = make_float4(dg[3][0], dg[3][1], dg[3][2], dg[3][3]);
                } else if constexpr (DG_MODE == 1) {
                    u16p[idx * 2 + 0] = make_uint4(pk_h2(dg[0][0],dg[0][1]), pk_h2(dg[0][2],dg[0][3]),
                                                   pk_h2(dg[1][0],dg[1][1]), pk_h2(dg[1][2],dg[1][3]));
                    u16p[idx * 2 + 1] = make_uint4(pk_h2(dg[2][0],dg[2][1]), pk_h2(dg[2][2],dg[2][3]),
                                                   pk_h2(dg[3][0],dg[3][1]), pk_h2(dg[3][2],dg[3][3]));
                } else {
                    u16p[idx * 2 + 0] = make_uint4(pk_bf2(dg[0][0],dg[0][1]), pk_bf2(dg[0][2],dg[0][3]),
                                                   pk_bf2(dg[1][0],dg[1][1]), pk_bf2(dg[1][2],dg[1][3]));
                    u16p[idx * 2 + 1] = make_uint4(pk_bf2(dg[2][0],dg[2][1]), pk_bf2(dg[2][2],dg[2][3]),
                                                   pk_bf2(dg[3][0],dg[3][1]), pk_bf2(dg[3][2],dg[3][3]));
                }
            };
            if (fc < SP) store_dg((size_t)fc * Np + i, dG_sp_f32, dG_sp_16);
            else         store_dg((size_t)i * C0 + (fc - SP), dG_c0_f32, dG_c0_16);
        }
        if constexpr (C0 == 1 && !HAS_DIR) {
            if (W.l0vec) {
                const int n_ch = (int)W.l0vec_n + (int)W.l0s2_n;
                for (int ch = 0; ch < n_ch; ++ch) {
                    float dgv[4][4];
                    const float* cv0 = W.C1v_0 + ((size_t)ch * W.S + zt) * 4 * C;
                    const float* cv1 = W.C1vF_1 + ((size_t)ch * W.S + zt) * 4 * K2C;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        float v0 = 0.0f;
#pragma unroll
                        for (int c = 0; c < C; ++c) v0 = fmaf(df[c], __ldg(cv0 + n * C + c), v0);
                        dgv[0][n] = v0;
#pragma unroll
                        for (int m = 0; m < 3; ++m) {
                            float vm = 0.0f;
                            if constexpr (L1_GRAM) {
                                float dP_g[K2] = {};
                                int gidx = 0;
#pragma unroll
                                for (int a = 0; a < K2; ++a)
#pragma unroll
                                    for (int b = a; b < K2; ++b, ++gidx) {
                                        dP_g[a] = fmaf(df[C + gidx], P_save[m][b], dP_g[a]);
                                        dP_g[b] = fmaf(df[C + gidx], P_save[m][a], dP_g[b]);
                                    }
#pragma unroll
                                for (int c = 0; c < K2; ++c) vm = fmaf(dP_g[c], __ldg(cv1 + n * K2C + c), vm);
                            } else {
#pragma unroll
                                for (int c = 0; c < K2; ++c)
                                    vm = fmaf(df[C + c] * Q_save[m][c], __ldg(cv1 + n * K2C + c),
                                              fmaf(df[C + c] * P_save[m][c], __ldg(cv1 + n * K2C + K2 + c), vm));
                            }
                            dgv[1 + m][n] = vm;
                        }
                    }
                    if constexpr (DG_MODE == 0) {
                        float4* out_f = W.dGvx_f + (size_t)ch * 4 * Np;
#pragma unroll
                        for (int s = 0; s < 4; ++s)
                            out_f[(size_t)i * 4 + s] = make_float4(dgv[s][0], dgv[s][1], dgv[s][2], dgv[s][3]);
                    } else {
                        uint4* out_16 = W.dGvx_16 + (size_t)ch * 2 * Np;
                        out_16[(size_t)i * 2 + 0] = make_uint4(pk_h2(dgv[0][0], dgv[0][1]), pk_h2(dgv[0][2], dgv[0][3]),
                                                               pk_h2(dgv[1][0], dgv[1][1]), pk_h2(dgv[1][2], dgv[1][3]));
                        out_16[(size_t)i * 2 + 1] = make_uint4(pk_h2(dgv[2][0], dgv[2][1]), pk_h2(dgv[2][2], dgv[2][3]),
                                                               pk_h2(dgv[3][0], dgv[3][1]), pk_h2(dgv[3][2], dgv[3][3]));
                    }
                }
            }
        }
    }
    } // if (active)
    if constexpr (!NEED_SAVE) {
        if (Eg_out) {
            float e_lane = active ? e_atom : 0.0f;
            for (int off = 16; off > 0; off >>= 1) e_lane += __shfl_down_sync(0xffffffffu, e_lane, off);
            __shared__ float sEg[4];
            if (lane == 0) sEg[wid] = e_lane;
            __syncthreads();
            if (tid == 0) atomicAdd(Eg_out, sEg[0] + sEg[1] + sEg[2] + sEg[3]);
        }
    }
}

// =========================================================================
// KERNEL 2: Warp-Striped A3 Forward + MLP2 Fwd/Bwd + Optional Fused Eg Reduce
// V2: sW[24] in smem (<= 64 regs, 2x occupancy), 20 B send, 36 B dM, 0 spills!
// =========================================================================
WS_DEV void ws_store_send(
    const WsWeights& W, int i, uint32_t xm01, uint32_t xm23,
    uint32_t vs0, uint32_t vs1, uint32_t vs2,
    uint4* __restrict__ send_q, uint32_t* __restrict__ send_vz) {
    if (!W.b2r && W.b2v_tl && W.Cv == 1) {
        const uint32_t vxy = (vs0 & 0xffffu) | ((vs1 & 0xffffu) << 16);
        send_q[i] = make_uint4(xm01, xm23, vxy, vs2);
    } else if (W.b2r && W.Cq == 1) {
        const uint32_t sqy = (W.Cm == 2 && W.Cv >= 1) ? vs2 : xm23;
        send_q[(size_t)2 * i + 0] = make_uint4(xm01, sqy, vs0, vs1);
    } else {
        const uint32_t sqy = (W.b2r && W.Cm == 2 && W.Cv >= 1) ? vs2 : xm23;
        send_q[i]  = make_uint4(xm01, sqy, vs0, vs1);
        send_vz[i] = vs2;
    }
}

// =========================================================================
// V29 WAVE 11 (--l1-eqgate 1): Nonlinear Hh-Gated & CG-Coupled Equivariant Messages
// Standalone ultra-lightweight per-atom forward & backward kernels (ZERO L1 reg pressure!).
// Supports L=1 (incl. genQ: l=1 x l=1 -> l=2!) and L=2, B2-V and B2-R, Cv<=2, Crv<=4, Cq<=1, Crq<=3.
// =========================================================================
template <int H, bool L2>
__global__ void __launch_bounds__(64, 6) k_ws_eqgate_fwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const uint4* __restrict__ Hh16, WsWeights W,
    uint4* __restrict__ send_q, uint32_t* __restrict__ send_vz, uint4* __restrict__ Vr16) {
    constexpr int HK = H / 16;
    constexpr int gv = L2 ? 5 : 4;
    constexpr int Mq = L2 ? 2 : 0;
    constexpr int gq = Mq + 2;
    constexpr int MAX_NG = L2 ? 48 : 32;
    __shared__ uint32_t sW[MAX_NG][H / 2];
    __shared__ float sBeqg[MAX_NG];
    __shared__ float sG[2][32][MAX_NG + 1];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g_ln = lane >> 2, t_ln = lane & 3;
    const int zt = blk_z[blockIdx.x >> 1];
    const int Ng = W.eq_Ng;
    for (int k = tid; k < MAX_NG * (H / 2); k += 64) {
        const int r = k / (H / 2), c2 = k - r * (H / 2);
        sW[r][c2] = (r < Ng) ? pk_h2(W.Weqg[r * H + 2 * c2], W.Weqg[r * H + 2 * c2 + 1]) : 0u;
    }
    for (int k = tid; k < MAX_NG; k += 64) sBeqg[k] = (k < Ng) ? W.beqg[(size_t)zt * Ng + k] : 0.0f;
    __syncthreads();

    // Phase 1: Tensor-Core GEMM G[32, Ng] = Hh16[32, H] @ Weqg^T[H, Ng] + beqg (2 x m16n8k16 per warp!)
    const int w_base = blockIdx.x * 64 + wid * 32;
    const int nt_max = (Ng + 7) >> 3;
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int a0 = w_base + mh * 16 + g_ln;
        const int a8 = a0 + 8;
        const bool ok0 = (a0 < Np);
        const bool ok8 = (a8 < Np);
        uint32_t A_reg[HK][4];
#pragma unroll
        for (int kt = 0; kt < HK; ++kt) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Hh16 + (size_t)(2 * kt + 0) * Np);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Hh16 + (size_t)(2 * kt + 1) * Np);
            A_reg[kt][0] = ok0 ? __ldg(p0 + (size_t)a0 * 4 + t_ln) : 0u;
            A_reg[kt][1] = ok8 ? __ldg(p0 + (size_t)a8 * 4 + t_ln) : 0u;
            A_reg[kt][2] = ok0 ? __ldg(p1 + (size_t)a0 * 4 + t_ln) : 0u;
            A_reg[kt][3] = ok8 ? __ldg(p1 + (size_t)a8 * 4 + t_ln) : 0u;
        }
#pragma unroll 1
        for (int nt = 0; nt < nt_max; ++nt) {
            const float b_0 = sBeqg[nt * 8 + 2 * t_ln];
            const float b_1 = sBeqg[nt * 8 + 2 * t_ln + 1];
            float d[4] = { b_0, b_1, b_0, b_1 };
#pragma unroll
            for (int kt = 0; kt < HK; ++kt) {
                const uint32_t b0 = sW[nt * 8 + g_ln][8 * kt + t_ln];
                const uint32_t b1 = sW[nt * 8 + g_ln][8 * kt + t_ln + 4];
                ws_mma(d, A_reg[kt], b0, b1);
            }
            sG[wid][mh * 16 + g_ln + 0][nt * 8 + 2 * t_ln + 0] = d[0];
            sG[wid][mh * 16 + g_ln + 0][nt * 8 + 2 * t_ln + 1] = d[1];
            sG[wid][mh * 16 + g_ln + 8][nt * 8 + 2 * t_ln + 0] = d[2];
            sG[wid][mh * 16 + g_ln + 8][nt * 8 + 2 * t_ln + 1] = d[3];
        }
    }
    __syncwarp();

    // Phase 2: 1 thread per atom applies gates from sG[wid][lane] (0 bank conflicts!)
    const int i = w_base + lane;
    if (i >= Np || orig_of[i] < 0) return;
    const float* sg_p = sG[wid][lane];
    auto sg = [&](int idx) -> float { return sg_p[idx]; };

    float ev[4][3];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const uint2 u = __ldg(W.eq_ev16 + (size_t)m * Np + i);
        unp_h2(u.x, ev[0][m], ev[1][m]);
        unp_h2(u.y, ev[2][m], ev[3][m]);
    }
    float eq[L2 ? 2 : 1][L2 ? 5 : 1];
    float mv[3] = {};
    if constexpr (L2) {
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            const uint32_t u = __ldg(W.eq_eq16 + (size_t)m * Np + i);
            unp_h2(u, eq[0][m], eq[1][m]);
        }
        ws_eval_half_M(eq[0], ev[0][0], ev[0][1], ev[0][2], mv);
    }

    const int Cv  = W.Cv;
    const int Crv = (W.two_l || W.b2r_vr) ? W.Crv : 0;
    const int Cq  = W.b2r ? W.Cq : 0;
    const int Crq = (W.b2r && W.b2r_use_qr) ? W.Crq : 0;
    const int Nv_out = Cv + Crv;
    const int Nq_out = Cq + Crq;

    float s01[5] = {}, s00[5] = {};
    if (Nq_out > 0) {
        ws_eval_s2_ab(ev[0][0], ev[0][1], ev[0][2], ev[1][0], ev[1][1], ev[1][2], s01);
        ws_eval_s2_ab(ev[0][0], ev[0][1], ev[0][2], ev[0][0], ev[0][1], ev[0][2], s00);
    }

    auto comp_v = [&](int ch_idx, float (&dv)[3]) {
        const int gb = ch_idx * gv;
        const float g0 = sg(gb + 0), g1 = sg(gb + 1), g2 = sg(gb + 2), g3 = sg(gb + 3);
        const float g4 = L2 ? sg(gb + 4) : 0.0f;
#pragma unroll
        for (int m = 0; m < 3; ++m)
            dv[m] = fmaf(g0, ev[0][m], fmaf(g1, ev[1][m], fmaf(g2, ev[2][m], fmaf(g3, ev[3][m], L2 ? (g4 * mv[m]) : 0.0f))));
    };
    auto comp_q = [&](int q_idx, float (&dq)[5]) {
        const int gb = Nv_out * gv + q_idx * gq;
        const float g0 = L2 ? sg(gb + 0) : 0.0f;
        const float g1 = L2 ? sg(gb + 1) : 0.0f;
        const float gs01 = sg(gb + Mq + 0);
        const float gs00 = sg(gb + Mq + 1);
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            float acc = fmaf(gs01, s01[m], gs00 * s00[m]);
            if constexpr (L2) acc = fmaf(g0, eq[0][m], fmaf(g1, eq[1][m], acc));
            dq[m] = acc;
        }
    };

    // 1. Update vs (and qs if Cq==1) in send_q / send_vz
    if (Cv > 0) {
        float dvs0[3], dvs1[3] = {};
        comp_v(0, dvs0);
        if (Cv == 2) comp_v(1, dvs1);
        if (!W.b2r && W.b2v_tl && Cv == 1) {
            uint4 sq = send_q[i];
            float vx, vy, vz, dum;
            unp_h2(sq.z, vx, vy); unp_h2(sq.w, vz, dum);
            sq.z = pk_h2(vx + dvs0[0], vy + dvs0[1]);
            sq.w = pk_h2(vz + dvs0[2], 0.0f);
            send_q[i] = sq;
        } else if (W.b2r && Cq == 1) {
            uint4 sq0 = send_q[(size_t)2 * i + 0];
            uint4 sq1 = send_q[(size_t)2 * i + 1];
            float vx0, vx1, vy0, vy1, vz0, vz1;
            unp_h2(sq0.z, vx0, vx1); unp_h2(sq0.w, vy0, vy1); unp_h2(sq1.w, vz0, vz1);
            vx0 += dvs0[0]; vy0 += dvs0[1]; vz0 += dvs0[2];
            if (Cv == 2) { vx1 += dvs1[0]; vy1 += dvs1[1]; vz1 += dvs1[2]; }
            const uint32_t vs2_u = pk_h2(vz0, vz1);
            sq0.z = pk_h2(vx0, vx1); sq0.w = pk_h2(vy0, vy1);
            if (W.Cm == 2 && Cv >= 1) sq0.y = vs2_u;
            send_q[(size_t)2 * i + 0] = sq0;
            float dq[5]; comp_q(0, dq);
            if constexpr (L2) {
                float q0, q1, q2, q3, q4, dum;
                unp_h2(sq1.x, q0, q1); unp_h2(sq1.y, q2, q3); unp_h2(sq1.z, q4, dum);
                dq[0] += q0; dq[1] += q1; dq[2] += q2; dq[3] += q3; dq[4] += q4;
            }
            send_q[(size_t)2 * i + 1] = make_uint4(pk_h2(dq[0], dq[1]), pk_h2(dq[2], dq[3]), pk_h2(dq[4], 0.0f), vs2_u);
        } else {
            uint4 sq = send_q[i];
            uint32_t svz = send_vz[i];
            float vx0, vx1, vy0, vy1, vz0, vz1;
            unp_h2(sq.z, vx0, vx1); unp_h2(sq.w, vy0, vy1); unp_h2(svz, vz0, vz1);
            vx0 += dvs0[0]; vy0 += dvs0[1]; vz0 += dvs0[2];
            if (Cv == 2) { vx1 += dvs1[0]; vy1 += dvs1[1]; vz1 += dvs1[2]; }
            const uint32_t vs2_u = pk_h2(vz0, vz1);
            sq.z = pk_h2(vx0, vx1); sq.w = pk_h2(vy0, vy1);
            if (W.b2r && W.Cm == 2 && Cv >= 1) sq.y = vs2_u;
            send_q[i] = sq;
            send_vz[i] = vs2_u;
        }
    }
    // 2. Update vr[0..Crv-1] in Vr16
    if (Crv > 0) {
        {
            uint4 vr = Vr16[i];
            float rx0, rx1, ry0, ry1, rz0, rz1;
            unp_h2(vr.x, rx0, rx1); unp_h2(vr.y, ry0, ry1); unp_h2(vr.z, rz0, rz1);
            float d0[3]; comp_v(Cv + 0, d0);
            rx0 += d0[0]; ry0 += d0[1]; rz0 += d0[2];
            if (Crv >= 2) {
                float d1[3]; comp_v(Cv + 1, d1);
                rx1 += d1[0]; ry1 += d1[1]; rz1 += d1[2];
            }
            Vr16[i] = make_uint4(pk_h2(rx0, rx1), pk_h2(ry0, ry1), pk_h2(rz0, rz1), 0u);
        }
        if (Crv > 2) {
            uint4 vr = Vr16[(size_t)Np + i];
            float rx2, rx3, ry2, ry3, rz2, rz3;
            unp_h2(vr.x, rx2, rx3); unp_h2(vr.y, ry2, ry3); unp_h2(vr.z, rz2, rz3);
            float d2[3]; comp_v(Cv + 2, d2);
            rx2 += d2[0]; ry2 += d2[1]; rz2 += d2[2];
            if (Crv >= 4) {
                float d3[3]; comp_v(Cv + 3, d3);
                rx3 += d3[0]; ry3 += d3[1]; rz3 += d3[2];
            }
            Vr16[(size_t)Np + i] = make_uint4(pk_h2(rx2, rx3), pk_h2(ry2, ry3), pk_h2(rz2, rz3), 0u);
        }
    }
    // 3. Update qr[0..Crq-1] in W.b2r_Qr
    for (int q = 0; q < Crq; ++q) {
        float dq[5]; comp_q(Cq + q, dq);
        if constexpr (L2) {
            const uint4 qr = W.b2r_Qr[(size_t)q * Np + i];
            float q0, q1, q2, q3, q4, dum;
            unp_h2(qr.x, q0, q1); unp_h2(qr.y, q2, q3); unp_h2(qr.z, q4, dum);
            dq[0] += q0; dq[1] += q1; dq[2] += q2; dq[3] += q3; dq[4] += q4;
        }
        W.b2r_Qr[(size_t)q * Np + i] = make_uint4(pk_h2(dq[0], dq[1]), pk_h2(dq[2], dq[3]), pk_h2(dq[4], 0.0f), 0u);
    }
}

template <int H, bool L2>
__global__ void __launch_bounds__(128, 4) k_ws_eqgate_bwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const uint4* __restrict__ Hh16,
    const uint4* __restrict__ dSend_q, const uint32_t* __restrict__ dSend_vz, const uint4* __restrict__ dVr16,
    WsWeights W, uint4* __restrict__ dHh16) {
    constexpr int HB = H / 8;
    constexpr int HK = H / 16;
    constexpr int gv = L2 ? 5 : 4;
    constexpr int Mq = L2 ? 2 : 0;
    constexpr int gq = Mq + 2;
    constexpr int MAX_NG = L2 ? 48 : 32;
    __shared__ uint32_t sW[MAX_NG][H / 2];
    __shared__ uint32_t sWT[H][MAX_NG / 2];
    __shared__ float sBeqg[MAX_NG];
    alignas(4) __shared__ uint16_t sG[4][32][MAX_NG + 2];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g_ln = lane >> 2, t_ln = lane & 3;
    const int zt = blk_z[blockIdx.x];
    const int Ng = W.eq_Ng;
    for (int k = tid; k < MAX_NG * (H / 2); k += 128) {
        const int r = k / (H / 2), c2 = k - r * (H / 2);
        sW[r][c2] = (r < Ng) ? pk_h2(W.Weqg[r * H + 2 * c2], W.Weqg[r * H + 2 * c2 + 1]) : 0u;
    }
    if (tid < MAX_NG) sBeqg[tid] = (tid < Ng) ? W.beqg[(size_t)zt * Ng + tid] : 0.0f;
    __syncthreads();
    // V32-3: pure-smem transpose sW -> sWT (0 uncoalesced global loads, 0 FP32 conversions!)
    for (int k = tid; k < H * (MAX_NG / 2); k += 128) {
        const int h = k / (MAX_NG / 2), r2 = k - h * (MAX_NG / 2);
        const uint32_t lo = reinterpret_cast<const uint16_t*>(sW[2 * r2 + 0])[h];
        const uint32_t hi = reinterpret_cast<const uint16_t*>(sW[2 * r2 + 1])[h];
        sWT[h][r2] = (hi << 16) | lo;
    }
    __syncthreads();

    // Phase 1: Tensor-Core forward gate recompute G[32, Ng] = Hh16 @ Weqg^T + beqg
    const int w_base = blockIdx.x * 128 + wid * 32;
    const int nt_max = (Ng + 7) >> 3;
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int a0 = w_base + mh * 16 + g_ln;
        const int a8 = a0 + 8;
        const bool ok0 = (a0 < Np);
        const bool ok8 = (a8 < Np);
        uint32_t A_reg[HK][4];
#pragma unroll
        for (int kt = 0; kt < HK; ++kt) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(Hh16 + (size_t)(2 * kt + 0) * Np);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(Hh16 + (size_t)(2 * kt + 1) * Np);
            A_reg[kt][0] = ok0 ? __ldg(p0 + (size_t)a0 * 4 + t_ln) : 0u;
            A_reg[kt][1] = ok8 ? __ldg(p0 + (size_t)a8 * 4 + t_ln) : 0u;
            A_reg[kt][2] = ok0 ? __ldg(p1 + (size_t)a0 * 4 + t_ln) : 0u;
            A_reg[kt][3] = ok8 ? __ldg(p1 + (size_t)a8 * 4 + t_ln) : 0u;
        }
#pragma unroll 1
        for (int nt = 0; nt < nt_max; ++nt) {
            const float b_0 = sBeqg[nt * 8 + 2 * t_ln];
            const float b_1 = sBeqg[nt * 8 + 2 * t_ln + 1];
            float d[4] = { b_0, b_1, b_0, b_1 };
#pragma unroll
            for (int kt = 0; kt < HK; ++kt) {
                const uint32_t b0 = sW[nt * 8 + g_ln][8 * kt + t_ln];
                const uint32_t b1 = sW[nt * 8 + g_ln][8 * kt + t_ln + 4];
                ws_mma(d, A_reg[kt], b0, b1);
            }
            *reinterpret_cast<uint32_t*>(&sG[wid][mh * 16 + g_ln + 0][nt * 8 + 2 * t_ln]) = pk_h2(d[0], d[1]);
            *reinterpret_cast<uint32_t*>(&sG[wid][mh * 16 + g_ln + 8][nt * 8 + 2 * t_ln]) = pk_h2(d[2], d[3]);
        }
    }
    __syncwarp();

    // Phase 2: 1 thread per atom computes evb/eqb and overwrites sG[wid][lane] in-place with FP16 gb[0..Ng-1]
    const int i = w_base + lane;
    const bool active = (i < Np && orig_of[i] >= 0);
    uint16_t* sg_h = sG[wid][lane];
    auto ld_sg = [&](int idx) -> float { return __half2float(*reinterpret_cast<const __half*>(&sg_h[idx])); };
    auto st_sg = [&](int idx, float v) { *reinterpret_cast<__half*>(&sg_h[idx]) = __float2half_rn(v); };
    if (active) {
        float ev[4][3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const uint2 u = __ldg(W.eq_ev16 + (size_t)m * Np + i);
            unp_h2(u.x, ev[0][m], ev[1][m]);
            unp_h2(u.y, ev[2][m], ev[3][m]);
        }
        float eq[L2 ? 2 : 1][L2 ? 5 : 1];
        float mv[3] = {};
        if constexpr (L2) {
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                const uint32_t u = __ldg(W.eq_eq16 + (size_t)m * Np + i);
                unp_h2(u, eq[0][m], eq[1][m]);
            }
            ws_eval_half_M(eq[0], ev[0][0], ev[0][1], ev[0][2], mv);
        }

        const int Cv  = W.Cv;
        const int Crv = (W.two_l || W.b2r_vr) ? W.Crv : 0;
        const int Cq  = W.b2r ? W.Cq : 0;
        const int Crq = (W.b2r && W.b2r_use_qr) ? W.Crq : 0;
        const int Nv_out = Cv + Crv;
        const int Nq_out = Cq + Crq;

        float evb[4][3] = {};
        float eqb[L2 ? 2 : 1][L2 ? 5 : 1] = {};
        float mvb[3] = {};

        if (Nv_out > 0) {
            const uint4 dsq = (Cv > 0) ? __ldg(dSend_q + i) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t dsvz = (Cv > 0) ? __ldg(dSend_vz + i) : 0u;
            const uint4 dvr0 = (Crv > 0) ? __ldg(dVr16 + i) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 dvr2 = (Crv > 2) ? __ldg(dVr16 + (size_t)Np + i) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
            for (int ch = 0; ch < Nv_out; ++ch) {
                float ux, uy, uz;
                if (ch < Cv) {
                    ux = h2_lane(dsq.z, ch); uy = h2_lane(dsq.w, ch); uz = h2_lane(dsvz, ch);
                } else {
                    const int rc = ch - Cv;
                    const uint4 dv = (rc < 2) ? dvr0 : dvr2;
                    const int ln_c = rc & 1;
                    ux = h2_lane(dv.x, ln_c); uy = h2_lane(dv.y, ln_c); uz = h2_lane(dv.z, ln_c);
                }
                const int gb = ch * gv;
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    const float g = ld_sg(gb + a);
                    st_sg(gb + a, fmaf(ux, ev[a][0], fmaf(uy, ev[a][1], uz * ev[a][2])));
                    evb[a][0] = fmaf(g, ux, evb[a][0]);
                    evb[a][1] = fmaf(g, uy, evb[a][1]);
                    evb[a][2] = fmaf(g, uz, evb[a][2]);
                }
                if constexpr (L2) {
                    const float g = ld_sg(gb + 4);
                    st_sg(gb + 4, fmaf(ux, mv[0], fmaf(uy, mv[1], uz * mv[2])));
                    mvb[0] = fmaf(g, ux, mvb[0]);
                    mvb[1] = fmaf(g, uy, mvb[1]);
                    mvb[2] = fmaf(g, uz, mvb[2]);
                }
            }
        }
        if (Nq_out > 0) {
            float s01[5], s00[5], s01b[5] = {}, s00b[5] = {};
            ws_eval_s2_ab(ev[0][0], ev[0][1], ev[0][2], ev[1][0], ev[1][1], ev[1][2], s01);
            ws_eval_s2_ab(ev[0][0], ev[0][1], ev[0][2], ev[0][0], ev[0][1], ev[0][2], s00);
#pragma unroll 1
            for (int q_idx = 0; q_idx < Nq_out; ++q_idx) {
                const uint4 qu = (q_idx < Cq) ? __ldg(W.b2r_dSendQ + i) : __ldg(W.b2r_dQr + (size_t)(q_idx - Cq) * Np + i);
                float u[5], dum;
                unp_h2(qu.x, u[0], u[1]); unp_h2(qu.y, u[2], u[3]); unp_h2(qu.z, u[4], dum);
                const int gb = Nv_out * gv + q_idx * gq;
                if constexpr (L2) {
#pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const float g = ld_sg(gb + a);
                        float s = 0.0f;
#pragma unroll
                        for (int m = 0; m < 5; ++m) {
                            s = fmaf(u[m], eq[a][m], s);
                            eqb[a][m] = fmaf(g, u[m], eqb[a][m]);
                        }
                        st_sg(gb + a, s);
                    }
                }
                {
                    const float g = ld_sg(gb + Mq + 0);
                    float s = 0.0f;
#pragma unroll
                    for (int m = 0; m < 5; ++m) { s = fmaf(u[m], s01[m], s); s01b[m] = fmaf(g, u[m], s01b[m]); }
                    st_sg(gb + Mq + 0, s);
                }
                {
                    const float g = ld_sg(gb + Mq + 1);
                    float s = 0.0f;
#pragma unroll
                    for (int m = 0; m < 5; ++m) { s = fmaf(u[m], s00[m], s); s00b[m] = fmaf(g, u[m], s00b[m]); }
                    st_sg(gb + Mq + 1, s);
                }
            }
            float a0[3], b0[3], c0[3];
            ws_eval_half_M(s01b, ev[1][0], ev[1][1], ev[1][2], a0);
            ws_eval_half_M(s01b, ev[0][0], ev[0][1], ev[0][2], b0);
            ws_eval_half_M(s00b, ev[0][0], ev[0][1], ev[0][2], c0);
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                evb[0][m] = fmaf(2.0f, c0[m], evb[0][m] + a0[m]);
                evb[1][m] += b0[m];
            }
        }
        if constexpr (L2) {
            float t0[3], q0[5];
            ws_eval_half_M(eq[0], mvb[0], mvb[1], mvb[2], t0);
            ws_eval_s2_ab(mvb[0], mvb[1], mvb[2], ev[0][0], ev[0][1], ev[0][2], q0);
#pragma unroll
            for (int m = 0; m < 3; ++m) evb[0][m] += t0[m];
#pragma unroll
            for (int m = 0; m < 5; ++m) eqb[0][m] += q0[m];
        }
#pragma unroll
        for (int m = 0; m < 3; ++m)
            W.eq_evb16[(size_t)m * Np + i] = make_uint2(pk_h2(evb[0][m], evb[1][m]), pk_h2(evb[2][m], evb[3][m]));
        if constexpr (L2) {
#pragma unroll
            for (int m = 0; m < 5; ++m)
                W.eq_eqb16[(size_t)m * Np + i] = pk_h2(eqb[0][m], eqb[1][m]);
        }
        for (int g = Ng; g < MAX_NG; ++g) sg_h[g] = 0u;
    } else {
        for (int g = 0; g < MAX_NG / 2; ++g) reinterpret_cast<uint32_t*>(sg_h)[g] = 0u;
    }
    __syncwarp();

    // Phase 3: Tensor-Core GEMM dHh16[32, H] += sG[32, Ng] @ Weqg[Ng, H] (direct FP16 loads, 0 pk_h2!)
    const int kt_max = (Ng + 15) >> 4;
#pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        const int r0 = mh * 16 + g_ln;
        const int r8 = r0 + 8;
        const int a0 = w_base + r0;
        const int a8 = w_base + r8;
        const bool ok0 = (a0 < Np && orig_of[a0] >= 0);
        const bool ok8 = (a8 < Np && orig_of[a8] >= 0);
        uint32_t A_g[MAX_NG / 16][4];
#pragma unroll
        for (int kt = 0; kt < MAX_NG / 16; ++kt) {
            if (kt < kt_max) {
                A_g[kt][0] = *reinterpret_cast<const uint32_t*>(&sG[wid][r0][16 * kt + 2 * t_ln]);
                A_g[kt][1] = *reinterpret_cast<const uint32_t*>(&sG[wid][r8][16 * kt + 2 * t_ln]);
                A_g[kt][2] = *reinterpret_cast<const uint32_t*>(&sG[wid][r0][16 * kt + 2 * t_ln + 8]);
                A_g[kt][3] = *reinterpret_cast<const uint32_t*>(&sG[wid][r8][16 * kt + 2 * t_ln + 8]);
            }
        }
#pragma unroll
        for (int hb = 0; hb < HB; ++hb) {
            uint32_t* dp = reinterpret_cast<uint32_t*>(dHh16 + (size_t)hb * Np);
            float d[4] = {};
            if (ok0) unp_h2(dp[(size_t)a0 * 4 + t_ln], d[0], d[1]);
            if (ok8) unp_h2(dp[(size_t)a8 * 4 + t_ln], d[2], d[3]);
#pragma unroll
            for (int kt = 0; kt < MAX_NG / 16; ++kt) {
                if (kt < kt_max) {
                    const uint32_t b0 = sWT[hb * 8 + g_ln][8 * kt + t_ln];
                    const uint32_t b1 = sWT[hb * 8 + g_ln][8 * kt + t_ln + 4];
                    ws_mma(d, A_g[kt], b0, b1);
                }
            }
            if (ok0) dp[(size_t)a0 * 4 + t_ln] = pk_h2(d[0], d[1]);
            if (ok8) dp[(size_t)a8 * 4 + t_ln] = pk_h2(d[2], d[3]);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define WS_A3F_MINB (EXT_RV ? 5 : ((H2 > 8) ? ((TL_ONLY && CV_V == 1 && A3_H2) ? 8 : (A3_H2 ? 7 : ((H == 32) ? 6 : 5))) : 8))
#else
#define WS_A3F_MINB (EXT_RV ? 5 : ((H2 > 8) ? ((TL_ONLY && CV_V == 1 && A3_H2) ? 8 : (A3_H2 ? 7 : 5)) : 8))
#endif
template <int H, int H2, int DM_FP16, bool R2 = false, bool A3_H2 = false, bool TL_ONLY = false, int CV_V = 2, bool EXT_RV = false>
__global__ void __launch_bounds__(128, WS_A3F_MINB) k_ws_a3_fwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off2, const float4* __restrict__ vec_ws2,
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ Vr16, const uint4* __restrict__ Hh16,
    const float* __restrict__ sw_in, const float* __restrict__ bez_in, const float* __restrict__ e0z,
    WsWeights W,
    float* __restrict__ Eml, float* __restrict__ Eg_out,
    uint4* __restrict__ dM_ab, uint32_t* __restrict__ dM_z, float* __restrict__ dM32_out,
    uint4* __restrict__ dHh16_out, uint4* __restrict__ dVr16_out) {
    constexpr int HB = H / 8;
    constexpr int H2P = H2 / 2, H2Q = H2 / 4, H2E = H2 / 8;
    constexpr int D2_ACT = EXT_RV ? 9 : (TL_ONLY ? (4 + 2 * CV_V) : 16);
    constexpr int SD_ROWS = TL_ONLY ? (4 + 3 * CV_V) : 18;
    __shared__ __align__(16) uint4 sW3_h[A3_H2 ? ((H + D2_ACT) * H2E) : 1];
    __shared__ __align__(16) float sW3[A3_H2 ? 1 : ((H + D2_ACT) * H2)];
    __shared__ float sAl2[H2], sU2[H2], sU1[H], sW[24], sU2lin[EXT_RV ? 9 : 1], sE0z;
    __shared__ float sD[SD_ROWS][128];  // V11-2: stage d1, (d2), ms, (md) -> STACK:0!
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    const int tid = threadIdx.x, zt = blk_z[blockIdx.x];
    if constexpr (kWsE4) { if (tid < 32) sSh[tid] = W.sh[tid]; }
    if constexpr (A3_H2) {
        for (int k = tid; k < (H + D2_ACT) * H2E; k += 128) {
            const int b = k * 8;
            sW3_h[k] = make_uint4(
                pk_h2(W.W3[b + 0], W.W3[b + 1]), pk_h2(W.W3[b + 2], W.W3[b + 3]),
                pk_h2(W.W3[b + 4], W.W3[b + 5]), pk_h2(W.W3[b + 6], W.W3[b + 7]));
        }
    } else {
        for (int k = tid; k < (H + D2_ACT) * H2; k += 128) sW3[k] = W.W3[k];
    }
    if (tid < H2) { sAl2[tid] = W.al2[zt * H2 + tid]; sU2[tid] = W.u2[zt * H2 + tid]; }
    if constexpr (EXT_RV) {
        if (tid < 9) sU2lin[tid] = (W.l2_skip && W.u2lin) ? W.u2lin[zt * 9 + tid] : 0.0f;
    }
    if (tid < 8)       sW[tid] = W.W2[tid];
    else if (tid < 12) sW[tid] = (!TL_ONLY && W.Wvd) ? W.Wvd[tid - 8] : 0.0f;
    else if (tid < 16) sW[tid] = W.Wvt[tid - 12];
    else if (tid < 20) sW[tid] = W.Wvl[tid - 16];
    else if (tid < 24) sW[tid] = (!TL_ONLY && W.Wvg) ? W.Wvg[tid - 20] : 0.0f;
    if (tid < H) sU1[tid] = W.u1[zt * H + tid];
    if (tid == 0) sE0z = e0z ? e0z[zt] : 0.0f;
    __syncthreads();

    const int i = blockIdx.x * 128 + tid;
    const bool active = (i < Np && orig_of[i] >= 0);
    float e_atom = 0.0f;

    if (active) {
        const int w = i >> 5, lane = i & 31;
        const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);
        float ms[4] = {}, md[TL_ONLY ? 1 : 2] = {}, d1[3][CV_V] = {}, d2[3][TL_ONLY ? 1 : 2] = {};
        const int e0 = w_off2[2 * w], e1 = w_off2[2 * w + 1];
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws2, W.eid2, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            if constexpr (kWsStoCap) if (W.sto_cap) {
                float r2c = vx * vx + vy * vy + vz * vz, cr;
                const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
                ws_sto_cap_fwd(zt, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cr);
            }
            float ir, ux, uy, uz, phi[2], dp_u[2];
            if (!ws_edge_geo<2, false, R2, true>(vx, vy, vz, W.rc2, W.irc2, W.ron2, W.iwid2, W.s_on2, W.isw2, W.warp, ir, ux, uy, uz, phi, dp_u)) continue;
            const uint4 sq = __ldg(send_q + j);
            const uint32_t svz = (TL_ONLY && CV_V == 1) ? 0u : __ldg(send_vz + j);
            float xm[4];
            unp_h2(sq.x, xm[0], xm[1]); unp_h2(sq.y, xm[2], xm[3]);
#pragma unroll
            for (int c = 0; c < 4; ++c) ms[c] = fmaf(fmaf(sW[4 + c], phi[1], sW[c] * phi[0]), xm[c], ms[c]);
            auto acc_k = [&](auto kc) {
                constexpr int k = decltype(kc)::value;
                float vx, vy, vz;
                if constexpr (TL_ONLY && CV_V == 1) {
                    unp_h2(sq.z, vx, vy);
                    vz = h2_lane(sq.w, 0);
                } else {
                    vx = h2_lane(sq.z, k); vy = h2_lane(sq.w, k); vz = h2_lane(svz, k);
                }
                const float gt = fmaf(sW[14 + k], phi[1], sW[12 + k] * phi[0]);
                const float gl = fmaf(sW[18 + k], phi[1], sW[16 + k] * phi[0]);
                const float vu = vx * ux + vy * uy + vz * uz, gl_vu = gl * vu;
                d1[0][k] = fmaf(gt, vx, fmaf(gl_vu, ux, d1[0][k]));
                d1[1][k] = fmaf(gt, vy, fmaf(gl_vu, uy, d1[1][k]));
                d1[2][k] = fmaf(gt, vz, fmaf(gl_vu, uz, d1[2][k]));
                if constexpr (!TL_ONLY) {
                    const float gd = fmaf(sW[10 + k], phi[1], sW[8  + k] * phi[0]);
                    const float gg = fmaf(sW[22 + k], phi[1], sW[20 + k] * phi[0]);
                    const float ggx = gg * xm[k];
                    md[k] = fmaf(gd, vu, md[k]);
                    d2[0][k] = fmaf(ggx, ux, d2[0][k]);
                    d2[1][k] = fmaf(ggx, uy, d2[1][k]);
                    d2[2][k] = fmaf(ggx, uz, d2[2][k]);
                }
            };
            acc_k(std::integral_constant<int, 0>{});
            if constexpr (CV_V == 2) acc_k(std::integral_constant<int, 1>{});
        }

        // Stage into zero-bank-conflict smem before MLP2 (0 __syncthreads!)
        if constexpr (TL_ONLY) {
            if constexpr (CV_V == 1) {
                sD[0][tid] = d1[0][0]; sD[1][tid] = d1[1][0]; sD[2][tid] = d1[2][0];
                sD[3][tid] = ms[0]; sD[4][tid] = ms[1]; sD[5][tid] = ms[2]; sD[6][tid] = ms[3];
            } else {
                sD[0][tid] = d1[0][0]; sD[1][tid] = d1[0][1];
                sD[2][tid] = d1[1][0]; sD[3][tid] = d1[1][1];
                sD[4][tid] = d1[2][0]; sD[5][tid] = d1[2][1];
                sD[6][tid] = ms[0]; sD[7][tid] = ms[1]; sD[8][tid] = ms[2]; sD[9][tid] = ms[3];
            }
        } else {
            sD[0][tid] = d1[0][0]; sD[1][tid] = d1[0][1];
            sD[2][tid] = d1[1][0]; sD[3][tid] = d1[1][1];
            sD[4][tid] = d1[2][0]; sD[5][tid] = d1[2][1];
            sD[6][tid] = d2[0][0]; sD[7][tid] = d2[0][1];
            sD[8][tid] = d2[1][0]; sD[9][tid] = d2[1][1];
            sD[10][tid] = d2[2][0]; sD[11][tid] = d2[2][1];
            sD[12][tid] = ms[0]; sD[13][tid] = ms[1]; sD[14][tid] = ms[2]; sD[15][tid] = ms[3];
            sD[16][tid] = md[0]; sD[17][tid] = md[1];
        }

        const float4* sW3_4 = reinterpret_cast<const float4*>(sW3);
        float2 z2[A3_H2 ? 1 : H2P];
        __half2 z2h[A3_H2 ? H2P : 1];
        if constexpr (A3_H2) {
#pragma unroll
            for (int p = 0; p < H2P; ++p) z2h[p] = __floats2half2_rn(sAl2[2 * p], sAl2[2 * p + 1]);
        } else {
#pragma unroll
            for (int p = 0; p < H2P; ++p) z2[p] = make_float2(sAl2[2 * p], sAl2[2 * p + 1]);
        }
        auto add_row_h2 = [&](int row, __half2 v2) {
            if constexpr (A3_H2) {
#pragma unroll
                for (int e = 0; e < H2E; ++e) {
                    const uint4 w8 = sW3_h[row * H2E + e];
                    z2h[4 * e + 0] = __hfma2(v2, *reinterpret_cast<const __half2*>(&w8.x), z2h[4 * e + 0]);
                    z2h[4 * e + 1] = __hfma2(v2, *reinterpret_cast<const __half2*>(&w8.y), z2h[4 * e + 1]);
                    z2h[4 * e + 2] = __hfma2(v2, *reinterpret_cast<const __half2*>(&w8.z), z2h[4 * e + 2]);
                    z2h[4 * e + 3] = __hfma2(v2, *reinterpret_cast<const __half2*>(&w8.w), z2h[4 * e + 3]);
                }
            }
        };
        auto add_row = [&](int row, float val) {
            if constexpr (A3_H2) {
                add_row_h2(row, __float2half2_rn(val));
            } else {
                const float2 v2 = make_float2(val, val);
#pragma unroll
                for (int q = 0; q < H2Q; ++q) {
                    const float4 w4 = sW3_4[row * H2Q + q];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                    z2[2 * q + 0] = __ffma2_rn(v2, make_float2(w4.x, w4.y), z2[2 * q + 0]);
                    z2[2 * q + 1] = __ffma2_rn(v2, make_float2(w4.z, w4.w), z2[2 * q + 1]);
#else
                    z2[2 * q + 0].x = fmaf(val, w4.x, z2[2 * q + 0].x);
                    z2[2 * q + 0].y = fmaf(val, w4.y, z2[2 * q + 0].y);
                    z2[2 * q + 1].x = fmaf(val, w4.z, z2[2 * q + 1].x);
                    z2[2 * q + 1].y = fmaf(val, w4.w, z2[2 * q + 1].y);
#endif
                }
            }
        };
#pragma unroll 1
        for (int hb = 0; hb < HB; ++hb) {
            const uint4 hu = __ldg(Hh16 + (size_t)hb * Np + i);
            if constexpr (A3_H2) {
                const __half2 h01 = *reinterpret_cast<const __half2*>(&hu.x);
                const __half2 h23 = *reinterpret_cast<const __half2*>(&hu.y);
                const __half2 h45 = *reinterpret_cast<const __half2*>(&hu.z);
                const __half2 h67 = *reinterpret_cast<const __half2*>(&hu.w);
                add_row_h2(hb * 8 + 0, __low2half2(h01));  add_row_h2(hb * 8 + 1, __high2half2(h01));
                add_row_h2(hb * 8 + 2, __low2half2(h23));  add_row_h2(hb * 8 + 3, __high2half2(h23));
                add_row_h2(hb * 8 + 4, __low2half2(h45));  add_row_h2(hb * 8 + 5, __high2half2(h45));
                add_row_h2(hb * 8 + 6, __low2half2(h67));  add_row_h2(hb * 8 + 7, __high2half2(h67));
            } else {
                float a0, a1;
                unp_h2(hu.x, a0, a1); add_row(hb * 8 + 0, a0); add_row(hb * 8 + 1, a1);
                unp_h2(hu.y, a0, a1); add_row(hb * 8 + 2, a0); add_row(hb * 8 + 3, a1);
                unp_h2(hu.z, a0, a1); add_row(hb * 8 + 4, a0); add_row(hb * 8 + 5, a1);
                unp_h2(hu.w, a0, a1); add_row(hb * 8 + 6, a0); add_row(hb * 8 + 7, a1);
            }
        }
        const uint4 vr = __ldg(Vr16 + i);
        float vrx[EXT_RV ? 4 : 2], vry[EXT_RV ? 4 : 2], vrz[EXT_RV ? 4 : 2];
        unp_h2(vr.x, vrx[0], vrx[1]); unp_h2(vr.y, vry[0], vry[1]); unp_h2(vr.z, vrz[0], vrz[1]);
        if constexpr (EXT_RV) {
            vrx[2] = vrx[3] = vry[2] = vry[3] = vrz[2] = vrz[3] = 0.0f;
            if (W.Crv > 2) {
                const uint4 vr2 = __ldg(Vr16 + (size_t)Np + i);
                unp_h2(vr2.x, vrx[2], vrx[3]); unp_h2(vr2.y, vry[2], vry[3]); unp_h2(vr2.z, vrz[2], vrz[3]);
            }
        }
        float e_skip = 0.0f;
        if constexpr (TL_ONLY) {
            constexpr int MS_OFF = (CV_V == 1) ? 3 : 6;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float mv = sD[MS_OFF + c][tid];
                add_row(H + c, mv);
                if constexpr (EXT_RV) if (W.l2_skip) e_skip = fmaf(sU2lin[c], mv, e_skip);
            }
#pragma unroll
            for (int k = 0; k < CV_V; ++k) {
                const float d1x = (CV_V == 1) ? sD[0][tid] : sD[0 + k][tid];
                const float d1y = (CV_V == 1) ? sD[1][tid] : sD[2 + k][tid];
                const float d1z = (CV_V == 1) ? sD[2][tid] : sD[4 + k][tid];
                const float vd = vrx[k] * d1x + vry[k] * d1y + vrz[k] * d1z;
                const float dd = d1x * d1x + d1y * d1y + d1z * d1z;
                add_row(H + 4 + k,        vd);
                add_row(H + 4 + CV_V + k, dd);
                if constexpr (EXT_RV) {
                    if (W.l2_skip) e_skip = fmaf(sU2lin[5], dd, fmaf(sU2lin[4], vd, e_skip));
                    for (int a = 1; a < W.Crv; ++a) {
                        const float vad = vrx[a] * d1x + vry[a] * d1y + vrz[a] * d1z;
                        add_row(H + 5 + a, vad);
                        if (W.l2_skip) e_skip = fmaf(sU2lin[5 + a], vad, e_skip);
                    }
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) add_row(H + c, sD[12 + c][tid]);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float d1x = sD[0 + k][tid], d1y = sD[2 + k][tid], d1z = sD[4 + k][tid];
                const float d2x = sD[6 + k][tid], d2y = sD[8 + k][tid], d2z = sD[10 + k][tid];
                add_row(H + 4 + k,  sD[16 + k][tid]);
                add_row(H + 6 + k,  vrx[k] * d1x + vry[k] * d1y + vrz[k] * d1z);
                add_row(H + 8 + k,  vrx[k] * d2x + vry[k] * d2y + vrz[k] * d2z);
                add_row(H + 10 + k, d1x * d1x + d1y * d1y + d1z * d1z);
                add_row(H + 12 + k, d2x * d2x + d2y * d2y + d2z * d2z);
                add_row(H + 14 + k, d1x * d2x + d1y * d2y + d1z * d2z);
            }
        }

        const float sw = __ldg(sw_in + i);
        const float sc_sw = W.scale * sw;
        float e2 = 0.0f;
#pragma unroll
        for (int p = 0; p < H2P; ++p) {
            const float2 zv = A3_H2 ? __half22float2(z2h[p]) : z2[p];
            const float sg0 = 1.0f / (1.0f + __expf(-zv.x)), a0 = zv.x * sg0;
            const float sg1 = 1.0f / (1.0f + __expf(-zv.y)), a1 = zv.y * sg1;
            const float u0 = sU2[2 * p + 0], u1 = sU2[2 * p + 1];
            e2 = fmaf(u1, a1, fmaf(u0, a0, e2));
            const float dz0 = sc_sw * u0 * (sg0 + a0 * (1.0f - sg0));
            const float dz1 = sc_sw * u1 * (sg1 + a1 * (1.0f - sg1));
            if constexpr (A3_H2) {
                z2h[p] = __floats2half2_rn(16.0f * dz0, 16.0f * dz1); // exact pow2 pre-scale protects FP16 exponent!
            } else {
                z2[p].x = dz0; z2[p].y = dz1;
            }
        }
        const float eml_tot = Eml[i] + W.scale * (e2 + e_skip);
        if (Eg_out) e_atom = sw * eml_tot + __ldg(bez_in + i) + sE0z;
        else        Eml[i] = eml_tot;

        auto dot_row = [&](int row, float init) -> float {
            if constexpr (A3_H2) {
                __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
#pragma unroll
                for (int e = 0; e < H2E; ++e) {
                    const uint4 w8 = sW3_h[row * H2E + e];
                    acc0 = __hfma2(z2h[4 * e + 0], *reinterpret_cast<const __half2*>(&w8.x), acc0);
                    acc1 = __hfma2(z2h[4 * e + 1], *reinterpret_cast<const __half2*>(&w8.y), acc1);
                    acc0 = __hfma2(z2h[4 * e + 2], *reinterpret_cast<const __half2*>(&w8.z), acc0);
                    acc1 = __hfma2(z2h[4 * e + 3], *reinterpret_cast<const __half2*>(&w8.w), acc1);
                }
                const float2 f0 = __half22float2(__hadd2(acc0, acc1));
                return fmaf(0.0625f, f0.x + f0.y, init);
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                float2 acc = make_float2(init, 0.0f);
#pragma unroll
                for (int q = 0; q < H2Q; ++q) {
                    const float4 w4 = sW3_4[row * H2Q + q];
                    acc = __ffma2_rn(z2[2 * q + 0], make_float2(w4.x, w4.y), acc);
                    acc = __ffma2_rn(z2[2 * q + 1], make_float2(w4.z, w4.w), acc);
                }
                return acc.x + acc.y;
#else
                float g = init;
#pragma unroll
                for (int q = 0; q < H2Q; ++q) {
                    const float4 w4 = sW3_4[row * H2Q + q];
                    g = fmaf(z2[2 * q + 0].x, w4.x, g);
                    g = fmaf(z2[2 * q + 0].y, w4.y, g);
                    g = fmaf(z2[2 * q + 1].x, w4.z, g);
                    g = fmaf(z2[2 * q + 1].y, w4.w, g);
                }
                return g;
#endif
            }
        };
#pragma unroll 1
        for (int hb = 0; hb < HB; ++hb) {
            float dh[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int hh = hb * 8 + q;
                dh[q] = dot_row(hh, sc_sw * sU1[hh]);
            }
            dHh16_out[(size_t)hb * Np + i] = make_uint4(pk_h2(dh[0],dh[1]), pk_h2(dh[2],dh[3]), pk_h2(dh[4],dh[5]), pk_h2(dh[6],dh[7]));
        }
        auto get_dm = [&](int idx) { return dot_row(H + idx, (EXT_RV && W.l2_skip) ? (sc_sw * sU2lin[idx]) : 0.0f); };
        const float dm0 = get_dm(0), dm1 = get_dm(1), dm2 = get_dm(2), dm3 = get_dm(3);
        if constexpr (TL_ONLY) {
            if constexpr (CV_V == 1) {
                const float g6_0 = get_dm(4), g10_0 = 2.0f * get_dm(5);
                const float d1x0 = sD[0][tid], d1y0 = sD[1][tid], d1z0 = sD[2][tid];
                if constexpr (EXT_RV) {
                    const float ga1 = (W.Crv > 1) ? get_dm(6) : 0.0f;
                    const float ga2 = (W.Crv > 2) ? get_dm(7) : 0.0f;
                    const float ga3 = (W.Crv > 3) ? get_dm(8) : 0.0f;
                    dVr16_out[i] = make_uint4(pk_h2(g6_0 * d1x0, ga1 * d1x0),
                                              pk_h2(g6_0 * d1y0, ga1 * d1y0),
                                              pk_h2(g6_0 * d1z0, ga1 * d1z0), 0u);
                    if (W.Crv > 2) {
                        dVr16_out[(size_t)Np + i] = make_uint4(pk_h2(ga2 * d1x0, ga3 * d1x0),
                                                               pk_h2(ga2 * d1y0, ga3 * d1y0),
                                                               pk_h2(ga2 * d1z0, ga3 * d1z0), 0u);
                    }
                    const float gd1x = fmaf(ga3, vrx[3], fmaf(ga2, vrx[2], fmaf(ga1, vrx[1], fmaf(g6_0, vrx[0], g10_0 * d1x0))));
                    const float gd1y = fmaf(ga3, vry[3], fmaf(ga2, vry[2], fmaf(ga1, vry[1], fmaf(g6_0, vry[0], g10_0 * d1y0))));
                    const float gd1z = fmaf(ga3, vrz[3], fmaf(ga2, vrz[2], fmaf(ga1, vrz[1], fmaf(g6_0, vrz[0], g10_0 * d1z0))));
                    dM_ab[i] = make_uint4(pk_h2(dm0, dm1), pk_h2(dm2, dm3), pk_h2(gd1x, gd1y), pk_h2(gd1z, 0.0f));
                } else {
                    dVr16_out[i] = make_uint4(pk_h2(g6_0 * d1x0, 0.0f), pk_h2(g6_0 * d1y0, 0.0f), pk_h2(g6_0 * d1z0, 0.0f), 0u);
                    dM_ab[i] = make_uint4(pk_h2(dm0, dm1), pk_h2(dm2, dm3),
                                          pk_h2(g6_0 * vrx[0] + g10_0 * d1x0, g6_0 * vry[0] + g10_0 * d1y0),
                                          pk_h2(g6_0 * vrz[0] + g10_0 * d1z0, 0.0f));
                }
            } else {
                const float g6_0 = get_dm(4), g6_1 = get_dm(5);
                const float g10_0 = 2.0f * get_dm(6), g10_1 = 2.0f * get_dm(7);
                const float d1x0 = sD[0][tid], d1x1 = sD[1][tid], d1y0 = sD[2][tid], d1y1 = sD[3][tid], d1z0 = sD[4][tid], d1z1 = sD[5][tid];
                dVr16_out[i] = make_uint4(pk_h2(g6_0 * d1x0, g6_1 * d1x1), pk_h2(g6_0 * d1y0, g6_1 * d1y1), pk_h2(g6_0 * d1z0, g6_1 * d1z1), 0u);
                const uint32_t p_d1x = pk_h2(g6_0 * vrx[0] + g10_0 * d1x0, g6_1 * vrx[1] + g10_1 * d1x1);
                const uint32_t p_d1y = pk_h2(g6_0 * vry[0] + g10_0 * d1y0, g6_1 * vry[1] + g10_1 * d1y1);
                const uint32_t p_d1z = pk_h2(g6_0 * vrz[0] + g10_0 * d1z0, g6_1 * vrz[1] + g10_1 * d1z1);
                dM_ab[i] = make_uint4(pk_h2(dm0, dm1), pk_h2(dm2, dm3), p_d1x, p_d1y);
                dM_z[i]  = p_d1z;
            }
        } else {
            const float dm4 = get_dm(4), dm5 = get_dm(5);
            const float g6_0 = get_dm(6), g6_1 = get_dm(7), g8_0 = get_dm(8), g8_1 = get_dm(9);
            const float g10_0 = 2.0f * get_dm(10), g10_1 = 2.0f * get_dm(11);
            const float g12_0 = 2.0f * get_dm(12), g12_1 = 2.0f * get_dm(13);
            const float g14_0 = get_dm(14), g14_1 = get_dm(15);
            const float d1x0 = sD[0][tid], d1x1 = sD[1][tid], d1y0 = sD[2][tid], d1y1 = sD[3][tid], d1z0 = sD[4][tid], d1z1 = sD[5][tid];
            const float d2x0 = sD[6][tid], d2x1 = sD[7][tid], d2y0 = sD[8][tid], d2y1 = sD[9][tid], d2z0 = sD[10][tid], d2z1 = sD[11][tid];
            dVr16_out[i] = make_uint4(
                pk_h2(g6_0 * d1x0 + g8_0 * d2x0, g6_1 * d1x1 + g8_1 * d2x1),
                pk_h2(g6_0 * d1y0 + g8_0 * d2y0, g6_1 * d1y1 + g8_1 * d2y1),
                pk_h2(g6_0 * d1z0 + g8_0 * d2z0, g6_1 * d1z1 + g8_1 * d2z1), 0u);
            if constexpr (DM_FP16) {
                const uint32_t p_d1x = pk_h2(g6_0 * vrx[0] + g10_0 * d1x0 + g14_0 * d2x0, g6_1 * vrx[1] + g10_1 * d1x1 + g14_1 * d2x1);
                const uint32_t p_d1y = pk_h2(g6_0 * vry[0] + g10_0 * d1y0 + g14_0 * d2y0, g6_1 * vry[1] + g10_1 * d1y1 + g14_1 * d2y1);
                const uint32_t p_d1z = pk_h2(g6_0 * vrz[0] + g10_0 * d1z0 + g14_0 * d2z0, g6_1 * vrz[1] + g10_1 * d1z1 + g14_1 * d2z1);
                dM_ab[(size_t)i * 2 + 0] = make_uint4(pk_h2(dm0, dm1), pk_h2(dm2, dm3), p_d1x, p_d1y);
                const uint32_t p_d2x = pk_h2(g8_0 * vrx[0] + g12_0 * d2x0 + g14_0 * d1x0, g8_1 * vrx[1] + g12_1 * d2x1 + g14_1 * d1x1);
                const uint32_t p_d2y = pk_h2(g8_0 * vry[0] + g12_0 * d2y0 + g14_0 * d1y0, g8_1 * vry[1] + g12_1 * d2y1 + g14_1 * d1y1);
                const uint32_t p_d2z = pk_h2(g8_0 * vrz[0] + g12_0 * d2z0 + g14_0 * d1z0, g8_1 * vrz[1] + g12_1 * d2z1 + g14_1 * d1z1);
                dM_ab[(size_t)i * 2 + 1] = make_uint4(p_d1z, pk_h2(dm4, dm5), p_d2x, p_d2y);
                dM_z[i] = p_d2z;
            } else {
                float* o = dM32_out + (size_t)i * 18;
                o[0]=dm0; o[1]=dm1; o[2]=dm2; o[3]=dm3; o[4]=dm4; o[5]=dm5;
                o[6]  = g6_0 * vrx[0] + g10_0 * d1x0 + g14_0 * d2x0; o[7]  = g6_1 * vrx[1] + g10_1 * d1x1 + g14_1 * d2x1;
                o[8]  = g6_0 * vry[0] + g10_0 * d1y0 + g14_0 * d2y0; o[9]  = g6_1 * vry[1] + g10_1 * d1y1 + g14_1 * d2y1;
                o[10] = g6_0 * vrz[0] + g10_0 * d1z0 + g14_0 * d2z0; o[11] = g6_1 * vrz[1] + g10_1 * d1z1 + g14_1 * d2z1;
                o[12] = g8_0 * vrx[0] + g12_0 * d2x0 + g14_0 * d1x0; o[13] = g8_1 * vrx[1] + g12_1 * d2x1 + g14_1 * d1x1;
                o[14] = g8_0 * vry[0] + g12_0 * d2y0 + g14_0 * d1y0; o[15] = g8_1 * vry[1] + g12_1 * d2y1 + g14_1 * d1y1;
                o[16] = g8_0 * vrz[0] + g12_0 * d2z0 + g14_0 * d1z0; o[17] = g8_1 * vrz[1] + g12_1 * d2z1 + g14_1 * d1z1;
            }
        }
    }
    if (Eg_out) {
        for (int off = 16; off > 0; off >>= 1) e_atom += __shfl_down_sync(0xffffffffu, e_atom, off);
        __shared__ float sEg[4];
        if ((tid & 31) == 0) sEg[tid >> 5] = e_atom;
        __syncthreads();
        if (tid == 0) atomicAdd(Eg_out, sEg[0] + sEg[1] + sEg[2] + sEg[3]);
    }
}

// =========================================================================
// V13-4 / V14-3 Vectorized float2 (FFMA2 on sm_100) A3 Backward Edge Helper (shared by k_ws_a3_bwd & k_ws_a3_bwd_dg_l1!)
// COMPACT=true recomputes gd/gt/gl in Half 2 to save 12 regs -> 5 blk/SM (REG<=96, STACK:0) in k_ws_a3_bwd_dg_l1 on sm_80!
// =========================================================================
template <bool COMPACT = false, bool TL_ONLY = false, int CV_V = 2>
WS_DEV void ws_a3_bwd_edge_fp16(
    int tid, int j,
    const float2* __restrict__ sW2,
    const uint32_t (*sI)[128],
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ dM_ab, const uint32_t* __restrict__ dM_z,
    float ux, float uy, float uz, const float phi[2], const float dphi[2],
    float2& dsm01, float2& dsm23, float2& dvsx, float2& dvsy, float2& dvsz,
    float& fr_out, float& gx_out, float& gy_out, float& gz_out) {
    const float2 p0 = make_float2(phi[0], phi[0]), p1 = make_float2(phi[1], phi[1]);
    const float2 dp0 = make_float2(dphi[0], dphi[0]), dp1 = make_float2(dphi[1], dphi[1]);
    const float2 u2x = make_float2(ux, ux), u2y = make_float2(uy, uy), u2z = make_float2(uz, uz);

    const uint4 sj_q = __ldg(send_q + j);
    const uint4 mj0  = __ldg(dM_ab + (TL_ONLY ? (size_t)j : ((size_t)2 * j)));

    // Step A: scalar c = 0..3 (vectorized 01 & 23; xmi01/xmj01 reused in Step B1!)
    constexpr int SI_M = (TL_ONLY && CV_V == 1) ? 4 : 5;
    const float2 xmi01 = unp_h2_f2(sI[0][tid]);
    const float2 xmj01 = unp_h2_f2(sj_q.x);
    float2 fr2;
    {
        const float2 dmi01 = unp_h2_f2(sI[SI_M + 0][tid]), dmj01 = unp_h2_f2(mj0.x);
        const float2 gs01  = f2_fma(sW2[2], p1,  f2_mul(sW2[0], p0));
        const float2 dgs01 = f2_fma(sW2[2], dp1, f2_mul(sW2[0], dp0));
        dsm01 = f2_fma(dmj01, gs01, dsm01);
        fr2   = f2_mul(dgs01, f2_fma(dmi01, xmj01, f2_mul(dmj01, xmi01)));

        const float2 xmi23 = unp_h2_f2(sI[1][tid]), xmj23 = unp_h2_f2(sj_q.y);
        const float2 dmi23 = unp_h2_f2(sI[SI_M + 1][tid]), dmj23 = unp_h2_f2(mj0.y);
        const float2 gs23  = f2_fma(sW2[3], p1,  f2_mul(sW2[1], p0));
        const float2 dgs23 = f2_fma(sW2[3], dp1, f2_mul(sW2[1], dp0));
        dsm23 = f2_fma(dmj23, gs23, dsm23);
        fr2   = f2_fma(dgs23, f2_fma(dmi23, xmj23, f2_mul(dmj23, xmi23)), fr2);
    }

    float2 gx2 = make_float2(0.0f, 0.0f), gy2 = make_float2(0.0f, 0.0f), gz2 = make_float2(0.0f, 0.0f);
    if constexpr (TL_ONLY) {
        if constexpr (CV_V == 1) {
            const float* sW = reinterpret_cast<const float*>(sW2);
            const float p0f = phi[0], p1f = phi[1], dp0f = dphi[0], dp1f = dphi[1];
            const float gt = fmaf(sW[14], p1f, sW[12] * p0f), dgt = fmaf(sW[14], dp1f, sW[12] * dp0f);
            const float gl = fmaf(sW[18], p1f, sW[16] * p0f), dgl = fmaf(sW[18], dp1f, sW[16] * dp0f);
            float d1ix, d1iy, d1iz, d1jx, d1jy, d1jz, dum;
            unp_h2(sI[6][tid], d1ix, d1iy); unp_h2(sI[7][tid], d1iz, dum);
            unp_h2(mj0.z,      d1jx, d1jy); unp_h2(mj0.w,      d1jz, dum);
            float vxj, vyj, vxi, vyi;
            unp_h2(sj_q.z, vxj, vyj); const float vzj = h2_lane(sj_q.w, 0);
            unp_h2(sI[2][tid], vxi, vyi); const float vzi = h2_lane(sI[3][tid], 0);
            const float vuj = vxj * ux + vyj * uy + vzj * uz, d1uj = d1ix * ux + d1iy * uy + d1iz * uz;
            const float d1vj = d1ix * vxj + d1iy * vyj + d1iz * vzj;
            const float vui = vxi * ux + vyi * uy + vzi * uz, d1ui = d1jx * ux + d1jy * uy + d1jz * uz;
            const float d1vi = d1jx * vxi + d1jy * vyi + d1jz * vzi;
            const float a1_ij = gl * d1uj, a2_ij = gl * vuj;
            const float cu_vs = gl * d1ui, a2_ji = gl * vui;
            dvsx.x = fmaf(gt, d1jx, fmaf(cu_vs, ux, dvsx.x));
            dvsy.x = fmaf(gt, d1jy, fmaf(cu_vs, uy, dvsy.x));
            dvsz.x = fmaf(gt, d1jz, fmaf(cu_vs, uz, dvsz.x));
            fr2.x = fmaf(dgt, d1vj + d1vi, fmaf(dgl, vuj * d1uj + vui * d1ui, fr2.x));
            gx2.x = fmaf(a1_ij, vxj, fmaf(a2_ij, d1ix, fmaf(cu_vs, vxi, a2_ji * d1jx)));
            gy2.x = fmaf(a1_ij, vyj, fmaf(a2_ij, d1iy, fmaf(cu_vs, vyi, a2_ji * d1jy)));
            gz2.x = fmaf(a1_ij, vzj, fmaf(a2_ij, d1iz, fmaf(cu_vs, vzi, a2_ji * d1jz)));
        } else {
            const uint32_t sj_vz = __ldg(send_vz + j);
            const uint32_t mj_z = __ldg(dM_z + j);
            const float2 gt  = f2_fma(sW2[7], p1,  f2_mul(sW2[6], p0));
            const float2 dgt = f2_fma(sW2[7], dp1, f2_mul(sW2[6], dp0));
            const float2 gl  = f2_fma(sW2[9], p1,  f2_mul(sW2[8], p0));
            const float2 dgl = f2_fma(sW2[9], dp1, f2_mul(sW2[8], dp0));
            {
                const float2 vxj = unp_h2_f2(sj_q.z), vyj = unp_h2_f2(sj_q.w), vzj = unp_h2_f2(sj_vz);
                const float2 d1ix = unp_h2_f2(sI[7][tid]), d1iy = unp_h2_f2(sI[8][tid]), d1iz = unp_h2_f2(sI[9][tid]);
                const float2 vuj  = f2_fma(vzj,  u2z, f2_fma(vyj,  u2y, f2_mul(vxj,  u2x)));
                const float2 d1uj = f2_fma(d1iz, u2z, f2_fma(d1iy, u2y, f2_mul(d1ix, u2x)));
                const float2 d1vj = f2_fma(d1iz, vzj, f2_fma(d1iy, vyj, f2_mul(d1ix, vxj)));
                fr2 = f2_fma(dgt, d1vj, f2_fma(dgl, f2_mul(vuj, d1uj), fr2));
                const float2 a1_ij = f2_mul(gl, d1uj), a2_ij = f2_mul(gl, vuj);
                gx2 = f2_fma(a1_ij, vxj, f2_mul(a2_ij, d1ix));
                gy2 = f2_fma(a1_ij, vyj, f2_mul(a2_ij, d1iy));
                gz2 = f2_fma(a1_ij, vzj, f2_mul(a2_ij, d1iz));
            }
            {
                const float2 vxi = unp_h2_f2(sI[2][tid]), vyi = unp_h2_f2(sI[3][tid]), vzi = unp_h2_f2(sI[4][tid]);
                const float2 d1jx = unp_h2_f2(mj0.z), d1jy = unp_h2_f2(mj0.w), d1jz = unp_h2_f2(mj_z);
                const float2 vui  = f2_fma(vzi,  u2z, f2_fma(vyi,  u2y, f2_mul(vxi,  u2x)));
                const float2 d1ui = f2_fma(d1jz, u2z, f2_fma(d1jy, u2y, f2_mul(d1jx, u2x)));
                const float2 d1vi = f2_fma(d1jz, vzi, f2_fma(d1jy, vyi, f2_mul(d1jx, vxi)));
                const float2 cu_vs = f2_mul(gl, d1ui);
                dvsx = f2_fma(gt, d1jx, f2_fma(cu_vs, u2x, dvsx));
                dvsy = f2_fma(gt, d1jy, f2_fma(cu_vs, u2y, dvsy));
                dvsz = f2_fma(gt, d1jz, f2_fma(cu_vs, u2z, dvsz));
                fr2 = f2_fma(dgt, d1vi, f2_fma(dgl, f2_mul(vui, d1ui), fr2));
                const float2 a2_ji = f2_mul(gl, vui);
                gx2 = f2_fma(cu_vs, vxi, f2_fma(a2_ji, d1jx, gx2));
                gy2 = f2_fma(cu_vs, vyi, f2_fma(a2_ji, d1jy, gy2));
                gz2 = f2_fma(cu_vs, vzi, f2_fma(a2_ji, d1jz, gz2));
            }
        }
        fr_out = fr2.x + fr2.y;
        gx_out = gx2.x + gx2.y;
        gy_out = gy2.x + gy2.y;
        gz_out = gz2.x + gz2.y;
        return;
    }

    const uint4 mj1 = __ldg(dM_ab + (size_t)2 * j + 1);

    // Step B1: d2 terms for k = 0, 1
    {
        const uint32_t mj2 = __ldg(dM_z + j);
        const float2 d2ix = unp_h2_f2(sI[11][tid]), d2iy = unp_h2_f2(sI[12][tid]), d2iz = unp_h2_f2(sI[13][tid]);
        const float2 d2jx = unp_h2_f2(mj1.z),       d2jy = unp_h2_f2(mj1.w),       d2jz = unp_h2_f2(mj2);
        const float2 gg  = f2_fma(sW2[11], p1,  f2_mul(sW2[10], p0));
        const float2 dgg = f2_fma(sW2[11], dp1, f2_mul(sW2[10], dp0));
        const float2 d2uj = f2_fma(d2iz, u2z, f2_fma(d2iy, u2y, f2_mul(d2ix, u2x)));
        const float2 d2ui = f2_fma(d2jz, u2z, f2_fma(d2jy, u2y, f2_mul(d2jx, u2x)));
        dsm01 = f2_fma(f2_neg(gg), d2ui, dsm01);
        fr2   = f2_fma(dgg, f2_sub(f2_mul(xmj01, d2uj), f2_mul(xmi01, d2ui)), fr2);
        const float2 a3_ij = f2_mul(gg, xmj01), a3_ji = f2_mul(f2_neg(gg), xmi01);
        gx2 = f2_fma(a3_ij, d2ix, f2_mul(a3_ji, d2jx));
        gy2 = f2_fma(a3_ij, d2iy, f2_mul(a3_ji, d2jy));
        gz2 = f2_fma(a3_ij, d2iz, f2_mul(a3_ji, d2jz));
    }

    // Step B2: d1 & v terms for k = 0, 1
    if constexpr (COMPACT) {
        // V14b: Scalar k=0..1 loop for sm_80 k_ws_a3_bwd_dg_l1 -> REG=84, STACK:0, 5 blk/SM (no FFMA2 on sm_80 anyway!)
        const uint32_t sj_vz = __ldg(send_vz + j);
        const float* sW = reinterpret_cast<const float*>(sW2);
        const float p0f = phi[0], p1f = phi[1], dp0f = dphi[0], dp1f = dphi[1];
        auto do_k = [&](int k, float& dvsx_k, float& dvsy_k, float& dvsz_k) {
            const float gd = fmaf(sW[10 + k], p1f, sW[8  + k] * p0f), dgd = fmaf(sW[10 + k], dp1f, sW[8  + k] * dp0f);
            const float gt = fmaf(sW[14 + k], p1f, sW[12 + k] * p0f), dgt = fmaf(sW[14 + k], dp1f, sW[12 + k] * dp0f);
            const float gl = fmaf(sW[18 + k], p1f, sW[16 + k] * p0f), dgl = fmaf(sW[18 + k], dp1f, sW[16 + k] * dp0f);
            {
                const float dmd_i = h2_lane(sI[10][tid], k);
                const float vxj = h2_lane(sj_q.z, k), vyj = h2_lane(sj_q.w, k), vzj = h2_lane(sj_vz, k);
                const float d1ix = h2_lane(sI[7][tid], k), d1iy = h2_lane(sI[8][tid], k), d1iz = h2_lane(sI[9][tid], k);
                const float vuj  = vxj * ux + vyj * uy + vzj * uz;
                const float d1uj = d1ix * ux + d1iy * uy + d1iz * uz;
                const float d1vj = d1ix * vxj + d1iy * vyj + d1iz * vzj;
                fr2.x = fmaf(dgt, d1vj, fmaf(dgl, vuj * d1uj, fmaf(dgd, dmd_i * vuj, fr2.x)));
                const float a1_ij = fmaf(dmd_i, gd, gl * d1uj), a2_ij = gl * vuj;
                gx2.x = fmaf(a1_ij, vxj, fmaf(a2_ij, d1ix, gx2.x));
                gy2.x = fmaf(a1_ij, vyj, fmaf(a2_ij, d1iy, gy2.x));
                gz2.x = fmaf(a1_ij, vzj, fmaf(a2_ij, d1iz, gz2.x));
            }
            {
                const float dmd_j = h2_lane(mj1.y, k);
                const float vxi = h2_lane(sI[2][tid], k), vyi = h2_lane(sI[3][tid], k), vzi = h2_lane(sI[4][tid], k);
                const float d1jx = h2_lane(mj0.z, k), d1jy = h2_lane(mj0.w, k), d1jz = h2_lane(mj1.x, k);
                const float vui  = vxi * ux + vyi * uy + vzi * uz;
                const float d1ui = d1jx * ux + d1jy * uy + d1jz * uz;
                const float d1vi = d1jx * vxi + d1jy * vyi + d1jz * vzi;
                const float cu_vs = fmaf(gl, d1ui, -dmd_j * gd);
                dvsx_k = fmaf(gt, d1jx, fmaf(cu_vs, ux, dvsx_k));
                dvsy_k = fmaf(gt, d1jy, fmaf(cu_vs, uy, dvsy_k));
                dvsz_k = fmaf(gt, d1jz, fmaf(cu_vs, uz, dvsz_k));
                fr2.x = fmaf(dgt, d1vi, fmaf(dgl, vui * d1ui, fmaf(-dgd, dmd_j * vui, fr2.x)));
                const float a2_ji = gl * vui;
                gx2.x = fmaf(cu_vs, vxi, fmaf(a2_ji, d1jx, gx2.x));
                gy2.x = fmaf(cu_vs, vyi, fmaf(a2_ji, d1jy, gy2.x));
                gz2.x = fmaf(cu_vs, vzi, fmaf(a2_ji, d1jz, gz2.x));
            }
        };
        do_k(0, dvsx.x, dvsy.x, dvsz.x);
        do_k(1, dvsx.y, dvsy.y, dvsz.y);
    } else {
        const uint32_t sj_vz = __ldg(send_vz + j);
        const float2 gd  = f2_fma(sW2[5], p1,  f2_mul(sW2[4], p0));
        const float2 dgd = f2_fma(sW2[5], dp1, f2_mul(sW2[4], dp0));
        const float2 gt  = f2_fma(sW2[7], p1,  f2_mul(sW2[6], p0));
        const float2 dgt = f2_fma(sW2[7], dp1, f2_mul(sW2[6], dp0));
        const float2 gl  = f2_fma(sW2[9], p1,  f2_mul(sW2[8], p0));
        const float2 dgl = f2_fma(sW2[9], dp1, f2_mul(sW2[8], dp0));
        {
            const float2 dmd_i = unp_h2_f2(sI[10][tid]);
            const float2 vxj = unp_h2_f2(sj_q.z), vyj = unp_h2_f2(sj_q.w), vzj = unp_h2_f2(sj_vz);
            const float2 d1ix = unp_h2_f2(sI[7][tid]), d1iy = unp_h2_f2(sI[8][tid]), d1iz = unp_h2_f2(sI[9][tid]);
            const float2 vuj  = f2_fma(vzj,  u2z, f2_fma(vyj,  u2y, f2_mul(vxj,  u2x)));
            const float2 d1uj = f2_fma(d1iz, u2z, f2_fma(d1iy, u2y, f2_mul(d1ix, u2x)));
            const float2 d1vj = f2_fma(d1iz, vzj, f2_fma(d1iy, vyj, f2_mul(d1ix, vxj)));
            fr2 = f2_fma(dgt, d1vj, f2_fma(dgl, f2_mul(vuj, d1uj), f2_fma(dgd, f2_mul(dmd_i, vuj), fr2)));
            const float2 a1_ij = f2_fma(dmd_i, gd, f2_mul(gl, d1uj)), a2_ij = f2_mul(gl, vuj);
            gx2 = f2_fma(a1_ij, vxj, f2_fma(a2_ij, d1ix, gx2));
            gy2 = f2_fma(a1_ij, vyj, f2_fma(a2_ij, d1iy, gy2));
            gz2 = f2_fma(a1_ij, vzj, f2_fma(a2_ij, d1iz, gz2));
        }
        {
            const float2 dmd_j = unp_h2_f2(mj1.y);
            const float2 vxi = unp_h2_f2(sI[2][tid]), vyi = unp_h2_f2(sI[3][tid]), vzi = unp_h2_f2(sI[4][tid]);
            const float2 d1jx = unp_h2_f2(mj0.z), d1jy = unp_h2_f2(mj0.w), d1jz = unp_h2_f2(mj1.x);
            const float2 vui  = f2_fma(vzi,  u2z, f2_fma(vyi,  u2y, f2_mul(vxi,  u2x)));
            const float2 d1ui = f2_fma(d1jz, u2z, f2_fma(d1jy, u2y, f2_mul(d1jx, u2x)));
            const float2 d1vi = f2_fma(d1jz, vzi, f2_fma(d1jy, vyi, f2_mul(d1jx, vxi)));
            const float2 cu_vs = f2_fma(gl, d1ui, f2_mul(f2_neg(dmd_j), gd));
            dvsx = f2_fma(gt, d1jx, f2_fma(cu_vs, u2x, dvsx));
            dvsy = f2_fma(gt, d1jy, f2_fma(cu_vs, u2y, dvsy));
            dvsz = f2_fma(gt, d1jz, f2_fma(cu_vs, u2z, dvsz));
            fr2 = f2_fma(dgt, d1vi, f2_fma(dgl, f2_mul(vui, d1ui), f2_fma(f2_neg(dgd), f2_mul(dmd_j, vui), fr2)));
            const float2 a2_ji = f2_mul(gl, vui);
            gx2 = f2_fma(cu_vs, vxi, f2_fma(a2_ji, d1jx, gx2));
            gy2 = f2_fma(cu_vs, vyi, f2_fma(a2_ji, d1jy, gy2));
            gz2 = f2_fma(cu_vs, vzi, f2_fma(a2_ji, d1jz, gz2));
        }
    }
    fr_out = fr2.x + fr2.y;
    gx_out = gx2.x + gx2.y;
    gy_out = gy2.x + gy2.y;
    gz_out = gz2.x + gz2.y;
}

// =========================================================================
// KERNEL 3: ZERO-ATOMIC Symmetric-Gather A3 Backward (V13-4: float2 FFMA2 + 7 blk/SM!)
// sW[24] (float2-aligned) + per-thread atom-i state sI[14][128] in smem (7.2 KB, 0 bank conflicts)
// =========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
#define WS_A3B_MINB (DM_FP16 ? ((TL_ONLY && CV_V == 1) ? 8 : ((R2 && TL_ONLY) ? 7 : 6)) : 4)
#else
#define WS_A3B_MINB (DM_FP16 ? ((TL_ONLY && CV_V == 1) ? 8 : 7) : 4)
#endif
template <int DM_FP16, bool R2 = false, bool TL_ONLY = false, int CV_V = 2>
__global__ void __launch_bounds__(128, WS_A3B_MINB) k_ws_a3_bwd(
    int Np, const int* __restrict__ orig_of,
    const int* __restrict__ w_off2, const float4* __restrict__ vec_ws2,
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ dM_ab, const uint32_t* __restrict__ dM_z, const float* __restrict__ dM32,
    WsWeights W,
    const float* __restrict__ Fzs,
    uint4* __restrict__ dSend_q, uint32_t* __restrict__ dSend_vz, float* __restrict__ F) {
    constexpr bool PACK16 = (DM_FP16 != 0 && TL_ONLY && CV_V == 1);
    constexpr int SI_BASE = TL_ONLY ? ((CV_V == 1) ? 8 : 10) : 14;
    constexpr bool SPILL_PI = (kWsE4 && DM_FP16 != 0 && !PACK16);
    __shared__ __align__(8) float sW[24];
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ uint32_t sI[DM_FP16 ? (SPILL_PI ? (SI_BASE + 3) : SI_BASE) : 1][DM_FP16 ? 128 : 1];  // [slot][tid]: 0 bank conflicts!
    const int tid = threadIdx.x;
    if constexpr (kWsE4) { if (tid < 32) sSh[tid] = W.sh[tid]; }
    if (tid < 8)       sW[tid] = W.W2[tid];
    else if (tid < 12) sW[tid] = (!TL_ONLY && W.Wvd) ? W.Wvd[tid - 8] : 0.0f;
    else if (tid < 16) sW[tid] = W.Wvt[tid - 12];
    else if (tid < 20) sW[tid] = W.Wvl[tid - 16];
    else if (tid < 24) sW[tid] = (!TL_ONLY && W.Wvg) ? W.Wvg[tid - 20] : 0.0f;
    __syncthreads();
    const float2* sW2 = reinterpret_cast<const float2*>(sW);

    const int i = blockIdx.x * 128 + tid;
    if (i >= Np || orig_of[i] < 0) return;
    [[maybe_unused]] const int zt_cap = (kWsStoCap && W.sto_cap) ? (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + i).w) : W.zs[i]) : 0;
    const int w = i >> 5, lane = i & 31;

    uint4 si_q = __ldg(send_q + i);
    uint32_t si_vz = PACK16 ? 0u : __ldg(send_vz + i);
    float4 pi_reg = make_float4(0,0,0,0);
    if constexpr (kWsE4) pi_reg = __ldg(W.pos_s + i);
    if constexpr (DM_FP16) {
        if constexpr (PACK16) {
            const uint4 mi0 = __ldg(dM_ab + i);
            sI[0][tid] = si_q.x; sI[1][tid] = si_q.y; sI[2][tid] = si_q.z; sI[3][tid] = si_q.w;
            sI[4][tid] = mi0.x;  sI[5][tid] = mi0.y;  sI[6][tid] = mi0.z;  sI[7][tid] = mi0.w;
        } else {
            sI[0][tid] = si_q.x; sI[1][tid] = si_q.y; sI[2][tid] = si_q.z; sI[3][tid] = si_q.w; sI[4][tid] = si_vz;
            if constexpr (TL_ONLY) {
                const uint4 mi0 = __ldg(dM_ab + i);
                sI[5][tid] = mi0.x; sI[6][tid] = mi0.y; sI[7][tid] = mi0.z; sI[8][tid] = mi0.w;
                if constexpr (CV_V == 2) sI[9][tid] = __ldg(dM_z + i);
            } else {
                const uint4 mi0 = __ldg(dM_ab + (size_t)2 * i);
                const uint4 mi1 = __ldg(dM_ab + (size_t)2 * i + 1);
                const uint32_t mi2 = __ldg(dM_z + i);
                sI[5][tid]  = mi0.x;  sI[6][tid]  = mi0.y;  sI[7][tid]  = mi0.z;  sI[8][tid]  = mi0.w;
                sI[9][tid]  = mi1.x;  sI[10][tid] = mi1.y;  sI[11][tid] = mi1.z;  sI[12][tid] = mi1.w;  sI[13][tid] = mi2;
            }
        }
        if constexpr (SPILL_PI) {
            sI[SI_BASE + 0][tid] = __float_as_uint(pi_reg.x);
            sI[SI_BASE + 1][tid] = __float_as_uint(pi_reg.y);
            sI[SI_BASE + 2][tid] = __float_as_uint(pi_reg.z);
        }
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float2 dsm01 = make_float2(0.0f, 0.0f), dsm23 = make_float2(0.0f, 0.0f);
    float2 dvsx = make_float2(0.0f, 0.0f), dvsy = make_float2(0.0f, 0.0f), dvsz = make_float2(0.0f, 0.0f);
    float dsm[4] = {}, dvs[3][2] = {};
    const int e0 = w_off2[2 * w], e1 = w_off2[2 * w + 1];
#pragma unroll 1
    for (int r = e0; r < e1; ++r) {
        int j; float vx, vy, vz;
        const float4 pi_cur = SPILL_PI
            ? make_float4(__uint_as_float(sI[SI_BASE + 0][tid]), __uint_as_float(sI[SI_BASE + 1][tid]), __uint_as_float(sI[SI_BASE + 2][tid]), 0.0f)
            : pi_reg;
        if (!ws_load_edge<kWsE4>(vec_ws2, W.eid2, (size_t)r * 32 + lane, pi_cur, W.pos_s, sSh, j, vx, vy, vz)) continue;
        [[maybe_unused]] float cap_r = 0.0f;
        if constexpr (kWsStoCap) if (W.sto_cap) {
            float r2c = vx * vx + vy * vy + vz * vz;
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_fwd(zt_cap, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
        }
        float ir, ux, uy, uz, phi[2], dphi[2];
        if (!ws_edge_geo<2, true, R2, true>(vx, vy, vz, W.rc2, W.irc2, W.ron2, W.iwid2, W.s_on2, W.isw2, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
        float fr = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;

        if constexpr (DM_FP16) {
            ws_a3_bwd_edge_fp16<false, TL_ONLY, CV_V>(tid, j, sW2, sI, send_q, send_vz, dM_ab, dM_z, ux, uy, uz, phi, dphi,
                                dsm01, dsm23, dvsx, dvsy, dvsz, fr, gx, gy, gz);
        } else {
            const uint4 sj_q = __ldg(send_q + j);
            const uint32_t sj_vz = __ldg(send_vz + j);
            const float* pi = dM32 + (size_t)i * 18;
            const float* pj = dM32 + (size_t)j * 18;
            float xmi[4], xmj[4], vxi[2], vyi[2], vzi[2], vxj[2], vyj[2], vzj[2];
            unp_h2(si_q.x, xmi[0], xmi[1]); unp_h2(si_q.y, xmi[2], xmi[3]);
            unp_h2(si_q.z, vxi[0], vxi[1]); unp_h2(si_q.w, vyi[0], vyi[1]); unp_h2(si_vz, vzi[0], vzi[1]);
            unp_h2(sj_q.x, xmj[0], xmj[1]); unp_h2(sj_q.y, xmj[2], xmj[3]);
            unp_h2(sj_q.z, vxj[0], vxj[1]); unp_h2(sj_q.w, vyj[0], vyj[1]); unp_h2(sj_vz, vzj[0], vzj[1]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float gs  = fmaf(sW[4 + c], phi[1],  sW[c] * phi[0]);
                const float dgs = fmaf(sW[4 + c], dphi[1], sW[c] * dphi[0]);
                const float dmi = __ldg(pi + c), dmj = __ldg(pj + c);
                dsm[c] = fmaf(dmj, gs, dsm[c]);
                fr = fmaf(dgs, dmi * xmj[c] + dmj * xmi[c], fr);
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float gd = fmaf(sW[10 + k], phi[1], sW[8  + k] * phi[0]), dgd = fmaf(sW[10 + k], dphi[1], sW[8  + k] * dphi[0]);
                const float gt = fmaf(sW[14 + k], phi[1], sW[12 + k] * phi[0]), dgt = fmaf(sW[14 + k], dphi[1], sW[12 + k] * dphi[0]);
                const float gl = fmaf(sW[18 + k], phi[1], sW[16 + k] * phi[0]), dgl = fmaf(sW[18 + k], dphi[1], sW[16 + k] * dphi[0]);
                const float gg = fmaf(sW[22 + k], phi[1], sW[20 + k] * phi[0]), dgg = fmaf(sW[22 + k], dphi[1], sW[20 + k] * dphi[0]);
                const float dmd_i = __ldg(pi + 4 + k), dmd_j = __ldg(pj + 4 + k);
                const float d1ix = __ldg(pi + 6 + k), d1iy = __ldg(pi + 8 + k), d1iz = __ldg(pi + 10 + k);
                const float d2ix = __ldg(pi + 12 + k), d2iy = __ldg(pi + 14 + k), d2iz = __ldg(pi + 16 + k);
                const float d1jx = __ldg(pj + 6 + k), d1jy = __ldg(pj + 8 + k), d1jz = __ldg(pj + 10 + k);
                const float d2jx = __ldg(pj + 12 + k), d2jy = __ldg(pj + 14 + k), d2jz = __ldg(pj + 16 + k);
                const float vuj  = vxj[k] * ux + vyj[k] * uy + vzj[k] * uz;
                const float d1uj = d1ix * ux + d1iy * uy + d1iz * uz;
                const float d2uj = d2ix * ux + d2iy * uy + d2iz * uz;
                const float d1vj = d1ix * vxj[k] + d1iy * vyj[k] + d1iz * vzj[k];
                const float vui  = vxi[k] * ux + vyi[k] * uy + vzi[k] * uz;
                const float d1ui = d1jx * ux + d1jy * uy + d1jz * uz;
                const float d2ui = d2jx * ux + d2jy * uy + d2jz * uz;
                const float d1vi = d1jx * vxi[k] + d1jy * vyi[k] + d1jz * vzi[k];
                dsm[k] = fmaf(-gg, d2ui, dsm[k]);
                const float cu_vs = fmaf(gl, d1ui, -dmd_j * gd);
                dvs[0][k] = fmaf(gt, d1jx, fmaf(cu_vs, ux, dvs[0][k]));
                dvs[1][k] = fmaf(gt, d1jy, fmaf(cu_vs, uy, dvs[1][k]));
                dvs[2][k] = fmaf(gt, d1jz, fmaf(cu_vs, uz, dvs[2][k]));
                fr += dgt * (d1vj + d1vi) + dgl * (vuj * d1uj + vui * d1ui)
                    + dgd * (dmd_i * vuj - dmd_j * vui) + dgg * (xmj[k] * d2uj - xmi[k] * d2ui);
                const float a1_ij = dmd_i * gd + gl * d1uj, a2_ij = gl * vuj, a3_ij = gg * xmj[k];
                const float a1_ji = gl * d1ui - dmd_j * gd, a2_ji = gl * vui, a3_ji = -gg * xmi[k];
                gx += a1_ij * vxj[k] + a2_ij * d1ix + a3_ij * d2ix + a1_ji * vxi[k] + a2_ji * d1jx + a3_ji * d2jx;
                gy += a1_ij * vyj[k] + a2_ij * d1iy + a3_ij * d2iy + a1_ji * vyi[k] + a2_ji * d1jy + a3_ji * d2jy;
                gz += a1_ij * vzj[k] + a2_ij * d1iz + a3_ij * d2iz + a1_ji * vzi[k] + a2_ji * d1jz + a3_ji * d2jz;
            }
        }
        float efx, efy, efz;
        if constexpr (R2) {
            efx = -ir * gx - fr * ux;
            efy = -ir * gy - fr * uy;
            efz = -ir * gz - fr * uz;
        } else {
            const float sl = ux * gx + uy * gy + uz * gz;
            const float cu = fr - ir * sl;
            efx = -ir * gx - cu * ux;
            efy = -ir * gy - cu * uy;
            efz = -ir * gz - cu * uz;
        }
        if constexpr (kWsStoCap) if (cap_r > 0.0f) {
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_bwd(zt_cap, sj_c, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
        }
        fx += efx; fy += efy; fz += efz;
    }
    F[3 * i + 0] = Fzs[3 * i + 0] + fx; F[3 * i + 1] = Fzs[3 * i + 1] + fy; F[3 * i + 2] = Fzs[3 * i + 2] + fz;
    if constexpr (DM_FP16) {
        dSend_q[i]  = make_uint4(pk_h2(dsm01.x, dsm01.y), pk_h2(dsm23.x, dsm23.y),
                                 pk_h2(dvsx.x, (CV_V == 2) ? dvsx.y : 0.0f),
                                 pk_h2(dvsy.x, (CV_V == 2) ? dvsy.y : 0.0f));
        dSend_vz[i] = pk_h2(dvsz.x, (CV_V == 2) ? dvsz.y : 0.0f);
    } else {
        dSend_q[i]  = make_uint4(pk_h2(dsm[0], dsm[1]), pk_h2(dsm[2], dsm[3]), pk_h2(dvs[0][0], dvs[0][1]), pk_h2(dvs[1][0], dvs[1][1]));
        dSend_vz[i] = pk_h2(dvs[2][0], dvs[2][1]);
    }
}

// =========================================================================
// V5/V13-4 FUSED KERNEL 3+4 (L=1, B2-V, DM_FP16=1): A3 Backward + L1 dG in ONE pass!
// Eliminates dSend_q/dSend_vz global roundtrip + 1 kernel launch + FP16 quantization on dSend!
// V13-4: Uses ws_a3_bwd_edge_fp16 (removes double-LDS h2_lane, adds float2 FFMA2 + sW2[12]!)
// =========================================================================
#ifdef LOUPT_WS_SPILL_FIX
#define WS_A3BDG_MINB ((C == 8) ? ((DG_MODE > 0) ? 5 : 4) : 2)
#else
#define WS_A3BDG_MINB ((C == 8) ? ((DG_MODE > 0) ? 5 : 4) : 3)
#endif
template <int FC, int SP, int C0, int C, int K2, int H, int DG_MODE, bool R2 = false, bool TL_ONLY = false, int CV_V = 2>
__global__ void __launch_bounds__(128, WS_A3BDG_MINB) k_ws_a3_bwd_dg_l1(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off2, const float4* __restrict__ vec_ws2,
    const uint4* __restrict__ send_q, const uint32_t* __restrict__ send_vz,
    const uint4* __restrict__ dM_ab, const uint32_t* __restrict__ dM_z,
    const uint4* __restrict__ Sd16, const uint4* __restrict__ dHh16,
    const uint4* __restrict__ dVr16, const uint4* __restrict__ PQ16,
    WsWeights W, const float* __restrict__ Fzs,
    float* __restrict__ F,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    constexpr int SNc = FC * 4, DIN = C + K2, HB = H / 8;
    constexpr bool PACK16 = (TL_ONLY && CV_V == 1);
    constexpr int SI_BASE = TL_ONLY ? ((CV_V == 1) ? 8 : 10) : 14;
    __shared__ __align__(8) float sW[24];
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ uint32_t sI[kWsE4 ? (SI_BASE + 3) : SI_BASE][128];
    __shared__ float sC0[SNc * C], sC1[SNc * 2 * K2], sC1V[SNc * 4], sW1[DIN * H], sWx[4 * H];
    const int tid = threadIdx.x, zt = blk_z[blockIdx.x];
    if constexpr (kWsE4) { if (tid < 32) sSh[tid] = W.sh[tid]; }
    if (tid < 8)       sW[tid] = W.W2[tid];
    else if (tid < 12) sW[tid] = (!TL_ONLY && W.Wvd) ? W.Wvd[tid - 8] : 0.0f;
    else if (tid < 16) sW[tid] = W.Wvt[tid - 12];
    else if (tid < 20) sW[tid] = W.Wvl[tid - 16];
    else if (tid < 24) sW[tid] = (!TL_ONLY && W.Wvg) ? W.Wvg[tid - 20] : 0.0f;
    {
        const float* c0p = W.C1_0 + (size_t)zt * SNc * C;
        for (int k = tid; k < SNc * C; k += 128) sC0[k] = c0p[k];
        const float* c1p = W.C1F_1 + (size_t)zt * SNc * 2 * K2;
        for (int k = tid; k < SNc * 2 * K2; k += 128) sC1[k] = c1p[k];
        const float* cvp = W.C1V + (size_t)zt * SNc * 4;
        for (int k = tid; k < SNc * 4; k += 128) sC1V[k] = cvp[k];
        for (int k = tid; k < DIN * H; k += 128) sW1[k] = W.W1[k];
        for (int k = tid; k < 4 * H; k += 128) sWx[k] = W.Wx[k];
    }
    __syncthreads();
    const float2* sW2 = reinterpret_cast<const float2*>(sW);

    const int i = blockIdx.x * 128 + tid;
    if (i >= Np || orig_of[i] < 0) return;
    [[maybe_unused]] const int zt_cap = (kWsStoCap && W.sto_cap) ? (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + i).w) : W.zs[i]) : 0;
    const int w = i >> 5, lane = i & 31;

    {
        const uint4 si_q = __ldg(send_q + i);
        if constexpr (PACK16) {
            const uint4 mi0 = __ldg(dM_ab + i);
            sI[0][tid] = si_q.x; sI[1][tid] = si_q.y; sI[2][tid] = si_q.z; sI[3][tid] = si_q.w;
            sI[4][tid] = mi0.x;  sI[5][tid] = mi0.y;  sI[6][tid] = mi0.z;  sI[7][tid] = mi0.w;
        } else {
            const uint32_t si_vz = __ldg(send_vz + i);
            sI[0][tid] = si_q.x; sI[1][tid] = si_q.y; sI[2][tid] = si_q.z; sI[3][tid] = si_q.w; sI[4][tid] = si_vz;
            if constexpr (TL_ONLY) {
                const uint4 mi0 = __ldg(dM_ab + i);
                sI[5][tid] = mi0.x; sI[6][tid] = mi0.y; sI[7][tid] = mi0.z; sI[8][tid] = mi0.w;
                if constexpr (CV_V == 2) sI[9][tid] = __ldg(dM_z + i);
            } else {
                const uint4 mi0 = __ldg(dM_ab + (size_t)2 * i);
                const uint4 mi1 = __ldg(dM_ab + (size_t)2 * i + 1);
                const uint32_t mi2 = __ldg(dM_z + i);
                sI[5][tid]  = mi0.x;  sI[6][tid]  = mi0.y;  sI[7][tid]  = mi0.z;  sI[8][tid]  = mi0.w;
                sI[9][tid]  = mi1.x;  sI[10][tid] = mi1.y;  sI[11][tid] = mi1.z;  sI[12][tid] = mi1.w;  sI[13][tid] = mi2;
            }
        }
        if constexpr (kWsE4) {
            const float4 pi = __ldg(W.pos_s + i);
            sI[SI_BASE + 0][tid] = __float_as_uint(pi.x);
            sI[SI_BASE + 1][tid] = __float_as_uint(pi.y);
            sI[SI_BASE + 2][tid] = __float_as_uint(pi.z);
        }
    }

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float2 dsm01 = make_float2(0.0f, 0.0f), dsm23 = make_float2(0.0f, 0.0f);
    float2 dvsx = make_float2(0.0f, 0.0f), dvsy = make_float2(0.0f, 0.0f), dvsz = make_float2(0.0f, 0.0f);
    const int e0 = w_off2[2 * w], e1 = w_off2[2 * w + 1];
#pragma unroll 1
    for (int r = e0; r < e1; ++r) {
        int j; float vx, vy, vz;
        const float4 pi_cur = kWsE4
            ? make_float4(__uint_as_float(sI[SI_BASE + 0][tid]), __uint_as_float(sI[SI_BASE + 1][tid]), __uint_as_float(sI[SI_BASE + 2][tid]), 0.0f)
            : make_float4(0,0,0,0);
        if (!ws_load_edge<kWsE4>(vec_ws2, W.eid2, (size_t)r * 32 + lane, pi_cur, W.pos_s, sSh, j, vx, vy, vz)) continue;
        [[maybe_unused]] float cap_r = 0.0f;
        if constexpr (kWsStoCap) if (W.sto_cap) {
            float r2c = vx * vx + vy * vy + vz * vz;
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_fwd(zt_cap, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
        }
        float ir, ux, uy, uz, phi[2], dphi[2];
        if (!ws_edge_geo<2, true, R2, true>(vx, vy, vz, W.rc2, W.irc2, W.ron2, W.iwid2, W.s_on2, W.isw2, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
        float fr, gx, gy, gz;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
        ws_a3_bwd_edge_fp16<false, TL_ONLY, CV_V>(tid, j, sW2, sI, send_q, send_vz, dM_ab, dM_z, ux, uy, uz, phi, dphi,
                                   dsm01, dsm23, dvsx, dvsy, dvsz, fr, gx, gy, gz);
#else
        ws_a3_bwd_edge_fp16<true, TL_ONLY, CV_V>(tid, j, sW2, sI, send_q, send_vz, dM_ab, dM_z, ux, uy, uz, phi, dphi,
                                  dsm01, dsm23, dvsx, dvsy, dvsz, fr, gx, gy, gz);
#endif
        float efx, efy, efz;
        if constexpr (R2) {
            efx = -ir * gx - fr * ux;
            efy = -ir * gy - fr * uy;
            efz = -ir * gz - fr * uz;
        } else {
            const float sl = ux * gx + uy * gy + uz * gz;
            const float cu = fr - ir * sl;
            efx = -ir * gx - cu * ux;
            efy = -ir * gy - cu * uy;
            efz = -ir * gz - cu * uz;
        }
        if constexpr (kWsStoCap) if (cap_r > 0.0f) {
            const int sj_c = kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j];
            ws_sto_cap_bwd(zt_cap, sj_c, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
        }
        fx += efx; fy += efy; fz += efz;
    }
    F[3 * i + 0] = Fzs[3 * i + 0] + fx; F[3 * i + 1] = Fzs[3 * i + 1] + fy; F[3 * i + 2] = Fzs[3 * i + 2] + fz;
    const float dsm[4] = {dsm01.x, dsm01.y, dsm23.x, dsm23.y};
    const float dvs[3][2] = {{dvsx.x, dvsx.y}, {dvsy.x, dvsy.y}, {dvsz.x, dvsz.y}};

    // Fused L1 dG tail directly from register-resident dsm[4], dvs[3][2] (0 dSend global traffic!)
    float dvr[3][2], dvr2[3][2] = {};
    {
        const uint4 dvr_u = __ldg(dVr16 + i);
        unp_h2(dvr_u.x, dvr[0][0], dvr[0][1]);
        unp_h2(dvr_u.y, dvr[1][0], dvr[1][1]);
        unp_h2(dvr_u.z, dvr[2][0], dvr[2][1]);
        if (W.C1Vr2) {
            const uint4 dvr2_u = __ldg(dVr16 + (size_t)Np + i);
            unp_h2(dvr2_u.x, dvr2[0][0], dvr2[0][1]);
            unp_h2(dvr2_u.y, dvr2[1][0], dvr2[1][1]);
            unp_h2(dvr2_u.z, dvr2[2][0], dvr2[2][1]);
        }
    }
    float df[DIN] = {};
#pragma unroll 1
    for (int hb = 0; hb < HB; ++hb) {
        const uint4 sdu = __ldg(Sd16 + (size_t)hb * Np + i);
        const uint4 dhu = __ldg(dHh16 + (size_t)hb * Np + i);
        float sd8[8], da8[8];
        unp_h2(sdu.x, sd8[0], sd8[1]); unp_h2(sdu.y, sd8[2], sd8[3]);
        unp_h2(sdu.z, sd8[4], sd8[5]); unp_h2(sdu.w, sd8[6], sd8[7]);
        unp_h2(dhu.x, da8[0], da8[1]); unp_h2(dhu.y, da8[2], da8[3]);
        unp_h2(dhu.z, da8[4], da8[5]); unp_h2(dhu.w, da8[6], da8[7]);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int h = hb * 8 + q;
            float dh = da8[q];
#pragma unroll
            for (int c = 0; c < 4; ++c) dh = fmaf(dsm[c], sWx[c * H + h], dh);
            const float dz = dh * sd8[q];
#pragma unroll
            for (int d = 0; d < DIN; ++d) df[d] = fmaf(dz, sW1[d * H + h], df[d]);
        }
    }
    float dP[3][K2], dQ[3][K2];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        float P[K2], Q[K2];
        if constexpr (K2 == 8) {
            const uint4 up = __ldg(PQ16 + (size_t)(2 * m + 0) * Np + i), uq = __ldg(PQ16 + (size_t)(2 * m + 1) * Np + i);
            unp_h2(up.x, P[0], P[1]); unp_h2(up.y, P[2], P[3]); unp_h2(up.z, P[4], P[5]); unp_h2(up.w, P[6], P[7]);
            unp_h2(uq.x, Q[0], Q[1]); unp_h2(uq.y, Q[2], Q[3]); unp_h2(uq.z, Q[4], Q[5]); unp_h2(uq.w, Q[6], Q[7]);
        } else {
            const uint4 u = __ldg(PQ16 + (size_t)m * Np + i);
            unp_h2(u.x, P[0], P[1]); unp_h2(u.y, P[2], P[3]); unp_h2(u.z, Q[0], Q[1]); unp_h2(u.w, Q[2], Q[3]);
        }
#pragma unroll
        for (int c = 0; c < K2; ++c) { dP[m][c] = df[C + c] * Q[c]; dQ[m][c] = df[C + c] * P[c]; }
    }
    for (int fc = 0; fc < FC; ++fc) {
        float dg[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int row = fc * 4 + n;
            float v0 = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) v0 = fmaf(df[c], sC0[row * C + c], v0);
            dg[0][n] = v0;
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                float vm = dvs[m][0] * sC1V[row * 4 + 0] + dvs[m][1] * sC1V[row * 4 + 1]
                         + dvr[m][0] * sC1V[row * 4 + 2] + dvr[m][1] * sC1V[row * 4 + 3];
                if (W.C1Vr2) {
                    const float* c2p = W.C1Vr2 + ((size_t)zt * SNc + row) * 2;
                    vm = fmaf(dvr2[m][0], __ldg(c2p + 0), fmaf(dvr2[m][1], __ldg(c2p + 1), vm));
                }
#pragma unroll
                for (int c = 0; c < K2; ++c)
                    vm = fmaf(dP[m][c], sC1[row * 2 * K2 + c], fmaf(dQ[m][c], sC1[row * 2 * K2 + K2 + c], vm));
                dg[1 + m][n] = vm;
            }
        }
        auto store_dg = [&](size_t idx, float4* f32p, uint4* u16p) {
            if constexpr (DG_MODE == 0) {
                f32p[idx * 4 + 0] = make_float4(dg[0][0], dg[0][1], dg[0][2], dg[0][3]);
                f32p[idx * 4 + 1] = make_float4(dg[1][0], dg[1][1], dg[1][2], dg[1][3]);
                f32p[idx * 4 + 2] = make_float4(dg[2][0], dg[2][1], dg[2][2], dg[2][3]);
                f32p[idx * 4 + 3] = make_float4(dg[3][0], dg[3][1], dg[3][2], dg[3][3]);
            } else if constexpr (DG_MODE == 1) {
                u16p[idx * 2 + 0] = make_uint4(pk_h2(dg[0][0],dg[0][1]), pk_h2(dg[0][2],dg[0][3]),
                                               pk_h2(dg[1][0],dg[1][1]), pk_h2(dg[1][2],dg[1][3]));
                u16p[idx * 2 + 1] = make_uint4(pk_h2(dg[2][0],dg[2][1]), pk_h2(dg[2][2],dg[2][3]),
                                               pk_h2(dg[3][0],dg[3][1]), pk_h2(dg[3][2],dg[3][3]));
            } else {
                u16p[idx * 2 + 0] = make_uint4(pk_bf2(dg[0][0],dg[0][1]), pk_bf2(dg[0][2],dg[0][3]),
                                               pk_bf2(dg[1][0],dg[1][1]), pk_bf2(dg[1][2],dg[1][3]));
                u16p[idx * 2 + 1] = make_uint4(pk_bf2(dg[2][0],dg[2][1]), pk_bf2(dg[2][2],dg[2][3]),
                                               pk_bf2(dg[3][0],dg[3][1]), pk_bf2(dg[3][2],dg[3][3]));
            }
        };
        if (fc < SP) store_dg((size_t)fc * Np + i, dG_sp_f32, dG_sp_16);
        else         store_dg((size_t)i * C0 + (fc - SP), dG_c0_f32, dG_c0_16);
    }
    if constexpr (C0 == 1) {
        if (W.l0vec) {
            float dgv[4][4];
            const float* cv0 = W.C1v_0 + (size_t)zt * 4 * C;
            const float* cv1 = W.C1vF_1 + (size_t)zt * 4 * (2 * K2);
            const float* cvv = W.C1vV + (size_t)zt * 4 * 4;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float v0 = 0.0f;
#pragma unroll
                for (int c = 0; c < C; ++c) v0 = fmaf(df[c], __ldg(cv0 + n * C + c), v0);
                dgv[0][n] = v0;
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    float vm = dvs[m][0] * __ldg(cvv + n * 4 + 0) + dvs[m][1] * __ldg(cvv + n * 4 + 1)
                             + dvr[m][0] * __ldg(cvv + n * 4 + 2) + dvr[m][1] * __ldg(cvv + n * 4 + 3);
#pragma unroll
                    for (int c = 0; c < K2; ++c)
                        vm = fmaf(dP[m][c], __ldg(cv1 + n * 2 * K2 + c), fmaf(dQ[m][c], __ldg(cv1 + n * 2 * K2 + K2 + c), vm));
                    dgv[1 + m][n] = vm;
                }
            }
            if constexpr (DG_MODE == 0) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    W.dGvx_f[(size_t)i * 4 + s] = make_float4(dgv[s][0], dgv[s][1], dgv[s][2], dgv[s][3]);
            } else {
                W.dGvx_16[(size_t)i * 2 + 0] = make_uint4(pk_h2(dgv[0][0], dgv[0][1]), pk_h2(dgv[0][2], dgv[0][3]),
                                                          pk_h2(dgv[1][0], dgv[1][1]), pk_h2(dgv[1][2], dgv[1][3]));
                W.dGvx_16[(size_t)i * 2 + 1] = make_uint4(pk_h2(dgv[2][0], dgv[2][1]), pk_h2(dgv[2][2], dgv[2][3]),
                                                          pk_h2(dgv[3][0], dgv[3][1]), pk_h2(dgv[3][2], dgv[3][3]));
            }
        }
    }
}

// =========================================================================
// KERNEL 4 (L = 1, 2-Layer or B2-P): Atom-Only L1 MLP bwd -> dG (0 edge reads, ~48 regs!)
// =========================================================================
template <int FC, int SP, int C0, int C, int K2, int H, int DG_MODE, int B2P_CM = 0, bool L1_GRAM = false>
__global__ void __launch_bounds__(128) k_ws_l1_dG(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const uint4* __restrict__ Sd16, const uint4* __restrict__ dHh16,
    const uint4* __restrict__ dSend_q, const uint32_t* __restrict__ dSend_vz, const uint4* __restrict__ dVr16,
    const float* __restrict__ sw_in, const float* __restrict__ dXm_in,
    const uint4* __restrict__ PQ16,
    WsWeights W,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    constexpr int SNc = FC * 4, DIN = C + (L1_GRAM ? (K2 * (K2 + 1) / 2) : K2), K2C = L1_GRAM ? K2 : (2 * K2), HB = H / 8;
    constexpr int WX_M = (B2P_CM > 0) ? B2P_CM : 4;
    __shared__ float sC0[SNc * C], sC1[SNc * K2C], sC1V[(B2P_CM > 0) ? 1 : (SNc * 4)];
    __shared__ float sW1[DIN * H], sWx[WX_M * H], sU1[(B2P_CM > 0) ? H : 1];
    const int tid = threadIdx.x, zt = blk_z[blockIdx.x];
    {
        const float* c0p = W.C1_0 + (size_t)zt * SNc * C;
        for (int k = tid; k < SNc * C; k += 128) sC0[k] = c0p[k];
        const float* c1p = W.C1F_1 + (size_t)zt * SNc * K2C;
        for (int k = tid; k < SNc * K2C; k += 128) sC1[k] = c1p[k];
        if constexpr (B2P_CM == 0) {
            const float* cvp = W.C1V + (size_t)zt * SNc * 4;
            for (int k = tid; k < SNc * 4; k += 128) sC1V[k] = cvp[k];
        } else {
            if (tid < H) sU1[tid] = W.u1[zt * H + tid];
        }
        for (int k = tid; k < DIN * H; k += 128) sW1[k] = W.W1[k];
        for (int k = tid; k < WX_M * H; k += 128) sWx[k] = W.Wx[k];
    }
    __syncthreads();

    const int i = blockIdx.x * 128 + tid;
    if (i >= Np || orig_of[i] < 0) return;

    float dsm[WX_M], dvs[3][2] = {}, dvr[3][2] = {}, dvr2[3][2] = {};
    float sc_sw = 0.0f;
    if constexpr (B2P_CM == 0) {
        const uint4 dsq = __ldg(dSend_q + i);
        const uint32_t dsvz = __ldg(dSend_vz + i);
        const uint4 dvr_u = __ldg(dVr16 + i);
        unp_h2(dsq.x, dsm[0], dsm[1]); unp_h2(dsq.y, dsm[2], dsm[3]);
        unp_h2(dsq.z, dvs[0][0], dvs[0][1]); unp_h2(dsq.w, dvs[1][0], dvs[1][1]); unp_h2(dsvz, dvs[2][0], dvs[2][1]);
        unp_h2(dvr_u.x, dvr[0][0], dvr[0][1]); unp_h2(dvr_u.y, dvr[1][0], dvr[1][1]); unp_h2(dvr_u.z, dvr[2][0], dvr[2][1]);
        if (W.C1Vr2) {
            const uint4 dvr2_u = __ldg(dVr16 + (size_t)Np + i);
            unp_h2(dvr2_u.x, dvr2[0][0], dvr2[0][1]);
            unp_h2(dvr2_u.y, dvr2[1][0], dvr2[1][1]);
            unp_h2(dvr2_u.z, dvr2[2][0], dvr2[2][1]);
        }
    } else {
        sc_sw = W.scale * __ldg(sw_in + i);
#pragma unroll
        for (int c = 0; c < B2P_CM; ++c) dsm[c] = __ldg(dXm_in + (size_t)i * B2P_CM + c);
    }

    float df[DIN] = {};
#pragma unroll 1
    for (int hb = 0; hb < HB; ++hb) {
        const uint4 sdu = __ldg(Sd16 + (size_t)hb * Np + i);
        float sd8[8], da8[8] = {};
        unp_h2(sdu.x, sd8[0], sd8[1]); unp_h2(sdu.y, sd8[2], sd8[3]);
        unp_h2(sdu.z, sd8[4], sd8[5]); unp_h2(sdu.w, sd8[6], sd8[7]);
        if constexpr (B2P_CM == 0) {
            const uint4 dhu = __ldg(dHh16 + (size_t)hb * Np + i);
            unp_h2(dhu.x, da8[0], da8[1]); unp_h2(dhu.y, da8[2], da8[3]);
            unp_h2(dhu.z, da8[4], da8[5]); unp_h2(dhu.w, da8[6], da8[7]);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int h = hb * 8 + q;
            float dh = (B2P_CM > 0) ? (sc_sw * sU1[h]) : da8[q];
#pragma unroll
            for (int c = 0; c < WX_M; ++c) dh = fmaf(dsm[c], sWx[c * H + h], dh);
            const float dz = dh * sd8[q];
#pragma unroll
            for (int d = 0; d < DIN; ++d) df[d] = fmaf(dz, sW1[d * H + h], df[d]);
        }
    }

    float dP[3][K2], dQ[3][L1_GRAM ? 1 : K2];
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        if constexpr (L1_GRAM) {
            float P[K2];
            const uint4 u = __ldg(PQ16 + (size_t)m * Np + i);
            unp_h2(u.x, P[0], P[1]); unp_h2(u.y, P[2], P[3]);
            if constexpr (K2 >= 6) unp_h2(u.z, P[4], P[5]);
            if constexpr (K2 == 8) unp_h2(u.w, P[6], P[7]);
#pragma unroll
            for (int c = 0; c < K2; ++c) dP[m][c] = 0.0f;
            int gidx = 0;
#pragma unroll
            for (int a = 0; a < K2; ++a)
#pragma unroll
                for (int b = a; b < K2; ++b, ++gidx) {
                    const float dfg = df[C + gidx];
                    dP[m][a] = fmaf(dfg, P[b], dP[m][a]);
                    dP[m][b] = fmaf(dfg, P[a], dP[m][b]);
                }
        } else {
            float P[K2], Q[K2];
            if constexpr (K2 == 8) {
                const uint4 up = __ldg(PQ16 + (size_t)(2 * m + 0) * Np + i), uq = __ldg(PQ16 + (size_t)(2 * m + 1) * Np + i);
                unp_h2(up.x, P[0], P[1]); unp_h2(up.y, P[2], P[3]); unp_h2(up.z, P[4], P[5]); unp_h2(up.w, P[6], P[7]);
                unp_h2(uq.x, Q[0], Q[1]); unp_h2(uq.y, Q[2], Q[3]); unp_h2(uq.z, Q[4], Q[5]); unp_h2(uq.w, Q[6], Q[7]);
            } else {
                const uint4 u = __ldg(PQ16 + (size_t)m * Np + i);
                unp_h2(u.x, P[0], P[1]); unp_h2(u.y, P[2], P[3]); unp_h2(u.z, Q[0], Q[1]); unp_h2(u.w, Q[2], Q[3]);
            }
#pragma unroll
            for (int c = 0; c < K2; ++c) {
                dP[m][c] = df[C + c] * Q[c];
                dQ[m][c] = df[C + c] * P[c];
            }
        }
    }

    for (int fc = 0; fc < FC; ++fc) {
        float dg[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int row = fc * 4 + n;
            float v0 = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c) v0 = fmaf(df[c], sC0[row * C + c], v0);
            dg[0][n] = v0;
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                float vm = 0.0f;
                if constexpr (B2P_CM == 0) {
                    vm = dvs[m][0] * sC1V[row * 4 + 0] + dvs[m][1] * sC1V[row * 4 + 1]
                       + dvr[m][0] * sC1V[row * 4 + 2] + dvr[m][1] * sC1V[row * 4 + 3];
                    if (W.C1Vr2) {
                        const float* c2p = W.C1Vr2 + ((size_t)zt * SNc + row) * 2;
                        vm = fmaf(dvr2[m][0], __ldg(c2p + 0), fmaf(dvr2[m][1], __ldg(c2p + 1), vm));
                    }
                    if (W.l1_eqgate) {
                        const uint2 eu = __ldg(W.eq_evb16 + (size_t)m * Np + i);
                        float e0, e1, e2, e3;
                        unp_h2(eu.x, e0, e1); unp_h2(eu.y, e2, e3);
                        const float4 cev = __ldg(reinterpret_cast<const float4*>(W.C1Ev + ((size_t)zt * SNc + row) * 4));
                        vm = fmaf(e0, cev.x, fmaf(e1, cev.y, fmaf(e2, cev.z, fmaf(e3, cev.w, vm))));
                    }
                }
                if constexpr (L1_GRAM) {
#pragma unroll
                    for (int c = 0; c < K2; ++c) vm = fmaf(dP[m][c], sC1[row * K2 + c], vm);
                } else {
#pragma unroll
                    for (int c = 0; c < K2; ++c)
                        vm = fmaf(dP[m][c], sC1[row * 2 * K2 + c], fmaf(dQ[m][c], sC1[row * 2 * K2 + K2 + c], vm));
                }
                dg[1 + m][n] = vm;
            }
        }
        auto store_dg = [&](size_t idx, float4* f32p, uint4* u16p) {
            if constexpr (DG_MODE == 0) {
                f32p[idx * 4 + 0] = make_float4(dg[0][0], dg[0][1], dg[0][2], dg[0][3]);
                f32p[idx * 4 + 1] = make_float4(dg[1][0], dg[1][1], dg[1][2], dg[1][3]);
                f32p[idx * 4 + 2] = make_float4(dg[2][0], dg[2][1], dg[2][2], dg[2][3]);
                f32p[idx * 4 + 3] = make_float4(dg[3][0], dg[3][1], dg[3][2], dg[3][3]);
            } else if constexpr (DG_MODE == 1) {
                u16p[idx * 2 + 0] = make_uint4(pk_h2(dg[0][0],dg[0][1]), pk_h2(dg[0][2],dg[0][3]),
                                               pk_h2(dg[1][0],dg[1][1]), pk_h2(dg[1][2],dg[1][3]));
                u16p[idx * 2 + 1] = make_uint4(pk_h2(dg[2][0],dg[2][1]), pk_h2(dg[2][2],dg[2][3]),
                                               pk_h2(dg[3][0],dg[3][1]), pk_h2(dg[3][2],dg[3][3]));
            } else {
                u16p[idx * 2 + 0] = make_uint4(pk_bf2(dg[0][0],dg[0][1]), pk_bf2(dg[0][2],dg[0][3]),
                                               pk_bf2(dg[1][0],dg[1][1]), pk_bf2(dg[1][2],dg[1][3]));
                u16p[idx * 2 + 1] = make_uint4(pk_bf2(dg[2][0],dg[2][1]), pk_bf2(dg[2][2],dg[2][3]),
                                               pk_bf2(dg[3][0],dg[3][1]), pk_bf2(dg[3][2],dg[3][3]));
            }
        };
        if (fc < SP) store_dg((size_t)fc * Np + i, dG_sp_f32, dG_sp_16);
        else         store_dg((size_t)i * C0 + (fc - SP), dG_c0_f32, dG_c0_16);
    }
    if constexpr (C0 == 1) {
        if (W.l0vec) {
            float dgv[4][4];
            const float* cv0 = W.C1v_0 + (size_t)zt * 4 * C;
            const float* cv1 = W.C1vF_1 + (size_t)zt * 4 * K2C;
            const float* cvv = (B2P_CM == 0) ? (W.C1vV + (size_t)zt * 4 * 4) : nullptr;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                float v0 = 0.0f;
#pragma unroll
                for (int c = 0; c < C; ++c) v0 = fmaf(df[c], __ldg(cv0 + n * C + c), v0);
                dgv[0][n] = v0;
#pragma unroll
                for (int m = 0; m < 3; ++m) {
                    float vm = 0.0f;
                    if constexpr (B2P_CM == 0)
                        vm = dvs[m][0] * __ldg(cvv + n * 4 + 0) + dvs[m][1] * __ldg(cvv + n * 4 + 1)
                           + dvr[m][0] * __ldg(cvv + n * 4 + 2) + dvr[m][1] * __ldg(cvv + n * 4 + 3);
                    if constexpr (L1_GRAM) {
#pragma unroll
                        for (int c = 0; c < K2; ++c) vm = fmaf(dP[m][c], __ldg(cv1 + n * K2C + c), vm);
                    } else {
#pragma unroll
                        for (int c = 0; c < K2; ++c)
                            vm = fmaf(dP[m][c], __ldg(cv1 + n * K2C + c), fmaf(dQ[m][c], __ldg(cv1 + n * K2C + K2 + c), vm));
                    }
                    dgv[1 + m][n] = vm;
                }
            }
            if constexpr (DG_MODE == 0) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    W.dGvx_f[(size_t)i * 4 + s] = make_float4(dgv[s][0], dgv[s][1], dgv[s][2], dgv[s][3]);
            } else {
                W.dGvx_16[(size_t)i * 2 + 0] = make_uint4(pk_h2(dgv[0][0], dgv[0][1]), pk_h2(dgv[0][2], dgv[0][3]),
                                                          pk_h2(dgv[1][0], dgv[1][1]), pk_h2(dgv[1][2], dgv[1][3]));
                W.dGvx_16[(size_t)i * 2 + 1] = make_uint4(pk_h2(dgv[2][0], dgv[2][1]), pk_h2(dgv[2][2], dgv[2][3]),
                                                          pk_h2(dgv[3][0], dgv[3][1]), pk_h2(dgv[3][2], dgv[3][3]));
            }
        }
    }
}

// =========================================================================
// KERNEL 5 (L = 1): ZERO-ATOMIC Symmetric-Gather L1 Edges Backward (+ V23-K2 fused HAS_L0V!)
// =========================================================================
#ifdef LOUPT_WS_SPILL_FIX
#define WS_L1B1_MINB ((C0 == 0) ? (PAIR_RTAB ? 6 : 8) : ((C0 == 1 && DG_MODE > 0 && !HAS_QUAD && !HAS_L0V && !PAIR_RTAB) ? 5 : 4))
#else
#define WS_L1B1_MINB ((C0 == 0) ? 8 : ((C0 == 1 && DG_MODE > 0 && !HAS_QUAD && !HAS_L0V) ? 5 : 4))
#endif
template <int SP, int C0, int DG_MODE, bool HAS_DIR = false, bool R2 = false, bool HAS_QUAD = false, bool HAS_L0V = false, bool FUSE_MD = false, bool PAIR_RTAB = false>
__global__ void __launch_bounds__(128, WS_L1B1_MINB) k_ws_l1_bwd(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s0_in, const float4* __restrict__ sp0_in,
    const float4* __restrict__ dG_sp_f32, const uint4* __restrict__ dG_sp_16,
    const float4* __restrict__ dG_c0_f32, const uint4* __restrict__ dG_c0_16,
    WsWeights W,
    const float* __restrict__ Finit,
    float* __restrict__ F, float* __restrict__ dS0_out, float4* __restrict__ dSP0_out, uint4* __restrict__ dSP0_16_out,
    WsMdFuse md = {}) {
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ float    sGvi_f[(HAS_L0V && DG_MODE == 0) ? 16 : 1][(HAS_L0V && DG_MODE == 0) ? 128 : 1];
    __shared__ uint32_t sGvi_h[(HAS_L0V && DG_MODE > 0)  ? 8  : 1][(HAS_L0V && DG_MODE > 0)  ? 128 : 1];
    __shared__ int      s_trig[FUSE_MD ? 3 : 1];
    const int tid = threadIdx.x;
    if constexpr (kWsE4 || FUSE_MD) {
        if constexpr (kWsE4)   { if (tid < 32) sSh[tid] = W.sh[tid]; }
        if constexpr (FUSE_MD) { if (tid < 3)  s_trig[tid] = 0; }
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + tid;
    const bool active = (i < Np && orig_of[i] >= 0);
    if constexpr (!FUSE_MD) {
        if (i >= Np) return;
        if (orig_of[i] < 0) {
            if constexpr (C0 == 1 && !HAS_DIR && HAS_L0V) {
                if constexpr (DG_MODE == 0) dSP0_out[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                else                        reinterpret_cast<uint2*>(dSP0_16_out)[i] = make_uint2(0u, 0u);
            }
            return;
        }
    }
    const int zt = blk_z[blockIdx.x];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (!FUSE_MD || active) {
    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);
    constexpr float S3 = 1.7320508075688772f;
    if constexpr (C0 == 1 && !HAS_DIR && HAS_L0V) {
        if constexpr (DG_MODE == 0) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const float4 v = __ldg(W.dGvx_f + (size_t)i * 4 + sl);
                sGvi_f[sl * 4 + 0][tid] = v.x; sGvi_f[sl * 4 + 1][tid] = v.y;
                sGvi_f[sl * 4 + 2][tid] = v.z; sGvi_f[sl * 4 + 3][tid] = v.w;
            }
        } else {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 u = __ldg(W.dGvx_16 + (size_t)i * 2 + q);
                sGvi_h[q * 4 + 0][tid] = u.x; sGvi_h[q * 4 + 1][tid] = u.y;
                sGvi_h[q * 4 + 2][tid] = u.z; sGvi_h[q * 4 + 3][tid] = u.w;
            }
        }
    }

    auto load_g16 = [&](size_t idx, const float4* f32p, const uint4* u16p, float (&g)[4][4]) {
        if constexpr (DG_MODE == 0) {
            const float4 f0=__ldg(f32p+idx*4+0), f1=__ldg(f32p+idx*4+1), f2=__ldg(f32p+idx*4+2), f3=__ldg(f32p+idx*4+3);
            g[0][0]=f0.x; g[0][1]=f0.y; g[0][2]=f0.z; g[0][3]=f0.w;
            g[1][0]=f1.x; g[1][1]=f1.y; g[1][2]=f1.z; g[1][3]=f1.w;
            g[2][0]=f2.x; g[2][1]=f2.y; g[2][2]=f2.z; g[2][3]=f2.w;
            g[3][0]=f3.x; g[3][1]=f3.y; g[3][2]=f3.z; g[3][3]=f3.w;
        } else if constexpr (DG_MODE == 1) {
            const uint4 u0=__ldg(u16p+idx*2+0), u1=__ldg(u16p+idx*2+1);
            unp_h2(u0.x,g[0][0],g[0][1]); unp_h2(u0.y,g[0][2],g[0][3]);
            unp_h2(u0.z,g[1][0],g[1][1]); unp_h2(u0.w,g[1][2],g[1][3]);
            unp_h2(u1.x,g[2][0],g[2][1]); unp_h2(u1.y,g[2][2],g[2][3]);
            unp_h2(u1.z,g[3][0],g[3][1]); unp_h2(u1.w,g[3][2],g[3][3]);
        } else {
            const uint4 u0=__ldg(u16p+idx*2+0), u1=__ldg(u16p+idx*2+1);
            unp_bf2(u0.x,g[0][0],g[0][1]); unp_bf2(u0.y,g[0][2],g[0][3]);
            unp_bf2(u0.z,g[1][0],g[1][1]); unp_bf2(u0.w,g[1][2],g[1][3]);
            unp_bf2(u1.x,g[2][0],g[2][1]); unp_bf2(u1.y,g[2][2],g[2][3]);
            unp_bf2(u1.z,g[3][0],g[3][1]); unp_bf2(u1.w,g[3][2],g[3][3]);
        }
    };

    float qi[C0 > 0 ? C0 : 1], dsi[C0 > 0 ? C0 : 1] = {};
    float4 spi[(HAS_DIR || HAS_L0V) ? (C0 > 0 ? C0 : 1) : 1];
    float dpix[(HAS_DIR || HAS_L0V) ? (C0 > 0 ? C0 : 1) : 1] = {}, dpiy[(HAS_DIR || HAS_L0V) ? (C0 > 0 ? C0 : 1) : 1] = {}, dpiz[(HAS_DIR || HAS_L0V) ? (C0 > 0 ? C0 : 1) : 1] = {};
    float qi_q[HAS_QUAD ? 5 : 1] = {}, dqi_q[HAS_QUAD ? 5 : 1] = {};
    float gi_c0[C0 == 1 ? 1 : 1][4][4];
    if constexpr (C0 > 0) {
        if constexpr (HAS_DIR) {
#pragma unroll
            for (int c = 0; c < C0; ++c) spi[c] = __ldg(sp0_in + (size_t)i * C0 + c);
        } else if constexpr (C0 == 1 && HAS_L0V) {
            spi[0] = __ldg(sp0_in + i);
            qi[0]  = spi[0].w;
        } else {
#pragma unroll
            for (int c = 0; c < C0; ++c) qi[c] = __ldg(s0_in + (size_t)i * C0 + c);
        }
    }
    if constexpr (C0 == 1 && HAS_QUAD) {
        if constexpr (DG_MODE == 0) {
            const float* qp = W.sq0_f + (size_t)i * 5;
            qi_q[0]=qp[0]; qi_q[1]=qp[1]; qi_q[2]=qp[2]; qi_q[3]=qp[3]; qi_q[4]=qp[4];
        } else {
            const uint4 qu = __ldg(W.sq0_16 + i);
            float dum;
            unp_h2(qu.x, qi_q[0], qi_q[1]); unp_h2(qu.y, qi_q[2], qi_q[3]); unp_h2(qu.z, qi_q[4], dum);
        }
    }
    if constexpr (C0 == 1) {
        load_g16((size_t)i, dG_c0_f32, dG_c0_16, gi_c0[0]);
    }
    const float4* dG_zi_f = SP > 0 ? (dG_sp_f32 + (size_t)zt * Np * 4) : nullptr;
    const uint4*  dG_zi_u = SP > 0 ? (dG_sp_16  + (size_t)zt * Np * 2) : nullptr;

    const int nruns = SP > 0 ? SP : 1;
    for (int s = 0; s < nruns; ++s) {
        const int e0 = w_off[w * (nruns + 1) + s], e1 = w_off[w * (nruns + 1) + s + 1];
        if (e0 == e1) continue;
        float gi_sp[4][4];
        if constexpr (SP > 0) load_g16((size_t)s * Np + i, dG_sp_f32, dG_sp_16, gi_sp);
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            [[maybe_unused]] float cap_r = 0.0f;
            if constexpr (kWsStoCap) if (W.sto_cap) {
                float r2c = vx * vx + vy * vy + vz * vz;
                const int sj_c = (SP > 0) ? s : (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j]);
                ws_sto_cap_fwd(zt, sj_c, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
            }
            float ir, ux, uy, uz, phi[4], dphi[4];
            float phi_j[4], dphi_j[4], phi_ci[4], dphi_ci[4], phi_cj[4], dphi_cj[4];
            float r2_p = 0.0f, dscale_p = 0.0f;
            if constexpr (PAIR_RTAB) {
                r2_p = vx * vx + vy * vy + vz * vz;
                if (r2_p >= W.rc1 * W.rc1) continue;
                if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; dscale_p = (2.0f * WS_L1_PR_NI) * W.irc1; }
                else              { ir = rsqrtf(r2_p + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; dscale_p = W.l1_idu; }
                if constexpr (SP > 0) {
                    ws_eval_l1_rtab4<true, R2>(r2_p, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, dscale_p, phi, dphi);
                    if (s != zt) {
                        ws_eval_l1_rtab4<true, R2>(r2_p, ir, W.l1rtab_f + ((size_t)s * W.Fc + zt) * 4 * WS_L1_PR_NI, W.l1_idu, dscale_p, phi_j, dphi_j);
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) { phi_j[n] = phi[n]; dphi_j[n] = dphi[n]; }
                    }
                }
                if constexpr (C0 == 1) {
                    ws_eval_l1_rtab4<true, R2>(r2_p, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, dscale_p, phi_ci, dphi_ci);
                    if (SP > 0 && s != zt) {
                        ws_eval_l1_rtab4<true, R2>(r2_p, ir, W.l1rtab_f + ((size_t)s * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, dscale_p, phi_cj, dphi_cj);
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) { phi_cj[n] = phi_ci[n]; dphi_cj[n] = dphi_ci[n]; }
                    }
                }
            } else {
                if (!ws_edge_geo<4, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    phi_j[n] = phi[n]; dphi_j[n] = dphi[n];
                    if constexpr (C0 == 1) { phi_ci[n] = phi_cj[n] = phi[n]; dphi_ci[n] = dphi_cj[n] = dphi[n]; }
                }
            }
            const float y[4] = {1.0f, S3 * ux, S3 * uy, S3 * uz};

            float A[4] = {}, B = 0.0f;
            float px_eff = 0.0f, py_eff = 0.0f, pz_eff = 0.0f;
            float qgx = 0.0f, qgy = 0.0f, qgz = 0.0f;
            if constexpr (SP > 0) {
                float gj_sp[4][4];
                load_g16((size_t)j, dG_zi_f, dG_zi_u, gj_sp);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                if (!PAIR_RTAB || s == zt) {
                    const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
                    const float2 dp01 = make_float2(dphi[0], dphi[1]), dp23 = make_float2(dphi[2], dphi[3]);
#pragma unroll
                    for (int lm = 0; lm < 4; ++lm) {
                        const float2 gi01 = make_float2(gi_sp[lm][0], gi_sp[lm][1]), gi23 = make_float2(gi_sp[lm][2], gi_sp[lm][3]);
                        const float2 gj01 = make_float2(gj_sp[lm][0], gj_sp[lm][1]), gj23 = make_float2(gj_sp[lm][2], gj_sp[lm][3]);
                        const float2 e01 = lm == 0 ? __fadd2_rn(gi01, gj01) : __fadd2_rn(gi01, make_float2(-gj01.x, -gj01.y));
                        const float2 e23 = lm == 0 ? __fadd2_rn(gi23, gj23) : __fadd2_rn(gi23, make_float2(-gj23.x, -gj23.y));
                        const float2 a2 = __ffma2_rn(e23, p23, __fmul2_rn(e01, p01));
                        const float2 b2 = __ffma2_rn(e23, dp23, __fmul2_rn(e01, dp01));
                        A[lm] = a2.x + a2.y;
                        B = fmaf(y[lm], b2.x + b2.y, B);
                    }
                } else {
#pragma unroll
                    for (int lm = 0; lm < 4; ++lm) {
                        const float sg = lm == 0 ? 1.0f : -1.0f;
                        float al = 0.0f, bl = 0.0f;
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            al = fmaf(gi_sp[lm][n], phi[n],  fmaf(sg * gj_sp[lm][n], phi_j[n],  al));
                            bl = fmaf(gi_sp[lm][n], dphi[n], fmaf(sg * gj_sp[lm][n], dphi_j[n], bl));
                        }
                        A[lm] = al;
                        B = fmaf(y[lm], bl, B);
                    }
                }
#else
#pragma unroll
                for (int lm = 0; lm < 4; ++lm) {
                    const float sg = lm == 0 ? 1.0f : -1.0f;
                    float al = 0.0f, bl = 0.0f;
                    if (PAIR_RTAB && s != zt) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            al = fmaf(gi_sp[lm][n], phi[n],  fmaf(sg * gj_sp[lm][n], phi_j[n],  al));
                            bl = fmaf(gi_sp[lm][n], dphi[n], fmaf(sg * gj_sp[lm][n], dphi_j[n], bl));
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float ge = fmaf(sg, gj_sp[lm][n], gi_sp[lm][n]);
                            al = fmaf(ge, phi[n], al);
                            bl = fmaf(ge, dphi[n], bl);
                        }
                    }
                    A[lm] = al;
                    B = fmaf(y[lm], bl, B);
                }
#endif
            }
            if constexpr (C0 == 1) {
                float wi_c, wj_c;
                float4 spj = {};
                if constexpr (HAS_DIR) {
                    spj = __ldg(sp0_in + j);
                    wi_c = spi[0].w - (spi[0].x * ux + spi[0].y * uy + spi[0].z * uz);
                    wj_c = spj.w    + (spj.x * ux    + spj.y * uy    + spj.z * uz);
                } else if constexpr (HAS_L0V) {
                    spj = __ldg(sp0_in + j);
                    wi_c = qi[0]; wj_c = spj.w;
                } else {
                    wi_c = qi[0]; wj_c = __ldg(s0_in + j);
                }
                float s2[HAS_QUAD ? 5 : 1], qj_q[HAS_QUAD ? 5 : 1];
                if constexpr (HAS_QUAD) {
                    ws_eval_s2(ux, uy, uz, s2);
                    if constexpr (DG_MODE == 0) {
                        const float* qp = W.sq0_f + (size_t)j * 5;
                        qj_q[0]=qp[0]; qj_q[1]=qp[1]; qj_q[2]=qp[2]; qj_q[3]=qp[3]; qj_q[4]=qp[4];
                    } else {
                        const uint4 qu = __ldg(W.sq0_16 + j);
                        float dum;
                        unp_h2(qu.x, qj_q[0], qj_q[1]); unp_h2(qu.y, qj_q[2], qj_q[3]); unp_h2(qu.z, qj_q[4], dum);
                    }
                    wi_c = fmaf(qi_q[0], s2[0], fmaf(qi_q[1], s2[1], fmaf(qi_q[2], s2[2], fmaf(qi_q[3], s2[3], fmaf(qi_q[4], s2[4], wi_c)))));
                    wj_c = fmaf(qj_q[0], s2[0], fmaf(qj_q[1], s2[1], fmaf(qj_q[2], s2[2], fmaf(qj_q[3], s2[3], fmaf(qj_q[4], s2[4], wj_c)))));
                }
                float gj[4][4];
                load_g16((size_t)j, dG_c0_f32, dG_c0_16, gj);
                float al_i = 0.0f, al_j = 0.0f;
#pragma unroll
                for (int lm = 0; lm < 4; ++lm) {
                    const float sg = lm == 0 ? 1.0f : -1.0f;
                    float ip = 0.0f, idp = 0.0f, jp = 0.0f, jdp = 0.0f;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        ip  = fmaf(gi_c0[0][lm][n], phi_ci[n],  ip);
                        idp = fmaf(gi_c0[0][lm][n], dphi_ci[n], idp);
                        jp  = fmaf(gj[lm][n], phi_cj[n],  jp);
                        jdp = fmaf(gj[lm][n], dphi_cj[n], jdp);
                    }
                    if constexpr (HAS_DIR || HAS_QUAD) al_i = fmaf(y[lm], ip, al_i);
                    al_j = fmaf(sg * y[lm], jp, al_j);
                    A[lm] += wj_c * ip + (sg * wi_c) * jp;
                    B = fmaf(y[lm], wj_c * idp + (sg * wi_c) * jdp, B);
                }
                dsi[0] += al_j;
                if constexpr (HAS_DIR) {
                    dpix[0] = fmaf(-al_j, ux, dpix[0]);
                    dpiy[0] = fmaf(-al_j, uy, dpiy[0]);
                    dpiz[0] = fmaf(-al_j, uz, dpiz[0]);
                    px_eff = fmaf(al_j, spi[0].x, fmaf(-al_i, spj.x, px_eff));
                    py_eff = fmaf(al_j, spi[0].y, fmaf(-al_i, spj.y, py_eff));
                    pz_eff = fmaf(al_j, spi[0].z, fmaf(-al_i, spj.z, pz_eff));
                }
                if constexpr (HAS_QUAD) {
                    float qeff[5];
#pragma unroll
                    for (int m = 0; m < 5; ++m) {
                        dqi_q[m] = fmaf(al_j, s2[m], dqi_q[m]);
                        qeff[m]  = fmaf(al_i, qj_q[m], al_j * qi_q[m]);
                    }
                    ws_add_s2_grad(qeff, ux, uy, uz, qgx, qgy, qgz);
                }
                if constexpr (!HAS_DIR && HAS_L0V) {
                    auto dot_vi = [&](int sl, float& val, float& dval) {
                        float g0, g1, g2, g3;
                        if constexpr (DG_MODE == 0) {
                            g0 = sGvi_f[sl * 4 + 0][tid]; g1 = sGvi_f[sl * 4 + 1][tid];
                            g2 = sGvi_f[sl * 4 + 2][tid]; g3 = sGvi_f[sl * 4 + 3][tid];
                        } else {
                            unp_h2(sGvi_h[sl * 2 + 0][tid], g0, g1);
                            unp_h2(sGvi_h[sl * 2 + 1][tid], g2, g3);
                        }
                        val  = fmaf(g0, phi_ci[0],  fmaf(g1, phi_ci[1],  fmaf(g2, phi_ci[2],  g3 * phi_ci[3])));
                        dval = fmaf(g0, dphi_ci[0], fmaf(g1, dphi_ci[1], fmaf(g2, dphi_ci[2], g3 * dphi_ci[3])));
                    };
                    auto dot_vj2 = [&](int q, float& v0, float& dv0, float& v1, float& dv1) {
                        float a0, a1, a2, a3, b0, b1, b2, b3;
                        if constexpr (DG_MODE == 0) {
                            const float4 f0 = __ldg(W.dGvx_f + (size_t)j * 4 + 2 * q + 0);
                            const float4 f1 = __ldg(W.dGvx_f + (size_t)j * 4 + 2 * q + 1);
                            a0 = f0.x; a1 = f0.y; a2 = f0.z; a3 = f0.w;
                            b0 = f1.x; b1 = f1.y; b2 = f1.z; b3 = f1.w;
                        } else {
                            const uint4 u = __ldg(W.dGvx_16 + (size_t)j * 2 + q);
                            unp_h2(u.x, a0, a1); unp_h2(u.y, a2, a3);
                            unp_h2(u.z, b0, b1); unp_h2(u.w, b2, b3);
                        }
                        v0  = fmaf(a0, phi_cj[0],  fmaf(a1, phi_cj[1],  fmaf(a2, phi_cj[2],  a3 * phi_cj[3])));
                        dv0 = fmaf(a0, dphi_cj[0], fmaf(a1, dphi_cj[1], fmaf(a2, dphi_cj[2], a3 * dphi_cj[3])));
                        v1  = fmaf(b0, phi_cj[0],  fmaf(b1, phi_cj[1],  fmaf(b2, phi_cj[2],  b3 * phi_cj[3])));
                        dv1 = fmaf(b0, dphi_cj[0], fmaf(b1, dphi_cj[1], fmaf(b2, dphi_cj[2], b3 * dphi_cj[3])));
                    };
                    const float Vix = spi[0].x, Viy = spi[0].y, Viz = spi[0].z;
                    const float Vjx = spj.x,    Vjy = spj.y,    Vjz = spj.z;
                    const float uVj = ux * Vjx + uy * Vjy + uz * Vjz;
                    const float uVi = ux * Vix + uy * Viy + uz * Viz;
                    float a0, ap0, a10x, ap10x, a10y, ap10y, a10z, ap10z;
                    dot_vi(0, a0, ap0); dot_vi(1, a10x, ap10x); dot_vi(2, a10y, ap10y); dot_vi(3, a10z, ap10z);
                    float b0, bp0, b10x, bp10x, b10y, bp10y, b10z, bp10z;
                    dot_vj2(0, b0, bp0, b10x, bp10x); dot_vj2(1, b10y, bp10y, b10z, bp10z);
                    dpix[0] = fmaf(-b0, ux, fmaf(S3, b10x, dpix[0]));
                    dpiy[0] = fmaf(-b0, uy, fmaf(S3, b10y, dpiy[0]));
                    dpiz[0] = fmaf(-b0, uz, fmaf(S3, b10z, dpiz[0]));
                    B += ap0 * uVj - bp0 * uVi
                       + S3 * (ap10x * Vjx + ap10y * Vjy + ap10z * Vjz
                             + bp10x * Vix + bp10y * Viy + bp10z * Viz);
                    qgx = fmaf(a0, Vjx, fmaf(-b0, Vix, qgx));
                    qgy = fmaf(a0, Vjy, fmaf(-b0, Viy, qgy));
                    qgz = fmaf(a0, Vjz, fmaf(-b0, Viz, qgz));
                }
            } else if constexpr (C0 == 4) {
                float qjv_a[4];
                if constexpr (!HAS_DIR) {
                    const float4 qjv = __ldg(reinterpret_cast<const float4*>(s0_in + (size_t)j * 4));
                    qjv_a[0] = qjv.x; qjv_a[1] = qjv.y; qjv_a[2] = qjv.z; qjv_a[3] = qjv.w;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gi[4][4], gj[4][4];
                    load_g16((size_t)i * 4 + c, dG_c0_f32, dG_c0_16, gi);
                    load_g16((size_t)j * 4 + c, dG_c0_f32, dG_c0_16, gj);
                    float wi_c, wj_c;
                    float4 spj = {};
                    if constexpr (HAS_DIR) {
                        spj = __ldg(sp0_in + (size_t)j * 4 + c);
                        wi_c = spi[c].w - (spi[c].x * ux + spi[c].y * uy + spi[c].z * uz);
                        wj_c = spj.w    + (spj.x * ux    + spj.y * uy    + spj.z * uz);
                    } else {
                        wi_c = qi[c]; wj_c = qjv_a[c];
                    }
                    float al_i = 0.0f, al_j = 0.0f;
                    if constexpr (PAIR_RTAB) {
                        const int sj = W.zs[j];
                        ws_eval_l1_rtab4<true, R2>(r2_p, ir, W.l1rtab_f + ((size_t)zt * W.Fc + c) * 4 * WS_L1_PR_NI, W.l1_idu, dscale_p, phi, dphi);
                        if (sj != zt) ws_eval_l1_rtab4<true, R2>(r2_p, ir, W.l1rtab_f + ((size_t)sj * W.Fc + c) * 4 * WS_L1_PR_NI, W.l1_idu, dscale_p, phi_j, dphi_j);
                        else { for (int n = 0; n < 4; ++n) { phi_j[n] = phi[n]; dphi_j[n] = dphi[n]; } }
                    }
#pragma unroll
                    for (int lm = 0; lm < 4; ++lm) {
                        const float sg = lm == 0 ? 1.0f : -1.0f;
                        float ip = 0.0f, idp = 0.0f, jp = 0.0f, jdp = 0.0f;
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            ip  = fmaf(gi[lm][n], phi[n], ip);
                            idp = fmaf(gi[lm][n], dphi[n], idp);
                            jp  = fmaf(gj[lm][n], phi_j[n], jp);
                            jdp = fmaf(gj[lm][n], dphi_j[n], jdp);
                        }
                        al_i = fmaf(y[lm], ip, al_i);
                        al_j = fmaf(sg * y[lm], jp, al_j);
                        A[lm] += wj_c * ip + (sg * wi_c) * jp;
                        B = fmaf(y[lm], wj_c * idp + (sg * wi_c) * jdp, B);
                    }
                    dsi[c] += al_j;
                    if constexpr (HAS_DIR) {
                        dpix[c] = fmaf(-al_j, ux, dpix[c]);
                        dpiy[c] = fmaf(-al_j, uy, dpiy[c]);
                        dpiz[c] = fmaf(-al_j, uz, dpiz[c]);
                        px_eff = fmaf(al_j, spi[c].x, fmaf(-al_i, spj.x, px_eff));
                        py_eff = fmaf(al_j, spi[c].y, fmaf(-al_i, spj.y, py_eff));
                        pz_eff = fmaf(al_j, spi[c].z, fmaf(-al_i, spj.z, pz_eff));
                    }
                }
            }
            const float gx = S3 * A[1] - px_eff + qgx, gy = S3 * A[2] - py_eff + qgy, gz = S3 * A[3] - pz_eff + qgz;
            float efx, efy, efz;
            if constexpr (R2) {
                efx = -ir * gx - B * ux;
                efy = -ir * gy - B * uy;
                efz = -ir * gz - B * uz;
            } else {
                const float sl = ux * gx + uy * gy + uz * gz;
                const float cu = B - ir * sl;
                efx = -ir * gx - cu * ux;
                efy = -ir * gy - cu * uy;
                efz = -ir * gz - cu * uz;
            }
            if constexpr (kWsStoCap) if (cap_r > 0.0f) {
                const int sj_c = (SP > 0) ? s : (kWsE4 ? (int)__float_as_uint(__ldg(W.pos_s + j).w) : W.zs[j]);
                ws_sto_cap_bwd(zt, sj_c, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
            }
            fx += efx; fy += efy; fz += efz;
        }
    }
    if constexpr (FUSE_MD) {
        if (Finit)  { fx += Finit[3 * i + 0]; fy += Finit[3 * i + 1]; fz += Finit[3 * i + 2]; }
        else if (F) { fx += F[3 * i + 0];     fy += F[3 * i + 1];     fz += F[3 * i + 2]; }
    } else {
        if (Finit) { F[3 * i + 0] = Finit[3 * i + 0] + fx; F[3 * i + 1] = Finit[3 * i + 1] + fy; F[3 * i + 2] = Finit[3 * i + 2] + fz; }
        else       { F[3 * i + 0] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz; }
    }
    if constexpr (C0 > 0) {
        if constexpr (HAS_DIR || (C0 == 1 && HAS_L0V)) {
            if constexpr (DG_MODE == 0) {
#pragma unroll
                for (int c = 0; c < C0; ++c) dSP0_out[(size_t)i * C0 + c] = make_float4(dpix[c], dpiy[c], dpiz[c], dsi[c]);
            } else if constexpr (C0 == 4) {
                dSP0_16_out[(size_t)i * 2 + 0] = make_uint4(pk_h2(dpix[0], dpiy[0]), pk_h2(dpiz[0], dsi[0]),
                                                            pk_h2(dpix[1], dpiy[1]), pk_h2(dpiz[1], dsi[1]));
                dSP0_16_out[(size_t)i * 2 + 1] = make_uint4(pk_h2(dpix[2], dpiy[2]), pk_h2(dpiz[2], dsi[2]),
                                                            pk_h2(dpix[3], dpiy[3]), pk_h2(dpiz[3], dsi[3]));
            } else {
                reinterpret_cast<uint2*>(dSP0_16_out)[i] = make_uint2(pk_h2(dpix[0], dpiy[0]), pk_h2(dpiz[0], dsi[0]));
            }
        } else {
#pragma unroll
            for (int c = 0; c < C0; ++c) dS0_out[(size_t)i * C0 + c] = dsi[c];
        }
        if constexpr (C0 == 1 && HAS_QUAD) {
            if constexpr (DG_MODE == 0) {
                float* dst = W.dSQ0_f + (size_t)i * 5;
#pragma unroll
                for (int m = 0; m < 5; ++m) dst[m] = dqi_q[m];
            } else {
                W.dSQ0_16[i] = make_uint4(pk_h2(dqi_q[0], dqi_q[1]), pk_h2(dqi_q[2], dqi_q[3]), pk_h2(dqi_q[4], 0.0f), 0u);
            }
        }
    }
    }
#if CUDART_VERSION >= 12040
    if constexpr (FUSE_MD) ws_md_verlet_epilogue(active, i, tid, zt, fx, fy, fz, md, s_trig);
#endif
}

// =========================================================================
// L = 2 DIET KERNELS (C=8, K2=4, K3=4, k3-paths=3, H=16, TWO_L=true: s2n9/s3n13/s3n14/s4n02!)
// V4: coalesced float4 vec_ws + 100% coalesced SoA Hh/Sd/dHh/PQ1/PQ2!
// =========================================================================
template <int FC, int SP, int C0, int B2P_CM = 0, int B2P_CV = 0, bool R2 = false, bool HAS_DIR = false>
__global__ void __launch_bounds__(64, 4) k_ws_l1_fwd_l2d(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s0_in, const float4* __restrict__ sp0_in, WsWeights W,
    float* __restrict__ Eml, float* __restrict__ Eg_zero,
    uint4* __restrict__ Hh16, uint4* __restrict__ Sd16,
    uint4* __restrict__ send_q, uint32_t* __restrict__ send_vz, uint4* __restrict__ Vr16,
    float* __restrict__ xm_out, float4* __restrict__ vs_out, uint4* __restrict__ b2p16_out,
    uint4* __restrict__ PQ1_16, uint4* __restrict__ PQ2_16) {
    constexpr int SNc = FC * 4, DIN = 24, H = 16;
    constexpr bool VAR_CM = (B2P_CM > 0 && B2P_CV == 0);
    constexpr int WX_M = (B2P_CM > 0) ? B2P_CM : 4;
    constexpr int C1V_C = (B2P_CM > 0) ? ((B2P_CV > 0) ? 1 : 0) : 4;
    __shared__ float sC0[SNc * 8], sC1[SNc * 16], sC2[SNc * 16], sC1V[(C1V_C > 0) ? (SNc * C1V_C) : 1];
    __shared__ float sW1[DIN * H], sAl[H], sU1[H], sWx[WX_M * H], sBx[WX_M];
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ float sG[2][SP * 9][4][32];  // Only SP slots (27,648 B); b[9][4] in regs, p112/q112/r112/a222 reuse dead sG!
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if constexpr (kWsE4) { if (tid < 32) sSh[tid] = W.sh[tid]; }
    if (Eg_zero && blockIdx.x == 0 && tid == 0) *Eg_zero = 0.0f;
    // Note: blocks are 64 threads -> pair of 64-thread blocks shares same species (128-padded!)
    const int zt = blk_z[blockIdx.x >> 1];
    const int cm_n = VAR_CM ? W.Cm : WX_M;
    {
        const float* c0p = W.C1_0 + (size_t)zt * SNc * 8;
        for (int k = tid; k < SNc * 8; k += 64) sC0[k] = c0p[k];
        const float* c1p = W.C1F_1 + (size_t)zt * SNc * 16;
        for (int k = tid; k < SNc * 16; k += 64) sC1[k] = c1p[k];
        const float* c2p = W.C1F_2 + (size_t)zt * SNc * 16;
        for (int k = tid; k < SNc * 16; k += 64) sC2[k] = c2p[k];
        if constexpr (C1V_C > 0) {
            const float* cvp = W.C1V + (size_t)zt * SNc * C1V_C;
            for (int k = tid; k < SNc * C1V_C; k += 64) sC1V[k] = cvp[k];
        }
        for (int k = tid; k < DIN * H; k += 64) sW1[k] = W.W1[k];
        for (int k = tid; k < cm_n * H; k += 64) sWx[k] = W.Wx[k];
        if (tid < H) { sAl[tid] = W.alpha[zt * H + tid]; sU1[tid] = W.u1[zt * H + tid]; }
        if (tid < cm_n) sBx[tid] = W.bx[zt * cm_n + tid];
    }
    __syncthreads();
    const int i = blockIdx.x * 64 + tid;
    if (i >= Np || orig_of[i] < 0) return;
    const int w = i >> 5;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);
    constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;

    float b[C0 == 1 ? 9 : 1][4] = {};
    for (int s = 0; s < SP; ++s) {
        const int e0 = w_off[w * (SP + 1) + s], e1 = w_off[w * (SP + 1) + s + 1];
        float a[9][4] = {};
#pragma unroll 1
        for (int r = e0; r < e1; ++r) {
            int j; float vx, vy, vz;
            if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
            if constexpr (kWsStoCap) if (W.sto_cap) {
                float r2c = vx * vx + vy * vy + vz * vz, cr;
                ws_sto_cap_fwd(zt, s, W.sto_cap_w, vx, vy, vz, r2c, cr);
            }
            float ir, ux, uy, uz, phi[4], dphi_u[4], phi_c0[4];
            if (W.l1_pair_rtab) {
                const float r2 = vx * vx + vy * vy + vz * vz;
                if (r2 >= W.rc1 * W.rc1) continue;
                if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                else              { ir = rsqrtf(r2 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; }
                ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi, dphi_u);
                if constexpr (C0 == 1) ws_eval_l1_rtab4<false, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, 0.0f, phi_c0, dphi_u);
            } else {
                if (!ws_edge_geo<4, false, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi_u)) continue;
                if constexpr (C0 == 1) { for (int n = 0; n < 4; ++n) phi_c0[n] = phi[n]; }
            }
            const float y[9] = { 1.0f, S3*ux, S3*uy, S3*uz,
                                 S15*(ux*uz), S15*(ux*uy), S5*(uy*uy - 0.5f*(ux*ux + uz*uz)),
                                 S15*(uy*uz), (0.5f*S15)*(uz*uz - ux*ux) };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
            const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
#pragma unroll
            for (int lm = 0; lm < 9; ++lm) {
                const float2 yv = make_float2(y[lm], y[lm]);
                const float2 t0 = __ffma2_rn(yv, p01, make_float2(a[lm][0], a[lm][1]));
                const float2 t1 = __ffma2_rn(yv, p23, make_float2(a[lm][2], a[lm][3]));
                a[lm][0]=t0.x; a[lm][1]=t0.y; a[lm][2]=t1.x; a[lm][3]=t1.y;
            }
            if constexpr (C0 == 1) {
                float qj;
                if constexpr (HAS_DIR) {
                    const float4 sp = __ldg(sp0_in + j);
                    qj = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                } else {
                    qj = __ldg(s0_in + j);
                }
                const float2 qp01 = __fmul2_rn(make_float2(qj, qj), make_float2(phi_c0[0], phi_c0[1]));
                const float2 qp23 = __fmul2_rn(make_float2(qj, qj), make_float2(phi_c0[2], phi_c0[3]));
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    const float2 yv = make_float2(y[lm], y[lm]);
                    const float2 t0 = __ffma2_rn(yv, qp01, make_float2(b[lm][0], b[lm][1]));
                    const float2 t1 = __ffma2_rn(yv, qp23, make_float2(b[lm][2], b[lm][3]));
                    b[lm][0]=t0.x; b[lm][1]=t0.y; b[lm][2]=t1.x; b[lm][3]=t1.y;
                }
            }
#else
#pragma unroll
            for (int lm = 0; lm < 9; ++lm)
#pragma unroll
                for (int n = 0; n < 4; ++n) a[lm][n] = fmaf(y[lm], phi[n], a[lm][n]);
            if constexpr (C0 == 1) {
                float qj;
                if constexpr (HAS_DIR) {
                    const float4 sp = __ldg(sp0_in + j);
                    qj = fmaf(sp.x, ux, fmaf(sp.y, uy, fmaf(sp.z, uz, sp.w)));
                } else {
                    qj = __ldg(s0_in + j);
                }
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    const float qy = qj * y[lm];
#pragma unroll
                    for (int n = 0; n < 4; ++n) b[lm][n] = fmaf(qy, phi_c0[n], b[lm][n]);
                }
            }
#endif
        }
#pragma unroll
        for (int lm = 0; lm < 9; ++lm)
#pragma unroll
            for (int n = 0; n < 4; ++n) sG[wid][s * 9 + lm][n][lane] = a[lm][n];
    }

    float feat[24] = {};
    // l=0: C=8
    for (int fc = 0; fc < SP; ++fc)
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float g = sG[wid][fc * 9 + 0][n][lane];
            const int row = fc * 4 + n;
#pragma unroll
            for (int c = 0; c < 8; ++c) feat[c] = fmaf(g, sC0[row * 8 + c], feat[c]);
        }
    if constexpr (C0 == 1) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float g = b[0][n];
            const int row = SP * 4 + n;
#pragma unroll
            for (int c = 0; c < 8; ++c) feat[c] = fmaf(g, sC0[row * 8 + c], feat[c]);
        }
    }
    // l=1: P1(4), Q1(4), P112(4) -> sG[0*9+1+m], Q112(4) -> sG[1*9+1+m], plus vs/vr!
    uint32_t vs0 = 0u, vs1 = 0u, vs2 = 0u, vr0 = 0u, vr1 = 0u, vr2 = 0u;
    float vs_b2p[3] = {};
#pragma unroll 1
    for (int m = 0; m < 3; ++m) {
        float r16[16] = {}, vsm0 = 0.0f, vsm1 = 0.0f, vrm0 = 0.0f, vrm1 = 0.0f;
        for (int fc = 0; fc < SP; ++fc)
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float g = sG[wid][fc * 9 + 1 + m][n][lane];
                const int row = fc * 4 + n;
#pragma unroll
                for (int k = 0; k < 16; ++k) r16[k] = fmaf(g, sC1[row * 16 + k], r16[k]);
                if constexpr (B2P_CM == 0) {
                    vsm0 = fmaf(g, sC1V[row * 4 + 0], vsm0); vsm1 = fmaf(g, sC1V[row * 4 + 1], vsm1);
                    vrm0 = fmaf(g, sC1V[row * 4 + 2], vrm0); vrm1 = fmaf(g, sC1V[row * 4 + 3], vrm1);
                } else if constexpr (B2P_CV > 0) {
                    vsm0 = fmaf(g, sC1V[row], vsm0);
                }
            }
        if constexpr (C0 == 1) {
            float bm[4];
            if (m == 0)      { bm[0]=b[1][0]; bm[1]=b[1][1]; bm[2]=b[1][2]; bm[3]=b[1][3]; }
            else if (m == 1) { bm[0]=b[2][0]; bm[1]=b[2][1]; bm[2]=b[2][2]; bm[3]=b[2][3]; }
            else             { bm[0]=b[3][0]; bm[1]=b[3][1]; bm[2]=b[3][2]; bm[3]=b[3][3]; }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float g = bm[n];
                const int row = SP * 4 + n;
#pragma unroll
                for (int k = 0; k < 16; ++k) r16[k] = fmaf(g, sC1[row * 16 + k], r16[k]);
                if constexpr (B2P_CM == 0) {
                    vsm0 = fmaf(g, sC1V[row * 4 + 0], vsm0); vsm1 = fmaf(g, sC1V[row * 4 + 1], vsm1);
                    vrm0 = fmaf(g, sC1V[row * 4 + 2], vrm0); vrm1 = fmaf(g, sC1V[row * 4 + 3], vrm1);
                } else if constexpr (B2P_CV > 0) {
                    vsm0 = fmaf(g, sC1V[row], vsm0);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            feat[8 + c] = fmaf(r16[c], r16[4 + c], feat[8 + c]);
            sG[wid][0 * 9 + 1 + m][c][lane] = r16[8 + c];   // p112[m][c] in dead sG!
            sG[wid][1 * 9 + 1 + m][c][lane] = r16[12 + c];  // q112[m][c] in dead sG!
        }
        PQ1_16[(size_t)(2 * m + 0) * Np + i] = make_uint4(pk_h2(r16[0],r16[1]), pk_h2(r16[2],r16[3]), pk_h2(r16[4],r16[5]), pk_h2(r16[6],r16[7]));
        PQ1_16[(size_t)(2 * m + 1) * Np + i] = make_uint4(pk_h2(r16[8],r16[9]), pk_h2(r16[10],r16[11]), pk_h2(r16[12],r16[13]), pk_h2(r16[14],r16[15]));
        if constexpr (B2P_CM == 0) {
            const uint32_t ps = pk_h2(vsm0, vsm1), pr = pk_h2(vrm0, vrm1);
            if (m == 0)      { vs0 = ps; vr0 = pr; }
            else if (m == 1) { vs1 = ps; vr1 = pr; }
            else             { vs2 = ps; vr2 = pr; }
        } else if constexpr (B2P_CV > 0) {
            vs_b2p[m] = vsm0;
        }
    }
    // l=2: P2(4), Q2(4), R112(4) -> sG[0*9+4+m], A222(4) -> sG[1*9+4+m]
#pragma unroll 1
    for (int m = 0; m < 5; ++m) {
        float r16[16] = {};
        for (int fc = 0; fc < SP; ++fc)
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float g = sG[wid][fc * 9 + 4 + m][n][lane];
                const int row = fc * 4 + n;
#pragma unroll
                for (int k = 0; k < 16; ++k) r16[k] = fmaf(g, sC2[row * 16 + k], r16[k]);
            }
        if constexpr (C0 == 1) {
            float bm[4];
            if (m == 0)      { bm[0]=b[4][0]; bm[1]=b[4][1]; bm[2]=b[4][2]; bm[3]=b[4][3]; }
            else if (m == 1) { bm[0]=b[5][0]; bm[1]=b[5][1]; bm[2]=b[5][2]; bm[3]=b[5][3]; }
            else if (m == 2) { bm[0]=b[6][0]; bm[1]=b[6][1]; bm[2]=b[6][2]; bm[3]=b[6][3]; }
            else if (m == 3) { bm[0]=b[7][0]; bm[1]=b[7][1]; bm[2]=b[7][2]; bm[3]=b[7][3]; }
            else             { bm[0]=b[8][0]; bm[1]=b[8][1]; bm[2]=b[8][2]; bm[3]=b[8][3]; }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float g = bm[n];
                const int row = SP * 4 + n;
#pragma unroll
                for (int k = 0; k < 16; ++k) r16[k] = fmaf(g, sC2[row * 16 + k], r16[k]);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            feat[12 + c] = fmaf(r16[c], r16[4 + c], feat[12 + c]);
            sG[wid][0 * 9 + 4 + m][c][lane] = r16[8 + c];   // r112[m][c] in dead sG!
            sG[wid][1 * 9 + 4 + m][c][lane] = r16[12 + c];  // a222[m][c] in dead sG!
        }
        PQ2_16[(size_t)(2 * m + 0) * Np + i] = make_uint4(pk_h2(r16[0],r16[1]), pk_h2(r16[2],r16[3]), pk_h2(r16[4],r16[5]), pk_h2(r16[6],r16[7]));
        PQ2_16[(size_t)(2 * m + 1) * Np + i] = make_uint4(pk_h2(r16[8],r16[9]), pk_h2(r16[10],r16[11]), pk_h2(r16[12],r16[13]), pk_h2(r16[14],r16[15]));
    }
    // K3 path 0 (p112 M(r112) q112) -> feat[16..19]; path 1 (tr(M(a222)^3)) -> feat[20..23]
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float rv[5] = {sG[wid][4][c][lane], sG[wid][5][c][lane], sG[wid][6][c][lane], sG[wid][7][c][lane], sG[wid][8][c][lane]};
        float M[9]; ws_l2mat(rv, M);
        const float p0 = sG[wid][1][c][lane], p1 = sG[wid][2][c][lane], p2 = sG[wid][3][c][lane];
        const float q0 = sG[wid][10][c][lane], q1 = sG[wid][11][c][lane], q2 = sG[wid][12][c][lane];
        feat[16 + c] = p0*(M[0]*q0+M[1]*q1+M[2]*q2) + p1*(M[3]*q0+M[4]*q1+M[5]*q2) + p2*(M[6]*q0+M[7]*q1+M[8]*q2);
        float av[5] = {sG[wid][13][c][lane], sG[wid][14][c][lane], sG[wid][15][c][lane], sG[wid][16][c][lane], sG[wid][17][c][lane]};
        float MA[9], A2[9]; ws_l2mat(av, MA);
        float tr = 0.0f;
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b_ = 0; b_ < 3; ++b_) {
                A2[3*a+b_] = MA[3*a+0]*MA[0+b_] + MA[3*a+1]*MA[3+b_] + MA[3*a+2]*MA[6+b_];
                tr += A2[3*a+b_] * MA[3*b_+a];
            }
        feat[20 + c] = tr;
    }

    if constexpr (B2P_CM == 0) Vr16[i] = make_uint4(vr0, vr1, vr2, 0u);
    else if constexpr (B2P_CV > 0) {
        if (b2p16_out) reinterpret_cast<uint2*>(b2p16_out + i)[0] = make_uint2(pk_h2(vs_b2p[0], vs_b2p[1]), pk_h2(vs_b2p[2], 0.0f));
        else           vs_out[i] = make_float4(vs_b2p[0], vs_b2p[1], vs_b2p[2], 0.0f);
    }
    float xm[WX_M], e1 = 0.0f;
    if constexpr (VAR_CM) {
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) if (cc < cm_n) xm[cc] = sBx[cc];
    } else {
#pragma unroll
        for (int cc = 0; cc < WX_M; ++cc) xm[cc] = sBx[cc];
    }
#pragma unroll 1
    for (int hb = 0; hb < 2; ++hb) {
        float a8[8], sd8[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int h = hb * 8 + q;
            float z = sAl[h];
#pragma unroll
            for (int d = 0; d < 24; ++d) z = fmaf(feat[d], sW1[d * 16 + h], z);
            const float sg = 1.0f / (1.0f + __expf(-z)), a = z * sg;
            a8[q] = a; sd8[q] = sg + a * (1.0f - sg);
            e1 = fmaf(sU1[h], a, e1);
            if constexpr (VAR_CM) {
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) if (cc < cm_n) xm[cc] = fmaf(a, sWx[cc * 16 + h], xm[cc]);
            } else {
#pragma unroll
                for (int cc = 0; cc < WX_M; ++cc) xm[cc] = fmaf(a, sWx[cc * 16 + h], xm[cc]);
            }
        }
        if constexpr (B2P_CM == 0)
            Hh16[(size_t)hb * Np + i] = make_uint4(pk_h2(a8[0],a8[1]), pk_h2(a8[2],a8[3]), pk_h2(a8[4],a8[5]), pk_h2(a8[6],a8[7]));
        Sd16[(size_t)hb * Np + i] = make_uint4(pk_h2(sd8[0],sd8[1]), pk_h2(sd8[2],sd8[3]), pk_h2(sd8[4],sd8[5]), pk_h2(sd8[6],sd8[7]));
    }
    Eml[i] = W.scale * e1;
    if constexpr (B2P_CM == 0) {
        ws_store_send(W, i, pk_h2(xm[0], xm[1]), pk_h2(xm[2], xm[3]), vs0, vs1, vs2, send_q, send_vz);
    } else {
        if constexpr (B2P_CM == 2 && B2P_CV == 1) {
            if (b2p16_out) reinterpret_cast<uint2*>(b2p16_out + i)[1] = make_uint2(pk_h2(xm[0], xm[1]), 0u);
            else { xm_out[(size_t)i * 2 + 0] = xm[0]; xm_out[(size_t)i * 2 + 1] = xm[1]; }
        } else {
#pragma unroll
            for (int cc = 0; cc < 4; ++cc) if (cc < cm_n) xm_out[(size_t)i * cm_n + cc] = xm[cc];
        }
    }
}

template <int FC, int SP, int C0, int DG_MODE, int B2P_CM = 0, int B2P_CV = 0>
__global__ void __launch_bounds__(128) k_ws_l1_dG_l2d(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const uint4* __restrict__ Sd16, const uint4* __restrict__ dHh16,
    const uint4* __restrict__ dSend_q, const uint32_t* __restrict__ dSend_vz, const uint4* __restrict__ dVr16,
    const float* __restrict__ sw_in, const float* __restrict__ dXm_in, const float4* __restrict__ dVs_in,
    const uint4* __restrict__ PQ1_16, const uint4* __restrict__ PQ2_16,
    WsWeights W,
    float4* __restrict__ dG_sp_f32, uint4* __restrict__ dG_sp_16,
    float4* __restrict__ dG_c0_f32, uint4* __restrict__ dG_c0_16) {
    constexpr int SNc = FC * 4;
    constexpr bool VAR_CM = (B2P_CM > 0 && B2P_CV == 0);
    constexpr int WX_M = (B2P_CM > 0) ? B2P_CM : 4;
    constexpr int C1V_C = (B2P_CM > 0) ? ((B2P_CV > 0) ? 1 : 0) : 4;
    __shared__ float sC0[SNc * 8], sC1[SNc * 16], sC2[SNc * 16], sC1V[(C1V_C > 0) ? (SNc * C1V_C) : 1];
    __shared__ float sW1[24 * 16], sWx[WX_M * 16], sU1[(B2P_CM > 0) ? 16 : 1];
    const int tid = threadIdx.x, zt = blk_z[blockIdx.x];
    const int cm_n = VAR_CM ? W.Cm : WX_M;
    {
        const float* c0p = W.C1_0 + (size_t)zt * SNc * 8;
        for (int k = tid; k < SNc * 8; k += 128) sC0[k] = c0p[k];
        const float* c1p = W.C1F_1 + (size_t)zt * SNc * 16;
        for (int k = tid; k < SNc * 16; k += 128) sC1[k] = c1p[k];
        const float* c2p = W.C1F_2 + (size_t)zt * SNc * 16;
        for (int k = tid; k < SNc * 16; k += 128) sC2[k] = c2p[k];
        if constexpr (C1V_C > 0) {
            const float* cvp = W.C1V + (size_t)zt * SNc * C1V_C;
            for (int k = tid; k < SNc * C1V_C; k += 128) sC1V[k] = cvp[k];
        }
        for (int k = tid; k < 24 * 16; k += 128) sW1[k] = W.W1[k];
        if (tid < cm_n * 16) sWx[tid] = W.Wx[tid];
        if constexpr (B2P_CM > 0) { if (tid < 16) sU1[tid] = W.u1[zt * 16 + tid]; }
    }
    __syncthreads();
    const int i = blockIdx.x * 128 + tid;
    if (i >= Np || orig_of[i] < 0) return;

    float dsm[WX_M], dvs[3][2] = {}, dvr[3][2] = {};
    float sc_sw = 0.0f;
    if constexpr (B2P_CM == 0) {
        const uint4 dsq = __ldg(dSend_q + i);
        const uint32_t dsvz = __ldg(dSend_vz + i);
        const uint4 dvr_u = __ldg(dVr16 + i);
        unp_h2(dsq.x, dsm[0], dsm[1]); unp_h2(dsq.y, dsm[2], dsm[3]);
        unp_h2(dsq.z, dvs[0][0], dvs[0][1]); unp_h2(dsq.w, dvs[1][0], dvs[1][1]); unp_h2(dsvz, dvs[2][0], dvs[2][1]);
        unp_h2(dvr_u.x, dvr[0][0], dvr[0][1]); unp_h2(dvr_u.y, dvr[1][0], dvr[1][1]); unp_h2(dvr_u.z, dvr[2][0], dvr[2][1]);
    } else {
        sc_sw = W.scale * __ldg(sw_in + i);
        if constexpr (VAR_CM) {
#pragma unroll
            for (int c = 0; c < 4; ++c) if (c < cm_n) dsm[c] = __ldg(dXm_in + (size_t)i * cm_n + c);
        } else {
#pragma unroll
            for (int c = 0; c < B2P_CM; ++c) dsm[c] = __ldg(dXm_in + (size_t)i * B2P_CM + c);
        }
        if constexpr (B2P_CV > 0) {
            const float4 dv4 = __ldg(dVs_in + i);
            dvs[0][0] = dv4.x; dvs[1][0] = dv4.y; dvs[2][0] = dv4.z;
        }
    }

    float df[24] = {};
#pragma unroll 1
    for (int hb = 0; hb < 2; ++hb) {
        const uint4 sdu = __ldg(Sd16 + (size_t)hb * Np + i);
        float sd8[8], da8[8] = {};
        unp_h2(sdu.x, sd8[0], sd8[1]); unp_h2(sdu.y, sd8[2], sd8[3]);
        unp_h2(sdu.z, sd8[4], sd8[5]); unp_h2(sdu.w, sd8[6], sd8[7]);
        if constexpr (B2P_CM == 0) {
            const uint4 dhu = __ldg(dHh16 + (size_t)hb * Np + i);
            unp_h2(dhu.x, da8[0], da8[1]); unp_h2(dhu.y, da8[2], da8[3]);
            unp_h2(dhu.z, da8[4], da8[5]); unp_h2(dhu.w, da8[6], da8[7]);
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int h = hb * 8 + q;
            float dh = (B2P_CM > 0) ? (sc_sw * sU1[h]) : da8[q];
            if constexpr (VAR_CM) {
#pragma unroll
                for (int c = 0; c < 4; ++c) if (c < cm_n) dh = fmaf(dsm[c], sWx[c * 16 + h], dh);
            } else {
#pragma unroll
                for (int c = 0; c < WX_M; ++c) dh = fmaf(dsm[c], sWx[c * 16 + h], dh);
            }
            const float dz = dh * sd8[q];
#pragma unroll
            for (int d = 0; d < 24; ++d) df[d] = fmaf(dz, sW1[d * 16 + h], df[d]);
        }
    }

    float p1[3][4], q1[3][4], p112[3][4], q112[3][4];
    for (int m = 0; m < 3; ++m) {
        const uint4 u0 = __ldg(PQ1_16 + (size_t)(2 * m + 0) * Np + i), u1 = __ldg(PQ1_16 + (size_t)(2 * m + 1) * Np + i);
        unp_h2(u0.x, p1[m][0], p1[m][1]); unp_h2(u0.y, p1[m][2], p1[m][3]);
        unp_h2(u0.z, q1[m][0], q1[m][1]); unp_h2(u0.w, q1[m][2], q1[m][3]);
        unp_h2(u1.x, p112[m][0], p112[m][1]); unp_h2(u1.y, p112[m][2], p112[m][3]);
        unp_h2(u1.z, q112[m][0], q112[m][1]); unp_h2(u1.w, q112[m][2], q112[m][3]);
    }
    float p2[5][4], q2[5][4], r112[5][4], a222[5][4];
    for (int m = 0; m < 5; ++m) {
        const uint4 u0 = __ldg(PQ2_16 + (size_t)(2 * m + 0) * Np + i), u1 = __ldg(PQ2_16 + (size_t)(2 * m + 1) * Np + i);
        unp_h2(u0.x, p2[m][0], p2[m][1]); unp_h2(u0.y, p2[m][2], p2[m][3]);
        unp_h2(u0.z, q2[m][0], q2[m][1]); unp_h2(u0.w, q2[m][2], q2[m][3]);
        unp_h2(u1.x, r112[m][0], r112[m][1]); unp_h2(u1.y, r112[m][2], r112[m][3]);
        unp_h2(u1.z, a222[m][0], a222[m][1]); unp_h2(u1.w, a222[m][2], a222[m][3]);
    }
    float dp112[3][4], dq112[3][4], dr112[5][4], da222[5][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float rv[5] = {r112[0][c], r112[1][c], r112[2][c], r112[3][c], r112[4][c]};
        float M[9]; ws_l2mat(rv, M);
        const float xb0 = df[16 + c];
        const float pp[3] = {p112[0][c], p112[1][c], p112[2][c]}, qq[3] = {q112[0][c], q112[1][c], q112[2][c]};
        for (int a = 0; a < 3; ++a) {
            dp112[a][c] = xb0 * (M[3*a+0]*qq[0] + M[3*a+1]*qq[1] + M[3*a+2]*qq[2]);
            dq112[a][c] = xb0 * (M[0+a]*pp[0]   + M[3+a]*pp[1]   + M[6+a]*pp[2]);
        }
        float dM[9];
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) dM[3*a+b] = xb0 * pp[a] * qq[b];
        float dr5[5]; ws_l2mat_adj(dM, dr5);
        for (int m = 0; m < 5; ++m) dr112[m][c] = dr5[m];

        float av[5] = {a222[0][c], a222[1][c], a222[2][c], a222[3][c], a222[4][c]};
        float MA[9], dMA[9]; ws_l2mat(av, MA);
        const float xb1 = 3.0f * df[20 + c];
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b)
            dMA[3*a+b] = xb1 * (MA[3*a+0]*MA[0+b] + MA[3*a+1]*MA[3+b] + MA[3*a+2]*MA[6+b]); // symmetric MA -> (MA^2)^T = MA^2
        float da5[5]; ws_l2mat_adj(dMA, da5);
        for (int m = 0; m < 5; ++m) da222[m][c] = da5[m];
    }

    // Store dG[fc][9][4]: 9 float4s (FP32) or 5 uint4s (80 B = 9 lm x 4 half/bf16, padded to 10 pairs = 5 uint4s)
    for (int fc = 0; fc < FC; ++fc) {
        float dg[9][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int row = fc * 4 + n;
            float v0 = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) v0 = fmaf(df[c], sC0[row * 8 + c], v0);
            dg[0][n] = v0;
#pragma unroll
            for (int m = 0; m < 3; ++m) {
                float vm = 0.0f;
                if constexpr (B2P_CM == 0)
                    vm = dvs[m][0]*sC1V[row*4+0] + dvs[m][1]*sC1V[row*4+1] + dvr[m][0]*sC1V[row*4+2] + dvr[m][1]*sC1V[row*4+3];
                else if constexpr (B2P_CV > 0)
                    vm = dvs[m][0] * sC1V[row];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    vm = fmaf(df[8+c]*q1[m][c], sC1[row*16 + c], fmaf(df[8+c]*p1[m][c], sC1[row*16 + 4 + c], vm));
                    vm = fmaf(dp112[m][c], sC1[row*16 + 8 + c], fmaf(dq112[m][c], sC1[row*16 + 12 + c], vm));
                }
                dg[1 + m][n] = vm;
            }
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                float vm = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    vm = fmaf(df[12+c]*q2[m][c], sC2[row*16 + c], fmaf(df[12+c]*p2[m][c], sC2[row*16 + 4 + c], vm));
                    vm = fmaf(dr112[m][c], sC2[row*16 + 8 + c], fmaf(da222[m][c], sC2[row*16 + 12 + c], vm));
                }
                dg[4 + m][n] = vm;
            }
        }
        auto store_l2 = [&](size_t idx, float4* f32p, uint4* u16p) {
            if constexpr (DG_MODE == 0) {
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) f32p[idx * 9 + lm] = make_float4(dg[lm][0], dg[lm][1], dg[lm][2], dg[lm][3]);
            } else if constexpr (DG_MODE == 1) {
                u16p[idx*5+0] = make_uint4(pk_h2(dg[0][0],dg[0][1]), pk_h2(dg[0][2],dg[0][3]), pk_h2(dg[1][0],dg[1][1]), pk_h2(dg[1][2],dg[1][3]));
                u16p[idx*5+1] = make_uint4(pk_h2(dg[2][0],dg[2][1]), pk_h2(dg[2][2],dg[2][3]), pk_h2(dg[3][0],dg[3][1]), pk_h2(dg[3][2],dg[3][3]));
                u16p[idx*5+2] = make_uint4(pk_h2(dg[4][0],dg[4][1]), pk_h2(dg[4][2],dg[4][3]), pk_h2(dg[5][0],dg[5][1]), pk_h2(dg[5][2],dg[5][3]));
                u16p[idx*5+3] = make_uint4(pk_h2(dg[6][0],dg[6][1]), pk_h2(dg[6][2],dg[6][3]), pk_h2(dg[7][0],dg[7][1]), pk_h2(dg[7][2],dg[7][3]));
                u16p[idx*5+4] = make_uint4(pk_h2(dg[8][0],dg[8][1]), pk_h2(dg[8][2],dg[8][3]), 0u, 0u);
            } else {
                u16p[idx*5+0] = make_uint4(pk_bf2(dg[0][0],dg[0][1]), pk_bf2(dg[0][2],dg[0][3]), pk_bf2(dg[1][0],dg[1][1]), pk_bf2(dg[1][2],dg[1][3]));
                u16p[idx*5+1] = make_uint4(pk_bf2(dg[2][0],dg[2][1]), pk_bf2(dg[2][2],dg[2][3]), pk_bf2(dg[3][0],dg[3][1]), pk_bf2(dg[3][2],dg[3][3]));
                u16p[idx*5+2] = make_uint4(pk_bf2(dg[4][0],dg[4][1]), pk_bf2(dg[4][2],dg[4][3]), pk_bf2(dg[5][0],dg[5][1]), pk_bf2(dg[5][2],dg[5][3]));
                u16p[idx*5+3] = make_uint4(pk_bf2(dg[6][0],dg[6][1]), pk_bf2(dg[6][2],dg[6][3]), pk_bf2(dg[7][0],dg[7][1]), pk_bf2(dg[7][2],dg[7][3]));
                u16p[idx*5+4] = make_uint4(pk_bf2(dg[8][0],dg[8][1]), pk_bf2(dg[8][2],dg[8][3]), 0u, 0u);
            }
        };
        if (fc < SP) store_l2((size_t)fc * Np + i, dG_sp_f32, dG_sp_16);
        else         store_l2((size_t)i * C0 + (fc - SP), dG_c0_f32, dG_c0_16);
    }
}

#ifdef LOUPT_WS_SPILL_FIX
#define WS_L1B_MINB ((DG_MODE == 0) ? 3 : ((HAS_QUAD) ? 4 : ((NB == 8) ? 4 : ((C0 == 1 && !USE_HFMA2) ? 5 : 6))))
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define WS_L1B_MINB ((DG_MODE == 0) ? 3 : ((HAS_QUAD) ? 4 : (((C0 == 1 && !USE_HFMA2) || NB == 8) ? 5 : 6)))
#else
#define WS_L1B_MINB ((DG_MODE == 0) ? 3 : ((HAS_QUAD) ? 4 : (((C0 == 1 && !USE_HFMA2) || NB == 8) ? 5 : 6)))
#endif
#endif
template <int SP, int C0, int DG_MODE, bool R2 = false, bool HAS_DIR = false, bool USE_HFMA2 = false, bool HAS_QUAD = false, bool FUSE_MD = false, int NB = 4, bool PAIR_RTAB = false>
__global__ void __launch_bounds__(128, WS_L1B_MINB) k_ws_l1_bwd_l2(
    int Np, const int* __restrict__ blk_z, const int* __restrict__ orig_of,
    const int* __restrict__ w_off, const float4* __restrict__ vec_ws,
    const float* __restrict__ s0_in, const float4* __restrict__ sp0_in,
    const float4* __restrict__ dG_sp_f32, const uint4* __restrict__ dG_sp_16,
    const float4* __restrict__ dG_c0_f32, const uint4* __restrict__ dG_c0_16,
    WsWeights W, const float* __restrict__ Finit, float* __restrict__ F,
    float* __restrict__ dS0_out, float4* __restrict__ dSP0_out, uint4* __restrict__ dSP0_16_out,
    WsMdFuse md = {}) {
    constexpr bool USE_L1RTAB = (!R2 && DG_MODE > 0 && NB == 4 && !PAIR_RTAB);
    constexpr int NCH = NB / 4;
    constexpr bool NB8 = (NB == 8);
    constexpr bool DG_I16 = (NB8 && DG_MODE == 2);
    __shared__ float4 sSh[kWsE4 ? 32 : 1];
    __shared__ __align__(16) float4 sR[USE_L1RTAB ? (NB * 64) : 1];  // [NB][64] exact FP32 Hermite cubic (4 or 8 KB smem)
    __shared__ int s_trig[FUSE_MD ? 3 : 1];
    if constexpr (kWsE4 || USE_L1RTAB || FUSE_MD) {
        if constexpr (kWsE4) { if (threadIdx.x < 32) sSh[threadIdx.x] = W.sh[threadIdx.x]; }
        if constexpr (USE_L1RTAB) {
#pragma unroll
            for (int k = 0; k < NB * 64; k += 128) sR[k + threadIdx.x] = W.l1rtab_f[k + threadIdx.x];
        }
        if constexpr (FUSE_MD) { if (threadIdx.x < 3) s_trig[threadIdx.x] = 0; }
        __syncthreads();
    }
    const int i = blockIdx.x * 128 + threadIdx.x;
    const bool active = (i < Np && orig_of[i] >= 0);
    if constexpr (!FUSE_MD) {
        if (!active) return;
    }
    const int zt = blk_z[blockIdx.x];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    if (!FUSE_MD || active) {
    const int w = i >> 5, lane = i & 31;
    const float4 pi = kWsE4 ? __ldg(W.pos_s + i) : make_float4(0,0,0,0);
    constexpr float S3 = 1.7320508075688772f, S5 = 2.23606797749979f, S15 = 3.872983346207417f;

    const float qi = (C0 > 0 && !HAS_DIR) ? __ldg(s0_in + i) : 0.0f;
    const float4 spi = (C0 == 1 && HAS_DIR) ? __ldg(sp0_in + i) : make_float4(0,0,0,0);
    float dsi = 0.0f, dpix = 0.0f, dpiy = 0.0f, dpiz = 0.0f;
    float dqi_q[HAS_QUAD ? 5 : 1] = {};

    if constexpr (DG_MODE == 0) {
        auto load_g9_f32 = [&](size_t idx, const float4* f32p, float (&g)[9][4]) {
#pragma unroll
            for (int lm = 0; lm < 9; ++lm) {
                const float4 f = __ldg(f32p + idx * 9 + lm);
                g[lm][0]=f.x; g[lm][1]=f.y; g[lm][2]=f.z; g[lm][3]=f.w;
            }
        };
        float gi_c0[9][4];
        if constexpr (C0 == 1) load_g9_f32((size_t)i, dG_c0_f32, gi_c0);
        float qi_q[HAS_QUAD ? 5 : 1];
        if constexpr (C0 == 1 && HAS_QUAD) {
            const float* qp = W.sq0_f + (size_t)i * 5;
            qi_q[0]=qp[0]; qi_q[1]=qp[1]; qi_q[2]=qp[2]; qi_q[3]=qp[3]; qi_q[4]=qp[4];
        }
        const float4* dG_zi_f  = dG_sp_f32 + (size_t)(zt * NCH + 0) * Np * 9;
        const float4* dG_zi_f1 = NB8 ? (dG_sp_f32 + (size_t)(zt * NCH + 1) * Np * 9) : nullptr;
        for (int s = 0; s < SP; ++s) {
            const int e0 = w_off[w * (SP + 1) + s], e1 = w_off[w * (SP + 1) + s + 1];
            if (e0 == e1) continue;
            float gi_sp[9][4];
            float gi_sp1[NB8 ? 9 : 1][4];
            load_g9_f32((size_t)(s * NCH + 0) * Np + i, dG_sp_f32, gi_sp);
            if constexpr (NB8) load_g9_f32((size_t)(s * NCH + 1) * Np + i, dG_sp_f32, gi_sp1);
#pragma unroll 1
            for (int r = e0; r < e1; ++r) {
                int j; float vx, vy, vz;
                if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                [[maybe_unused]] float cap_r = 0.0f;
                if constexpr (kWsStoCap) if (W.sto_cap) {
                    float r2c = vx * vx + vy * vy + vz * vz;
                    ws_sto_cap_fwd(zt, s, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
                }
                float ir, ux, uy, uz, phi[NB], dphi[NB];
                float phi_j[NB == 4 ? 4 : 1], dphi_j[NB == 4 ? 4 : 1];
                float phi_ci[NB == 4 ? 4 : 1], dphi_ci[NB == 4 ? 4 : 1], phi_cj[NB == 4 ? 4 : 1], dphi_cj[NB == 4 ? 4 : 1];
                if constexpr (NB == 4) {
                    if constexpr (PAIR_RTAB) {
                        const float r2 = vx * vx + vy * vy + vz * vz;
                        if (r2 >= W.rc1 * W.rc1) continue;
                        float dsc;
                        if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc = (2.0f * WS_L1_PR_NI) * W.irc1; }
                        else              { ir = rsqrtf(r2 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc = W.l1_idu; }
                        float p4[4], dp4[4];
                        ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, p4, dp4);
#pragma unroll
                        for (int n = 0; n < 4; ++n) { phi[n] = p4[n]; dphi[n] = dp4[n]; }
                        if (s != zt) {
                            ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)s * W.Fc + zt) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, phi_j, dphi_j);
                        } else {
#pragma unroll
                            for (int n = 0; n < 4; ++n) { phi_j[n] = p4[n]; dphi_j[n] = dp4[n]; }
                        }
                        if constexpr (C0 == 1) {
                            ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, phi_ci, dphi_ci);
                            if (s != zt) {
                                ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)s * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, phi_cj, dphi_cj);
                            } else {
#pragma unroll
                                for (int n = 0; n < 4; ++n) { phi_cj[n] = phi_ci[n]; dphi_cj[n] = dphi_ci[n]; }
                            }
                        }
                    } else {
                        if constexpr (USE_L1RTAB) {
                            const float r2 = vx * vx + vy * vy + vz * vz;
                            if (r2 >= W.rc1 * W.rc1) continue;
                            ir = rsqrtf(r2 + 1e-30f);
                            ux = vx * ir; uy = vy * ir; uz = vz * ir;
                            const float t = (r2 * ir) * W.l1_idu;
                            const int idx = min((int)t, 63);
                            const float f = t - (float)idx;
#pragma unroll
                            for (int n = 0; n < NB; ++n) {
                                const float4 c = sR[n * 64 + idx];
                                const float t2 = fmaf(c.w, f, c.z);
                                const float t1 = fmaf(t2, f, c.y);
                                phi[n]  = fmaf(t1, f, c.x);
                                dphi[n] = fmaf(fmaf(c.w, f, t2), f, t1) * W.l1_idu;
                            }
                        } else {
                            if (!ws_edge_geo<NB, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
                        }
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            phi_j[n] = phi[n]; dphi_j[n] = dphi[n];
                            if constexpr (C0 == 1) { phi_ci[n] = phi_cj[n] = phi[n]; dphi_ci[n] = dphi_cj[n] = dphi[n]; }
                        }
                    }
                } else {
                    if (!ws_edge_geo<NB, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
                }
                const float y[9] = { 1.0f, S3*ux, S3*uy, S3*uz,
                                     S15*(ux*uz), S15*(ux*uy), S5*(uy*uy - 0.5f*(ux*ux + uz*uz)),
                                     S15*(uy*uz), (0.5f*S15)*(uz*uz - ux*ux) };
                float gj_sp[NB8 ? 1 : 9][4];
                if constexpr (!NB8) load_g9_f32((size_t)j, dG_zi_f, gj_sp);
                float t[9], B = 0.0f;
                float px_eff = 0.0f, py_eff = 0.0f, pz_eff = 0.0f;
                float qgx = 0.0f, qgy = 0.0f, qgz = 0.0f;
#pragma unroll
                for (int lm = 0; lm < 9; ++lm) {
                    const float sg = (lm >= 1 && lm <= 3) ? -1.0f : 1.0f;
                    float al = 0.0f, bl = 0.0f;
                    if constexpr (NB8) {
                        const float4 f0 = __ldg(dG_zi_f  + (size_t)j * 9 + lm);
                        const float4 f1 = __ldg(dG_zi_f1 + (size_t)j * 9 + lm);
                        const float ge0 = fmaf(sg, f0.x, gi_sp[lm][0]),  ge1 = fmaf(sg, f0.y, gi_sp[lm][1]);
                        const float ge2 = fmaf(sg, f0.z, gi_sp[lm][2]),  ge3 = fmaf(sg, f0.w, gi_sp[lm][3]);
                        const float ge4 = fmaf(sg, f1.x, gi_sp1[lm][0]), ge5 = fmaf(sg, f1.y, gi_sp1[lm][1]);
                        const float ge6 = fmaf(sg, f1.z, gi_sp1[lm][2]), ge7 = fmaf(sg, f1.w, gi_sp1[lm][3]);
                        al = fmaf(ge7, phi[7],  fmaf(ge6, phi[6],  fmaf(ge5, phi[5],  fmaf(ge4, phi[4],
                             fmaf(ge3, phi[3],  fmaf(ge2, phi[2],  fmaf(ge1, phi[1],  ge0 * phi[0])))))));
                        bl = fmaf(ge7, dphi[7], fmaf(ge6, dphi[6], fmaf(ge5, dphi[5], fmaf(ge4, dphi[4],
                             fmaf(ge3, dphi[3], fmaf(ge2, dphi[2], fmaf(ge1, dphi[1], ge0 * dphi[0])))))));
                    } else if constexpr (NB == 4) {
                        if (PAIR_RTAB && s != zt) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                al = fmaf(gi_sp[lm][n], phi[n],  fmaf(sg * gj_sp[lm][n], phi_j[n],  al));
                                bl = fmaf(gi_sp[lm][n], dphi[n], fmaf(sg * gj_sp[lm][n], dphi_j[n], bl));
                            }
                        } else {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const float ge = fmaf(sg, gj_sp[lm][n], gi_sp[lm][n]);
                                al = fmaf(ge, phi[n], al);
                                bl = fmaf(ge, dphi[n], bl);
                            }
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const float ge = fmaf(sg, gj_sp[lm][n], gi_sp[lm][n]);
                            al = fmaf(ge, phi[n], al);
                            bl = fmaf(ge, dphi[n], bl);
                        }
                    }
                    t[lm] = al; B = fmaf(y[lm], bl, B);
                }
                if constexpr (C0 == 1) {
                    float wi_c, wj_c;
                    float4 spj = {};
                    if constexpr (HAS_DIR) {
                        spj = __ldg(sp0_in + j);
                        wi_c = spi.w - (spi.x * ux + spi.y * uy + spi.z * uz);
                        wj_c = spj.w + (spj.x * ux + spj.y * uy + spj.z * uz);
                    } else {
                        wi_c = qi; wj_c = __ldg(s0_in + j);
                    }
                    float s2[HAS_QUAD ? 5 : 1], qj_q[HAS_QUAD ? 5 : 1];
                    if constexpr (HAS_QUAD) {
                        ws_eval_s2(ux, uy, uz, s2);
                        const float* qp = W.sq0_f + (size_t)j * 5;
                        qj_q[0]=qp[0]; qj_q[1]=qp[1]; qj_q[2]=qp[2]; qj_q[3]=qp[3]; qj_q[4]=qp[4];
                        wi_c = fmaf(qi_q[0], s2[0], fmaf(qi_q[1], s2[1], fmaf(qi_q[2], s2[2], fmaf(qi_q[3], s2[3], fmaf(qi_q[4], s2[4], wi_c)))));
                        wj_c = fmaf(qj_q[0], s2[0], fmaf(qj_q[1], s2[1], fmaf(qj_q[2], s2[2], fmaf(qj_q[3], s2[3], fmaf(qj_q[4], s2[4], wj_c)))));
                    }
                    float gj_c[9][4];
                    load_g9_f32((size_t)j, dG_c0_f32, gj_c);
                    float al_i = 0.0f, al_j = 0.0f;
#pragma unroll
                    for (int lm = 0; lm < 9; ++lm) {
                        const float sg = (lm >= 1 && lm <= 3) ? -1.0f : 1.0f;
                        float ip=0, idp=0, jp=0, jdp=0;
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            if constexpr (NB == 4) {
                                ip = fmaf(gi_c0[lm][n], phi_ci[n], ip); idp = fmaf(gi_c0[lm][n], dphi_ci[n], idp);
                                jp = fmaf(gj_c[lm][n],  phi_cj[n], jp); jdp = fmaf(gj_c[lm][n],  dphi_cj[n], jdp);
                            } else {
                                ip = fmaf(gi_c0[lm][n], phi[n], ip); idp = fmaf(gi_c0[lm][n], dphi[n], idp);
                                jp = fmaf(gj_c[lm][n],  phi[n], jp); jdp = fmaf(gj_c[lm][n],  dphi[n], jdp);
                            }
                        }
                        if constexpr (HAS_DIR || HAS_QUAD) al_i = fmaf(y[lm], ip, al_i);
                        al_j = fmaf(sg * y[lm], jp, al_j);
                        t[lm] += wj_c * ip + (sg * wi_c) * jp;
                        B = fmaf(y[lm], wj_c * idp + (sg * wi_c) * jdp, B);
                    }
                    dsi += al_j;
                    if constexpr (HAS_DIR) {
                        dpix = fmaf(-al_j, ux, dpix); dpiy = fmaf(-al_j, uy, dpiy); dpiz = fmaf(-al_j, uz, dpiz);
                        px_eff = fmaf(al_j, spi.x, fmaf(-al_i, spj.x, px_eff));
                        py_eff = fmaf(al_j, spi.y, fmaf(-al_i, spj.y, py_eff));
                        pz_eff = fmaf(al_j, spi.z, fmaf(-al_i, spj.z, pz_eff));
                    }
                    if constexpr (HAS_QUAD) {
                        float qeff[5];
#pragma unroll
                        for (int m = 0; m < 5; ++m) {
                            dqi_q[m] = fmaf(al_j, s2[m], dqi_q[m]);
                            qeff[m]  = fmaf(al_i, qj_q[m], al_j * qi_q[m]);
                        }
                        ws_add_s2_grad(qeff, ux, uy, uz, qgx, qgy, qgz);
                    }
                }
                const float gx = S3*t[1] + S15*(t[4]*uz + t[5]*uy - t[8]*ux) - S5*t[6]*ux - px_eff + qgx;
                const float gy = S3*t[2] + S15*(t[5]*ux + t[7]*uz) + 2.0f*S5*t[6]*uy - py_eff + qgy;
                const float gz = S3*t[3] + S15*(t[4]*ux + t[7]*uy + t[8]*uz) - S5*t[6]*uz - pz_eff + qgz;
                float efx, efy, efz;
                if constexpr (R2) {
                    efx = -ir * gx - B * ux;
                    efy = -ir * gy - B * uy;
                    efz = -ir * gz - B * uz;
                } else {
                    const float sl = ux * gx + uy * gy + uz * gz;
                    const float cu = B - ir * sl;
                    efx = -ir * gx - cu * ux;
                    efy = -ir * gy - cu * uy;
                    efz = -ir * gz - cu * uz;
                }
                if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, s, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
                fx += efx; fy += efy; fz += efz;
            }
        }
    } else {
        // V9b Packed uint4 streaming path (DG_MODE == 1 FP16 / 2 BF16):
        // For C0==1, stages gi_c0 & gi_sp in 0-bank-conflict smem sGi[36][128] (18 KB, 0 __syncthreads()!)
        // freeing 36 regs -> REG <= 88, STACK:0, 5 blocks/SM (640 thr/SM = 2.5x V8 occupancy) on B200 & A100!
        // For C0==0, keeps gi_sp in 18 regs (REG ~ 70-79, STACK:0, 6 blocks/SM, 0 smem)!
        constexpr bool USE_SGI = (C0 == 1);
        constexpr bool USE_SGI_SP = (C0 == 1 || NB8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        constexpr bool STAGE_SPI = (USE_SGI && HAS_DIR);
#else
        constexpr bool STAGE_SPI = false; // V12-2: sm_80 wins keeping spi/spj in regs at 5 blk/SM (avoids +0.05..0.14 ns reload tax!)
#endif
        __shared__ uint32_t sGi_c0[USE_SGI ? 18 : 1][USE_SGI ? 128 : 1];
        __shared__ uint32_t sGi_sp[USE_SGI_SP ? 18 : 1][USE_SGI_SP ? 128 : 1];
        __shared__ uint32_t sGi_sp1[NB8 ? 18 : 1][NB8 ? 128 : 1];
        __shared__ float sSpi[STAGE_SPI ? 4 : 1][STAGE_SPI ? 128 : 1];  // V11-4/V12-2: sm_100 only!
        __shared__ float sSq0[(USE_SGI && HAS_QUAD) ? 5 : 1][(USE_SGI && HAS_QUAD) ? 128 : 1];
        const int tid = threadIdx.x;
        if constexpr (STAGE_SPI) {
            sSpi[0][tid] = spi.x; sSpi[1][tid] = spi.y; sSpi[2][tid] = spi.z; sSpi[3][tid] = spi.w;
        }
        if constexpr (USE_SGI && HAS_QUAD) {
            const uint4 qu = __ldg(W.sq0_16 + i);
            float q0, q1, q2, q3, q4, dum;
            unp_h2(qu.x, q0, q1); unp_h2(qu.y, q2, q3); unp_h2(qu.z, q4, dum);
            sSq0[0][tid] = q0; sSq0[1][tid] = q1; sSq0[2][tid] = q2; sSq0[3][tid] = q3; sSq0[4][tid] = q4;
        }
        auto unp2 = [](uint32_t u) -> float2 {
            if constexpr (DG_I16)       return unp_i16(u);
            else if constexpr (DG_MODE == 1) return __half22float2(*reinterpret_cast<const __half2*>(&u));
            else                        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
        };
        if constexpr (USE_SGI) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 u = __ldg(dG_c0_16 + (size_t)i * 5 + q);
                sGi_c0[q * 4 + 0][tid] = u.x; sGi_c0[q * 4 + 1][tid] = u.y;
                sGi_c0[q * 4 + 2][tid] = u.z; sGi_c0[q * 4 + 3][tid] = u.w;
            }
            const uint2 u8 = __ldg(reinterpret_cast<const uint2*>(dG_c0_16 + (size_t)i * 5 + 4));
            sGi_c0[16][tid] = u8.x; sGi_c0[17][tid] = u8.y;
        }
        const uint4* dG_zi_u  = dG_sp_16 + (size_t)(zt * NCH) * Np * 5;
        const uint4* dG_zi_u1 = NB8 ? (dG_sp_16 + (size_t)(zt * NCH + 1) * Np * 5) : nullptr;
        for (int s = 0; s < SP; ++s) {
            const int e0 = w_off[w * (SP + 1) + s], e1 = w_off[w * (SP + 1) + s + 1];
            if (e0 == e1) continue;
            uint4 gi_sp_u[USE_SGI_SP ? 1 : 4];
            uint2 gi_sp_8 = make_uint2(0u, 0u);
            float si0_0 = 1.0f, si0_1 = 1.0f, si1_0 = 1.0f, si1_1 = 1.0f;
            if constexpr (USE_SGI_SP) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 u = __ldg(dG_sp_16 + ((size_t)(s * NCH) * Np + i) * 5 + q);
                    sGi_sp[q * 4 + 0][tid] = u.x; sGi_sp[q * 4 + 1][tid] = u.y;
                    sGi_sp[q * 4 + 2][tid] = u.z; sGi_sp[q * 4 + 3][tid] = u.w;
                }
                if constexpr (DG_I16) {
                    const uint4 u8 = __ldg(dG_sp_16 + ((size_t)(s * NCH) * Np + i) * 5 + 4);
                    sGi_sp[16][tid] = u8.x; sGi_sp[17][tid] = u8.y;
                    si0_0 = __uint_as_float(u8.z); si0_1 = __uint_as_float(u8.w);
                } else {
                    const uint2 u8 = __ldg(reinterpret_cast<const uint2*>(dG_sp_16 + ((size_t)(s * NCH) * Np + i) * 5 + 4));
                    sGi_sp[16][tid] = u8.x; sGi_sp[17][tid] = u8.y;
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) gi_sp_u[q] = __ldg(dG_sp_16 + ((size_t)(s * NCH) * Np + i) * 5 + q);
                gi_sp_8 = __ldg(reinterpret_cast<const uint2*>(dG_sp_16 + ((size_t)(s * NCH) * Np + i) * 5 + 4));
            }
            if constexpr (NB8) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 u = __ldg(dG_sp_16 + ((size_t)(s * NCH + 1) * Np + i) * 5 + q);
                    sGi_sp1[q * 4 + 0][tid] = u.x; sGi_sp1[q * 4 + 1][tid] = u.y;
                    sGi_sp1[q * 4 + 2][tid] = u.z; sGi_sp1[q * 4 + 3][tid] = u.w;
                }
                if constexpr (DG_I16) {
                    const uint4 u8 = __ldg(dG_sp_16 + ((size_t)(s * NCH + 1) * Np + i) * 5 + 4);
                    sGi_sp1[16][tid] = u8.x; sGi_sp1[17][tid] = u8.y;
                    si1_0 = __uint_as_float(u8.z); si1_1 = __uint_as_float(u8.w);
                } else {
                    const uint2 u8 = __ldg(reinterpret_cast<const uint2*>(dG_sp_16 + ((size_t)(s * NCH + 1) * Np + i) * 5 + 4));
                    sGi_sp1[16][tid] = u8.x; sGi_sp1[17][tid] = u8.y;
                }
            }
#pragma unroll 1
            for (int r = e0; r < e1; ++r) {
                int j; float vx, vy, vz;
                if (!ws_load_edge<kWsE4>(vec_ws, W.eid1, (size_t)r * 32 + lane, pi, W.pos_s, sSh, j, vx, vy, vz)) continue;
                [[maybe_unused]] float cap_r = 0.0f;
                if constexpr (kWsStoCap) if (W.sto_cap) {
                    float r2c = vx * vx + vy * vy + vz * vz;
                    ws_sto_cap_fwd(zt, s, W.sto_cap_w, vx, vy, vz, r2c, cap_r);
                }
                float ir, ux, uy, uz, phi[NB], dphi[NB];
                float phi_j[NB == 4 ? 4 : 1], dphi_j[NB == 4 ? 4 : 1];
                float phi_ci[NB == 4 ? 4 : 1], dphi_ci[NB == 4 ? 4 : 1], phi_cj[NB == 4 ? 4 : 1], dphi_cj[NB == 4 ? 4 : 1];
                if constexpr (NB == 4) {
                    if constexpr (PAIR_RTAB) {
                        const float r2 = vx * vx + vy * vy + vz * vz;
                        if (r2 >= W.rc1 * W.rc1) continue;
                        float dsc;
                        if constexpr (R2) { ir = W.irc1; ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc = (2.0f * WS_L1_PR_NI) * W.irc1; }
                        else              { ir = rsqrtf(r2 + 1e-30f); ux = vx * ir; uy = vy * ir; uz = vz * ir; dsc = W.l1_idu; }
                        float p4[4], dp4[4];
                        ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + s) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, p4, dp4);
#pragma unroll
                        for (int n = 0; n < 4; ++n) { phi[n] = p4[n]; dphi[n] = dp4[n]; }
                        if (s != zt) {
                            ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)s * W.Fc + zt) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, phi_j, dphi_j);
                        } else {
#pragma unroll
                            for (int n = 0; n < 4; ++n) { phi_j[n] = p4[n]; dphi_j[n] = dp4[n]; }
                        }
                        if constexpr (C0 == 1) {
                            ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)zt * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, phi_ci, dphi_ci);
                            if (s != zt) {
                                ws_eval_l1_rtab4<true, R2>(r2, ir, W.l1rtab_f + ((size_t)s * W.Fc + SP) * 4 * WS_L1_PR_NI, W.l1_idu, dsc, phi_cj, dphi_cj);
                            } else {
#pragma unroll
                                for (int n = 0; n < 4; ++n) { phi_cj[n] = phi_ci[n]; dphi_cj[n] = dphi_ci[n]; }
                            }
                        }
                    } else {
                        if constexpr (USE_L1RTAB) {
                            const float r2 = vx * vx + vy * vy + vz * vz;
                            if (r2 >= W.rc1 * W.rc1) continue;
                            ir = rsqrtf(r2 + 1e-30f);
                            ux = vx * ir; uy = vy * ir; uz = vz * ir;
                            const float t = (r2 * ir) * W.l1_idu;
                            const int idx = min((int)t, 63);
                            const float f = t - (float)idx;
#pragma unroll
                            for (int n = 0; n < NB; ++n) {
                                const float4 c = sR[n * 64 + idx];
                                const float t2 = fmaf(c.w, f, c.z);
                                const float t1 = fmaf(t2, f, c.y);
                                phi[n]  = fmaf(t1, f, c.x);
                                dphi[n] = fmaf(fmaf(c.w, f, t2), f, t1) * W.l1_idu;
                            }
                        } else {
                            if (!ws_edge_geo<NB, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
                        }
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            phi_j[n] = phi[n]; dphi_j[n] = dphi[n];
                            if constexpr (C0 == 1) { phi_ci[n] = phi_cj[n] = phi[n]; dphi_ci[n] = dphi_cj[n] = dphi[n]; }
                        }
                    }
                } else {
                    if (!ws_edge_geo<NB, true, R2, false>(vx, vy, vz, W.rc1, W.irc1, 0.0f, 0.0f, 0.0f, 0.0f, W.warp, ir, ux, uy, uz, phi, dphi)) continue;
                }

                float wi_c = 0.0f, wj_c = 0.0f;
                float4 spj_keep = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (C0 == 1) {
                    if constexpr (HAS_DIR) {
                        const float4 spj = __ldg(sp0_in + j);
                        if constexpr (!STAGE_SPI) spj_keep = spj;
                        if constexpr (STAGE_SPI) wi_c = sSpi[3][tid] - (sSpi[0][tid] * ux + sSpi[1][tid] * uy + sSpi[2][tid] * uz);
                        else                     wi_c = spi.w - (spi.x * ux + spi.y * uy + spi.z * uz);
                        wj_c = spj.w + (spj.x * ux + spj.y * uy + spj.z * uz);
                    } else {
                        wi_c = qi; wj_c = __ldg(s0_in + j);
                    }
                    if constexpr (HAS_QUAD) {
                        float s2[5], qj_q[5], dum;
                        ws_eval_s2(ux, uy, uz, s2);
                        const uint4 qu = __ldg(W.sq0_16 + j);
                        unp_h2(qu.x, qj_q[0], qj_q[1]); unp_h2(qu.y, qj_q[2], qj_q[3]); unp_h2(qu.z, qj_q[4], dum);
                        wi_c = fmaf(sSq0[0][tid], s2[0], fmaf(sSq0[1][tid], s2[1], fmaf(sSq0[2][tid], s2[2], fmaf(sSq0[3][tid], s2[3], fmaf(sSq0[4][tid], s2[4], wi_c)))));
                        wj_c = fmaf(qj_q[0], s2[0], fmaf(qj_q[1], s2[1], fmaf(qj_q[2], s2[2], fmaf(qj_q[3], s2[3], fmaf(qj_q[4], s2[4], wj_c)))));
                    }
                }
                float B = 0.0f, al_i = 0.0f, al_j = 0.0f;
                const __half2 hp01  = (USE_HFMA2 && DG_MODE == 1) ? __floats2half2_rn(phi[0],  phi[1])  : __half2{};
                const __half2 hp23  = (USE_HFMA2 && DG_MODE == 1) ? __floats2half2_rn(phi[2],  phi[3])  : __half2{};
                const __half2 hdp01 = (USE_HFMA2 && DG_MODE == 1) ? __floats2half2_rn(dphi[0] * 0.0625f, dphi[1] * 0.0625f) : __half2{};
                const __half2 hdp23 = (USE_HFMA2 && DG_MODE == 1) ? __floats2half2_rn(dphi[2] * 0.0625f, dphi[3] * 0.0625f) : __half2{};
                __half2 hp45{}, hp67{}, hdp45{}, hdp67{};
                if constexpr (NB8 && USE_HFMA2 && DG_MODE == 1) {
                    hp45  = __floats2half2_rn(phi[4],  phi[5]);
                    hp67  = __floats2half2_rn(phi[6],  phi[7]);
                    hdp45 = __floats2half2_rn(dphi[4] * 0.0625f, dphi[5] * 0.0625f);
                    hdp67 = __floats2half2_rn(dphi[6] * 0.0625f, dphi[7] * 0.0625f);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                const float2 p01 = make_float2(phi[0], phi[1]), p23 = make_float2(phi[2], phi[3]);
                const float2 dp01 = make_float2(dphi[0], dphi[1]), dp23 = make_float2(dphi[2], dphi[3]);
                float2 p45 = make_float2(0.0f, 0.0f), p67 = make_float2(0.0f, 0.0f);
                float2 dp45 = make_float2(0.0f, 0.0f), dp67 = make_float2(0.0f, 0.0f);
                if constexpr (NB8) {
                    p45 = make_float2(phi[4], phi[5]); p67 = make_float2(phi[6], phi[7]);
                    dp45 = make_float2(dphi[4], dphi[5]); dp67 = make_float2(dphi[6], dphi[7]);
                }
#endif
                auto add_hi = [&](float sg, float yl, uint32_t six, uint32_t siy, uint32_t sjx, uint32_t sjy,
                                  float si_sc = 1.0f, float sj_sc = 1.0f) -> float {
                    if constexpr (NB8) {
                        if constexpr (USE_HFMA2 && DG_MODE == 1) {
                            const __half2 gi01 = *reinterpret_cast<const __half2*>(&six);
                            const __half2 gi23 = *reinterpret_cast<const __half2*>(&siy);
                            const __half2 gj01 = *reinterpret_cast<const __half2*>(&sjx);
                            const __half2 gj23 = *reinterpret_cast<const __half2*>(&sjy);
                            const __half2 e01 = (sg < 0.0f) ? __hsub2(gi01, gj01) : __hadd2(gi01, gj01);
                            const __half2 e23 = (sg < 0.0f) ? __hsub2(gi23, gj23) : __hadd2(gi23, gj23);
                            const float2 a2 = __half22float2(__hfma2(e23, hp67,  __hmul2(e01, hp45)));
                            const float2 b2 = __half22float2(__hfma2(e23, hdp67, __hmul2(e01, hdp45)));
                            B = fmaf(yl, b2.x + b2.y, B);
                            return a2.x + a2.y;
                        }
                        const float2 gi01 = unp2(six), gi23 = unp2(siy);
                        const float2 gj01 = unp2(sjx), gj23 = unp2(sjy);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                        float2 e01, e23;
                        if constexpr (DG_I16) {
                            const float2 sgj2 = make_float2(sg * sj_sc, sg * sj_sc), si2 = make_float2(si_sc, si_sc);
                            e01 = __ffma2_rn(sgj2, gj01, __fmul2_rn(si2, gi01));
                            e23 = __ffma2_rn(sgj2, gj23, __fmul2_rn(si2, gi23));
                        } else {
                            e01 = (sg < 0.0f) ? __fadd2_rn(gi01, make_float2(-gj01.x, -gj01.y)) : __fadd2_rn(gi01, gj01);
                            e23 = (sg < 0.0f) ? __fadd2_rn(gi23, make_float2(-gj23.x, -gj23.y)) : __fadd2_rn(gi23, gj23);
                        }
                        const float2 a2 = __ffma2_rn(e23, p67,  __fmul2_rn(e01, p45));
                        const float2 b2 = __ffma2_rn(e23, dp67, __fmul2_rn(e01, dp45));
                        B = fmaf(yl, b2.x + b2.y, B);
                        return a2.x + a2.y;
#else
                        float e0, e1, e2, e3;
                        if constexpr (DG_I16) {
                            const float sgj = sg * sj_sc;
                            e0 = fmaf(sgj, gj01.x, si_sc * gi01.x); e1 = fmaf(sgj, gj01.y, si_sc * gi01.y);
                            e2 = fmaf(sgj, gj23.x, si_sc * gi23.x); e3 = fmaf(sgj, gj23.y, si_sc * gi23.y);
                        } else {
                            e0 = fmaf(sg, gj01.x, gi01.x); e1 = fmaf(sg, gj01.y, gi01.y);
                            e2 = fmaf(sg, gj23.x, gi23.x); e3 = fmaf(sg, gj23.y, gi23.y);
                        }
                        const float tl = fmaf(e3, phi[7],  fmaf(e2, phi[6],  fmaf(e1, phi[5],  e0 * phi[4])));
                        const float bl = fmaf(e3, dphi[7], fmaf(e2, dphi[6], fmaf(e1, dphi[5], e0 * dphi[4])));
                        B = fmaf(yl, bl, B);
                        return tl;
#endif
                    }
                    return 0.0f;
                };
                auto eval_lm = [&](float sg, float yl,
                                   uint32_t six, uint32_t siy, uint32_t sjx, uint32_t sjy,
                                   uint32_t cix, uint32_t ciy, uint32_t cjx, uint32_t cjy,
                                   float si_sc = 1.0f, float sj_sc = 1.0f) -> float {
                    if constexpr (USE_HFMA2 && DG_MODE == 1) {
                        const __half2 gi01 = *reinterpret_cast<const __half2*>(&six);
                        const __half2 gi23 = *reinterpret_cast<const __half2*>(&siy);
                        const __half2 gj01 = *reinterpret_cast<const __half2*>(&sjx);
                        const __half2 gj23 = *reinterpret_cast<const __half2*>(&sjy);
                        float tl, bl;
                        if constexpr (NB == 4 && PAIR_RTAB) {
                            if (s != zt) {
                                const __half2 hpj01  = __floats2half2_rn(phi_j[0],  phi_j[1]);
                                const __half2 hpj23  = __floats2half2_rn(phi_j[2],  phi_j[3]);
                                const __half2 hdpj01 = __floats2half2_rn(dphi_j[0] * 0.0625f, dphi_j[1] * 0.0625f);
                                const __half2 hdpj23 = __floats2half2_rn(dphi_j[2] * 0.0625f, dphi_j[3] * 0.0625f);
                                const float2 ai2  = __half22float2(__hfma2(gi23, hp23,   __hmul2(gi01, hp01)));
                                const float2 bi2  = __half22float2(__hfma2(gi23, hdp23,  __hmul2(gi01, hdp01)));
                                const float2 aj2  = __half22float2(__hfma2(gj23, hpj23,  __hmul2(gj01, hpj01)));
                                const float2 bj2  = __half22float2(__hfma2(gj23, hdpj23, __hmul2(gj01, hdpj01)));
                                tl = (ai2.x + ai2.y) + sg * (aj2.x + aj2.y);
                                bl = (bi2.x + bi2.y) + sg * (bj2.x + bj2.y);
                            } else {
                                const __half2 e01 = (sg < 0.0f) ? __hsub2(gi01, gj01) : __hadd2(gi01, gj01);
                                const __half2 e23 = (sg < 0.0f) ? __hsub2(gi23, gj23) : __hadd2(gi23, gj23);
                                const float2 a2 = __half22float2(__hfma2(e23, hp23,  __hmul2(e01, hp01)));
                                const float2 b2 = __half22float2(__hfma2(e23, hdp23, __hmul2(e01, hdp01)));
                                tl = a2.x + a2.y; bl = b2.x + b2.y;
                            }
                        } else {
                            const __half2 e01 = (sg < 0.0f) ? __hsub2(gi01, gj01) : __hadd2(gi01, gj01);
                            const __half2 e23 = (sg < 0.0f) ? __hsub2(gi23, gj23) : __hadd2(gi23, gj23);
                            const float2 a2 = __half22float2(__hfma2(e23, hp23,  __hmul2(e01, hp01)));
                            const float2 b2 = __half22float2(__hfma2(e23, hdp23, __hmul2(e01, hdp01)));
                            tl = a2.x + a2.y; bl = b2.x + b2.y;
                        }
                        if constexpr (C0 == 1) {
                            const __half2 ci01 = *reinterpret_cast<const __half2*>(&cix);
                            const __half2 ci23 = *reinterpret_cast<const __half2*>(&ciy);
                            const __half2 cj01 = *reinterpret_cast<const __half2*>(&cjx);
                            const __half2 cj23 = *reinterpret_cast<const __half2*>(&cjy);
                            float ip, idp, jp, jdp;
                            if constexpr (NB == 4 && PAIR_RTAB) {
                                const __half2 hci01  = __floats2half2_rn(phi_ci[0], phi_ci[1]);
                                const __half2 hci23  = __floats2half2_rn(phi_ci[2], phi_ci[3]);
                                const __half2 hdci01 = __floats2half2_rn(dphi_ci[0] * 0.0625f, dphi_ci[1] * 0.0625f);
                                const __half2 hdci23 = __floats2half2_rn(dphi_ci[2] * 0.0625f, dphi_ci[3] * 0.0625f);
                                const __half2 hcj01  = __floats2half2_rn(phi_cj[0], phi_cj[1]);
                                const __half2 hcj23  = __floats2half2_rn(phi_cj[2], phi_cj[3]);
                                const __half2 hdcj01 = __floats2half2_rn(dphi_cj[0] * 0.0625f, dphi_cj[1] * 0.0625f);
                                const __half2 hdcj23 = __floats2half2_rn(dphi_cj[2] * 0.0625f, dphi_cj[3] * 0.0625f);
                                const float2 ip2  = __half22float2(__hfma2(ci23, hci23,  __hmul2(ci01, hci01)));
                                const float2 idp2 = __half22float2(__hfma2(ci23, hdci23, __hmul2(ci01, hdci01)));
                                const float2 jp2  = __half22float2(__hfma2(cj23, hcj23,  __hmul2(cj01, hcj01)));
                                const float2 jdp2 = __half22float2(__hfma2(cj23, hdcj23, __hmul2(cj01, hdcj01)));
                                ip = ip2.x + ip2.y; idp = idp2.x + idp2.y; jp = jp2.x + jp2.y; jdp = jdp2.x + jdp2.y;
                            } else {
                                const float2 ip2  = __half22float2(__hfma2(ci23, hp23,  __hmul2(ci01, hp01)));
                                const float2 idp2 = __half22float2(__hfma2(ci23, hdp23, __hmul2(ci01, hdp01)));
                                const float2 jp2  = __half22float2(__hfma2(cj23, hp23,  __hmul2(cj01, hp01)));
                                const float2 jdp2 = __half22float2(__hfma2(cj23, hdp23, __hmul2(cj01, hdp01)));
                                ip = ip2.x + ip2.y; idp = idp2.x + idp2.y; jp = jp2.x + jp2.y; jdp = jdp2.x + jdp2.y;
                            }
                            if constexpr (HAS_DIR || HAS_QUAD) al_i = fmaf(yl, ip, al_i);
                            al_j = fmaf(sg * yl, jp, al_j);
                            const float sg_wi = sg * wi_c;
                            tl = fmaf(wj_c, ip,  fmaf(sg_wi, jp,  tl));
                            bl = fmaf(wj_c, idp, fmaf(sg_wi, jdp, bl));
                        }
                        B = fmaf(yl, bl, B);
                        return tl;
                    }
                    const float2 gi01 = unp2(six), gi23 = unp2(siy);
                    const float2 gj01 = unp2(sjx), gj23 = unp2(sjy);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && !defined(LOUPT_NO_F32X2)
                    float tl, bl;
                    if constexpr (NB == 4 && PAIR_RTAB) {
                        if (s != zt) {
                            const float2 pj01 = make_float2(phi_j[0], phi_j[1]), pj23 = make_float2(phi_j[2], phi_j[3]);
                            const float2 dpj01 = make_float2(dphi_j[0], dphi_j[1]), dpj23 = make_float2(dphi_j[2], dphi_j[3]);
                            const float2 ai2 = __ffma2_rn(gi23, p23, __fmul2_rn(gi01, p01));
                            const float2 bi2 = __ffma2_rn(gi23, dp23, __fmul2_rn(gi01, dp01));
                            const float2 aj2 = __ffma2_rn(gj23, pj23, __fmul2_rn(gj01, pj01));
                            const float2 bj2 = __ffma2_rn(gj23, dpj23, __fmul2_rn(gj01, dpj01));
                            tl = (ai2.x + ai2.y) + sg * (aj2.x + aj2.y);
                            bl = (bi2.x + bi2.y) + sg * (bj2.x + bj2.y);
                        } else {
                            float2 e01, e23;
                            if constexpr (DG_I16) {
                                const float2 sgj2 = make_float2(sg * sj_sc, sg * sj_sc), si2 = make_float2(si_sc, si_sc);
                                e01 = __ffma2_rn(sgj2, gj01, __fmul2_rn(si2, gi01));
                                e23 = __ffma2_rn(sgj2, gj23, __fmul2_rn(si2, gi23));
                            } else {
                                e01 = (sg < 0.0f) ? __fadd2_rn(gi01, make_float2(-gj01.x, -gj01.y)) : __fadd2_rn(gi01, gj01);
                                e23 = (sg < 0.0f) ? __fadd2_rn(gi23, make_float2(-gj23.x, -gj23.y)) : __fadd2_rn(gi23, gj23);
                            }
                            const float2 a2 = __ffma2_rn(e23, p23, __fmul2_rn(e01, p01));
                            const float2 b2 = __ffma2_rn(e23, dp23, __fmul2_rn(e01, dp01));
                            tl = a2.x + a2.y; bl = b2.x + b2.y;
                        }
                    } else {
                        float2 e01, e23;
                        if constexpr (DG_I16) {
                            const float2 sgj2 = make_float2(sg * sj_sc, sg * sj_sc), si2 = make_float2(si_sc, si_sc);
                            e01 = __ffma2_rn(sgj2, gj01, __fmul2_rn(si2, gi01));
                            e23 = __ffma2_rn(sgj2, gj23, __fmul2_rn(si2, gi23));
                        } else {
                            e01 = (sg < 0.0f) ? __fadd2_rn(gi01, make_float2(-gj01.x, -gj01.y)) : __fadd2_rn(gi01, gj01);
                            e23 = (sg < 0.0f) ? __fadd2_rn(gi23, make_float2(-gj23.x, -gj23.y)) : __fadd2_rn(gi23, gj23);
                        }
                        const float2 a2 = __ffma2_rn(e23, p23, __fmul2_rn(e01, p01));
                        const float2 b2 = __ffma2_rn(e23, dp23, __fmul2_rn(e01, dp01));
                        tl = a2.x + a2.y; bl = b2.x + b2.y;
                    }
                    if constexpr (C0 == 1) {
                        const float2 ci01 = unp2(cix), ci23 = unp2(ciy);
                        const float2 cj01 = unp2(cjx), cj23 = unp2(cjy);
                        float ip, idp, jp, jdp;
                        if constexpr (NB == 4 && PAIR_RTAB) {
                            const float2 pci01 = make_float2(phi_ci[0], phi_ci[1]), pci23 = make_float2(phi_ci[2], phi_ci[3]);
                            const float2 dpci01 = make_float2(dphi_ci[0], dphi_ci[1]), dpci23 = make_float2(dphi_ci[2], dphi_ci[3]);
                            const float2 pcj01 = make_float2(phi_cj[0], phi_cj[1]), pcj23 = make_float2(phi_cj[2], phi_cj[3]);
                            const float2 dpcj01 = make_float2(dphi_cj[0], dphi_cj[1]), dpcj23 = make_float2(dphi_cj[2], dphi_cj[3]);
                            const float2 ip2  = __ffma2_rn(ci23, pci23,  __fmul2_rn(ci01, pci01));
                            const float2 idp2 = __ffma2_rn(ci23, dpci23, __fmul2_rn(ci01, dpci01));
                            const float2 jp2  = __ffma2_rn(cj23, pcj23,  __fmul2_rn(cj01, pcj01));
                            const float2 jdp2 = __ffma2_rn(cj23, dpcj23, __fmul2_rn(cj01, dpcj01));
                            ip = ip2.x + ip2.y; idp = idp2.x + idp2.y; jp = jp2.x + jp2.y; jdp = jdp2.x + jdp2.y;
                        } else {
                            const float2 ip2  = __ffma2_rn(ci23, p23,  __fmul2_rn(ci01, p01));
                            const float2 idp2 = __ffma2_rn(ci23, dp23, __fmul2_rn(ci01, dp01));
                            const float2 jp2  = __ffma2_rn(cj23, p23,  __fmul2_rn(cj01, p01));
                            const float2 jdp2 = __ffma2_rn(cj23, dp23, __fmul2_rn(cj01, dp01));
                            ip = ip2.x + ip2.y; idp = idp2.x + idp2.y; jp = jp2.x + jp2.y; jdp = jdp2.x + jdp2.y;
                        }
                        if constexpr (HAS_DIR || HAS_QUAD) al_i = fmaf(yl, ip, al_i);
                        al_j = fmaf(sg * yl, jp, al_j);
                        const float sg_wi = sg * wi_c;
                        tl = fmaf(wj_c, ip,  fmaf(sg_wi, jp,  tl));
                        bl = fmaf(wj_c, idp, fmaf(sg_wi, jdp, bl));
                    }
#else
                    float tl, bl;
                    if constexpr (NB == 4 && PAIR_RTAB) {
                        if (s != zt) {
                            tl = fmaf(gi23.y, phi[3],   fmaf(gi23.x, phi[2],   fmaf(gi01.y, phi[1],   gi01.x * phi[0])))
                               + sg * fmaf(gj23.y, phi_j[3],  fmaf(gj23.x, phi_j[2],  fmaf(gj01.y, phi_j[1],  gj01.x * phi_j[0])));
                            bl = fmaf(gi23.y, dphi[3],  fmaf(gi23.x, dphi[2],  fmaf(gi01.y, dphi[1],  gi01.x * dphi[0])))
                               + sg * fmaf(gj23.y, dphi_j[3], fmaf(gj23.x, dphi_j[2], fmaf(gj01.y, dphi_j[1], gj01.x * dphi_j[0])));
                        } else {
                            float e0, e1, e2, e3;
                            if constexpr (DG_I16) {
                                const float sgj = sg * sj_sc;
                                e0 = fmaf(sgj, gj01.x, si_sc * gi01.x); e1 = fmaf(sgj, gj01.y, si_sc * gi01.y);
                                e2 = fmaf(sgj, gj23.x, si_sc * gi23.x); e3 = fmaf(sgj, gj23.y, si_sc * gi23.y);
                            } else {
                                e0 = fmaf(sg, gj01.x, gi01.x); e1 = fmaf(sg, gj01.y, gi01.y);
                                e2 = fmaf(sg, gj23.x, gi23.x); e3 = fmaf(sg, gj23.y, gi23.y);
                            }
                            tl = fmaf(e3, phi[3],  fmaf(e2, phi[2],  fmaf(e1, phi[1],  e0 * phi[0])));
                            bl = fmaf(e3, dphi[3], fmaf(e2, dphi[2], fmaf(e1, dphi[1], e0 * dphi[0])));
                        }
                    } else {
                        float e0, e1, e2, e3;
                        if constexpr (DG_I16) {
                            const float sgj = sg * sj_sc;
                            e0 = fmaf(sgj, gj01.x, si_sc * gi01.x); e1 = fmaf(sgj, gj01.y, si_sc * gi01.y);
                            e2 = fmaf(sgj, gj23.x, si_sc * gi23.x); e3 = fmaf(sgj, gj23.y, si_sc * gi23.y);
                        } else {
                            e0 = fmaf(sg, gj01.x, gi01.x); e1 = fmaf(sg, gj01.y, gi01.y);
                            e2 = fmaf(sg, gj23.x, gi23.x); e3 = fmaf(sg, gj23.y, gi23.y);
                        }
                        tl = fmaf(e3, phi[3],  fmaf(e2, phi[2],  fmaf(e1, phi[1],  e0 * phi[0])));
                        bl = fmaf(e3, dphi[3], fmaf(e2, dphi[2], fmaf(e1, dphi[1], e0 * dphi[0])));
                    }
                    if constexpr (C0 == 1) {
                        const float2 ci01 = unp2(cix), ci23 = unp2(ciy);
                        const float2 cj01 = unp2(cjx), cj23 = unp2(cjy);
                        float ip, idp, jp, jdp;
                        if constexpr (NB == 4 && PAIR_RTAB) {
                            ip  = fmaf(ci23.y, phi_ci[3],  fmaf(ci23.x, phi_ci[2],  fmaf(ci01.y, phi_ci[1],  ci01.x * phi_ci[0])));
                            idp = fmaf(ci23.y, dphi_ci[3], fmaf(ci23.x, dphi_ci[2], fmaf(ci01.y, dphi_ci[1], ci01.x * dphi_ci[0])));
                            jp  = fmaf(cj23.y, phi_cj[3],  fmaf(cj23.x, phi_cj[2],  fmaf(cj01.y, phi_cj[1],  cj01.x * phi_cj[0])));
                            jdp = fmaf(cj23.y, dphi_cj[3], fmaf(cj23.x, dphi_cj[2], fmaf(cj01.y, dphi_cj[1], cj01.x * dphi_cj[0])));
                        } else {
                            ip  = fmaf(ci23.y, phi[3],  fmaf(ci23.x, phi[2],  fmaf(ci01.y, phi[1],  ci01.x * phi[0])));
                            idp = fmaf(ci23.y, dphi[3], fmaf(ci23.x, dphi[2], fmaf(ci01.y, dphi[1], ci01.x * dphi[0])));
                            jp  = fmaf(cj23.y, phi[3],  fmaf(cj23.x, phi[2],  fmaf(cj01.y, phi[1],  cj01.x * phi[0])));
                            jdp = fmaf(cj23.y, dphi[3], fmaf(cj23.x, dphi[2], fmaf(cj01.y, dphi[1], cj01.x * dphi[0])));
                        }
                        if constexpr (HAS_DIR || HAS_QUAD) al_i = fmaf(yl, ip, al_i);
                        al_j = fmaf(sg * yl, jp, al_j);
                        const float sg_wi = sg * wi_c;
                        tl = fmaf(wj_c, ip,  fmaf(sg_wi, jp,  tl));
                        bl = fmaf(wj_c, idp, fmaf(sg_wi, jdp, bl));
                    }
#endif
                    B = fmaf(yl, bl, B);
                    return tl;
                };
                auto rd_sp = [&](int q, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
                    if constexpr (USE_SGI_SP) {
                        a = sGi_sp[q * 4 + 0][tid]; b = sGi_sp[q * 4 + 1][tid];
                        c = sGi_sp[q * 4 + 2][tid]; d = sGi_sp[q * 4 + 3][tid];
                    } else {
                        a = gi_sp_u[q].x; b = gi_sp_u[q].y; c = gi_sp_u[q].z; d = gi_sp_u[q].w;
                    }
                };
                auto rd_c0 = [&](int q, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
                    if constexpr (USE_SGI) {
                        a = sGi_c0[q * 4 + 0][tid]; b = sGi_c0[q * 4 + 1][tid];
                        c = sGi_c0[q * 4 + 2][tid]; d = sGi_c0[q * 4 + 3][tid];
                    } else {
                        a = b = c = d = 0u;
                    }
                };

                const size_t bj = (size_t)j * 5;
                float sj0_0 = 1.0f, sj1_0 = 1.0f;
                if constexpr (DG_I16) {
                    sj0_0 = __ldg(reinterpret_cast<const float*>(dG_zi_u  + bj + 4) + 2);
                    sj1_0 = __ldg(reinterpret_cast<const float*>(dG_zi_u1 + bj + 4) + 2);
                }
                float gx, gy, gz;
                {
                    uint32_t sa, sb, sc, sd, ca, cb, cc, cd;
                    rd_sp(0, sa, sb, sc, sd); rd_c0(0, ca, cb, cc, cd);
                    const uint4 us = __ldg(dG_zi_u + bj + 0);
                    const uint4 uc = (C0 == 1) ? __ldg(dG_c0_16 + bj + 0) : make_uint4(0u, 0u, 0u, 0u);
                    (void)eval_lm( 1.0f, 1.0f,    sa, sb, us.x, us.y, ca, cb, uc.x, uc.y, si0_0, sj0_0);
                    float t1 = eval_lm(-1.0f, S3 * ux, sc, sd, us.z, us.w, cc, cd, uc.z, uc.w, si0_0, sj0_0);
                    if constexpr (NB8) {
                        const uint4 us1 = __ldg(dG_zi_u1 + bj + 0);
                        (void)add_hi( 1.0f, 1.0f,    sGi_sp1[0][tid], sGi_sp1[1][tid], us1.x, us1.y, si1_0, sj1_0);
                        t1 += add_hi(-1.0f, S3 * ux, sGi_sp1[2][tid], sGi_sp1[3][tid], us1.z, us1.w, si1_0, sj1_0);
                    }
                    gx = S3 * t1;
                }
                {
                    uint32_t sa, sb, sc, sd, ca, cb, cc, cd;
                    rd_sp(1, sa, sb, sc, sd); rd_c0(1, ca, cb, cc, cd);
                    const uint4 us = __ldg(dG_zi_u + bj + 1);
                    const uint4 uc = (C0 == 1) ? __ldg(dG_c0_16 + bj + 1) : make_uint4(0u, 0u, 0u, 0u);
                    float t2 = eval_lm(-1.0f, S3 * uy, sa, sb, us.x, us.y, ca, cb, uc.x, uc.y, si0_0, sj0_0);
                    float t3 = eval_lm(-1.0f, S3 * uz, sc, sd, us.z, us.w, cc, cd, uc.z, uc.w, si0_0, sj0_0);
                    if constexpr (NB8) {
                        const uint4 us1 = __ldg(dG_zi_u1 + bj + 1);
                        t2 += add_hi(-1.0f, S3 * uy, sGi_sp1[4][tid], sGi_sp1[5][tid], us1.x, us1.y, si1_0, sj1_0);
                        t3 += add_hi(-1.0f, S3 * uz, sGi_sp1[6][tid], sGi_sp1[7][tid], us1.z, us1.w, si1_0, sj1_0);
                    }
                    gy = S3 * t2;
                    gz = S3 * t3;
                }
                float sj0_1 = 1.0f, sj1_1 = 1.0f;
                if constexpr (DG_I16) {
                    sj0_1 = __ldg(reinterpret_cast<const float*>(dG_zi_u  + bj + 4) + 3);
                    sj1_1 = __ldg(reinterpret_cast<const float*>(dG_zi_u1 + bj + 4) + 3);
                }
                {
                    uint32_t sa, sb, sc, sd, ca, cb, cc, cd;
                    rd_sp(2, sa, sb, sc, sd); rd_c0(2, ca, cb, cc, cd);
                    const uint4 us = __ldg(dG_zi_u + bj + 2);
                    const uint4 uc = (C0 == 1) ? __ldg(dG_c0_16 + bj + 2) : make_uint4(0u, 0u, 0u, 0u);
                    float t4 = eval_lm(1.0f, S15 * (ux * uz), sa, sb, us.x, us.y, ca, cb, uc.x, uc.y, si0_1, sj0_1);
                    float t5 = eval_lm(1.0f, S15 * (ux * uy), sc, sd, us.z, us.w, cc, cd, uc.z, uc.w, si0_1, sj0_1);
                    if constexpr (NB8) {
                        const uint4 us1 = __ldg(dG_zi_u1 + bj + 2);
                        t4 += add_hi(1.0f, S15 * (ux * uz), sGi_sp1[8][tid],  sGi_sp1[9][tid],  us1.x, us1.y, si1_1, sj1_1);
                        t5 += add_hi(1.0f, S15 * (ux * uy), sGi_sp1[10][tid], sGi_sp1[11][tid], us1.z, us1.w, si1_1, sj1_1);
                    }
                    gx = fmaf(S15 * uz, t4, gx); gz = fmaf(S15 * ux, t4, gz);
                    gx = fmaf(S15 * uy, t5, gx); gy = fmaf(S15 * ux, t5, gy);
                }
                {
                    uint32_t sa, sb, sc, sd, ca, cb, cc, cd;
                    rd_sp(3, sa, sb, sc, sd); rd_c0(3, ca, cb, cc, cd);
                    const uint4 us = __ldg(dG_zi_u + bj + 3);
                    const uint4 uc = (C0 == 1) ? __ldg(dG_c0_16 + bj + 3) : make_uint4(0u, 0u, 0u, 0u);
                    float t6 = eval_lm(1.0f, S5 * (uy * uy - 0.5f * (ux * ux + uz * uz)), sa, sb, us.x, us.y, ca, cb, uc.x, uc.y, si0_1, sj0_1);
                    float t7 = eval_lm(1.0f, S15 * (uy * uz), sc, sd, us.z, us.w, cc, cd, uc.z, uc.w, si0_1, sj0_1);
                    if constexpr (NB8) {
                        const uint4 us1 = __ldg(dG_zi_u1 + bj + 3);
                        t6 += add_hi(1.0f, S5 * (uy * uy - 0.5f * (ux * ux + uz * uz)), sGi_sp1[12][tid], sGi_sp1[13][tid], us1.x, us1.y, si1_1, sj1_1);
                        t7 += add_hi(1.0f, S15 * (uy * uz), sGi_sp1[14][tid], sGi_sp1[15][tid], us1.z, us1.w, si1_1, sj1_1);
                    }
                    gx = fmaf(-S5 * ux, t6, gx); gy = fmaf(2.0f * S5 * uy, t6, gy); gz = fmaf(-S5 * uz, t6, gz);
                    gy = fmaf(S15 * uz, t7, gy); gz = fmaf(S15 * uy, t7, gz);
                }
                {
                    uint32_t sa, sb, ca = 0u, cb = 0u;
                    if constexpr (USE_SGI_SP) {
                        sa = sGi_sp[16][tid]; sb = sGi_sp[17][tid];
                    } else {
                        sa = gi_sp_8.x; sb = gi_sp_8.y;
                    }
                    if constexpr (USE_SGI) {
                        ca = sGi_c0[16][tid]; cb = sGi_c0[17][tid];
                    }
                    const uint2 us = __ldg(reinterpret_cast<const uint2*>(dG_zi_u + bj + 4));
                    const uint2 uc = (C0 == 1) ? __ldg(reinterpret_cast<const uint2*>(dG_c0_16 + bj + 4)) : make_uint2(0u, 0u);
                    float t8 = eval_lm(1.0f, (0.5f * S15) * (uz * uz - ux * ux), sa, sb, us.x, us.y, ca, cb, uc.x, uc.y, si0_1, sj0_1);
                    if constexpr (NB8) {
                        const uint2 us1 = __ldg(reinterpret_cast<const uint2*>(dG_zi_u1 + bj + 4));
                        t8 += add_hi(1.0f, (0.5f * S15) * (uz * uz - ux * ux), sGi_sp1[16][tid], sGi_sp1[17][tid], us1.x, us1.y, si1_1, sj1_1);
                    }
                    gx = fmaf(-S15 * ux, t8, gx); gz = fmaf(S15 * uz, t8, gz);
                }
                if constexpr (USE_HFMA2 && DG_MODE == 1) B *= 16.0f;  // V13-6: exact power-of-2 undo of 0.0625f hdp headroom scaling!
                if constexpr (C0 == 1) {
                    dsi += al_j;
                    if constexpr (HAS_DIR) {
                        dpix = fmaf(-al_j, ux, dpix); dpiy = fmaf(-al_j, uy, dpiy); dpiz = fmaf(-al_j, uz, dpiz);
                        if constexpr (STAGE_SPI) {
                            const float4 spj_r = __ldg(sp0_in + j);  // sm_100 L1 hit
                            gx -= fmaf(al_j, sSpi[0][tid], -al_i * spj_r.x);
                            gy -= fmaf(al_j, sSpi[1][tid], -al_i * spj_r.y);
                            gz -= fmaf(al_j, sSpi[2][tid], -al_i * spj_r.z);
                        } else {
                            gx -= fmaf(al_j, spi.x, -al_i * spj_keep.x);
                            gy -= fmaf(al_j, spi.y, -al_i * spj_keep.y);
                            gz -= fmaf(al_j, spi.z, -al_i * spj_keep.z);
                        }
                    }
                    if constexpr (HAS_QUAD) {
                        float s2[5], qj_q[5], qeff[5], dum;
                        ws_eval_s2(ux, uy, uz, s2);
                        const uint4 qu = __ldg(W.sq0_16 + j);  // L1 hit, zero live regs across eval_lm!
                        unp_h2(qu.x, qj_q[0], qj_q[1]); unp_h2(qu.y, qj_q[2], qj_q[3]); unp_h2(qu.z, qj_q[4], dum);
#pragma unroll
                        for (int m = 0; m < 5; ++m) {
                            dqi_q[m] = fmaf(al_j, s2[m], dqi_q[m]);
                            qeff[m]  = fmaf(al_i, qj_q[m], al_j * sSq0[m][tid]);
                        }
                        ws_add_s2_grad(qeff, ux, uy, uz, gx, gy, gz);
                    }
                }
                float efx, efy, efz;
                if constexpr (R2) {
                    efx = -ir * gx - B * ux;
                    efy = -ir * gy - B * uy;
                    efz = -ir * gz - B * uz;
                } else {
                    const float sl = ux * gx + uy * gy + uz * gz;
                    const float cu = B - ir * sl;
                    efx = -ir * gx - cu * ux;
                    efy = -ir * gy - cu * uy;
                    efz = -ir * gz - cu * uz;
                }
                if constexpr (kWsStoCap) if (cap_r > 0.0f) ws_sto_cap_bwd(zt, s, W.sto_cap_w, cap_r, vx, vy, vz, efx, efy, efz);
                fx += efx; fy += efy; fz += efz;
            }
        }
    }
    if constexpr (FUSE_MD) {
        if (Finit)  { fx += Finit[3 * i + 0]; fy += Finit[3 * i + 1]; fz += Finit[3 * i + 2]; }
        else if (F) { fx += F[3 * i + 0];     fy += F[3 * i + 1];     fz += F[3 * i + 2]; }
    } else {
        if (Finit) { F[3 * i + 0] = Finit[3 * i + 0] + fx; F[3 * i + 1] = Finit[3 * i + 1] + fy; F[3 * i + 2] = Finit[3 * i + 2] + fz; }
        else       { F[3 * i + 0] += fx; F[3 * i + 1] += fy; F[3 * i + 2] += fz; }
    }
    if constexpr (C0 == 1) {
        if constexpr (HAS_DIR) {
            if constexpr (DG_MODE == 0) dSP0_out[i] = make_float4(dpix, dpiy, dpiz, dsi);
            else                        reinterpret_cast<uint2*>(dSP0_16_out)[i] = make_uint2(pk_h2(dpix, dpiy), pk_h2(dpiz, dsi));
        } else {
            dS0_out[i] = dsi;
        }
        if constexpr (HAS_QUAD) {
            if constexpr (DG_MODE == 0) {
                float* dst = W.dSQ0_f + (size_t)i * 5;
#pragma unroll
                for (int m = 0; m < 5; ++m) dst[m] = dqi_q[m];
            } else {
                W.dSQ0_16[i] = make_uint4(pk_h2(dqi_q[0], dqi_q[1]), pk_h2(dqi_q[2], dqi_q[3]), pk_h2(dqi_q[4], 0.0f), 0u);
            }
        }
    }
    }
#if CUDART_VERSION >= 12040
    if constexpr (FUSE_MD) ws_md_verlet_epilogue(active, i, threadIdx.x, zt, fx, fy, fz, md, s_trig);
#endif
}

// =========================================================================
// V5 Tensor-Core L=2 (Sp=0, C0=4) Kernels
#include "loupt_ws_tc.cuh"
#endif  // !LOUPT_WS_HOST_ONLY

// =========================================================================
// Host builder for V4 Hybrid Neighbor Lists:
// - Short-range (L1, B2-V L2): coalesced float4 warp-striped (32-atom or 8-atom for LPA=4 L=2!)
// - Long-range (L0, B2-P, Tail): zero-padding 4 B/edge CSR for LPA=8 + __shared__ splines!
// =========================================================================
struct WsLists {
    int N, Np, S;
    bool ok = true;
    int nsh = 0;
    double worst_err = 0.0;
    std::vector<int> perm;      // sorted -> orig (-1 for padding)
    std::vector<int> inv;       // orig -> sorted
    std::vector<int> blk_z;     // [Np/128] species of each 128-thread block
    std::vector<int> z_sort;    // [Np] species
    std::vector<float4> pos_s;  // [Np] sorted atom positions (.w = uint32_t species bits!)
    std::vector<float4> sh;     // [32] periodic shift vectors (v = pi - pj + sh[eid & 31])
    // Short-range coalesced float4 + 4B uint32_t eid warp-striped lists
    std::vector<int> wo1, w8o1, wo2;
    std::vector<float4> v1, v1_w8, v2;
    std::vector<uint32_t> e1, e2;
    // Long-range zero-padding 4 B/edge CSR lists (for LPA=8!)
    std::vector<int> row0, row2, row2_near, rowt;
    std::vector<uint32_t> il0, il2, ilt;
    double pad1 = 1.0, pad2 = 1.0, e0_pa = 0.0, e1_pa = 0.0, e2_pa = 0.0;
};

static inline void build_ws_lists(
    int N, int S, const std::vector<int>& hz, const std::vector<double>& hpos,
    const std::vector<int>& hrow, const std::vector<int>& hsnd, const std::vector<float>& hvec,
    double r0, double rc1, double rc2, double tail_rc,
    bool sp_runs_l1, bool use_w8_l1, bool need_l0, bool need_b2v, bool need_b2p_sep,
    const std::vector<int>* t_row, const std::vector<int>* t_snd, const std::vector<double>* t_vec,
    WsLists& out, bool use_morton = true, int deg_bucket = 0, double b2r_split_r = 0.0) {
    out.N = N; out.S = S; out.ok = ((size_t)N < (1u << 27)); out.worst_err = 0.0;
    out.inv.assign(N, -1);
    out.perm.clear(); out.blk_z.clear(); out.z_sort.clear();
    double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < 3; ++k) {
            const double p = hpos[3 * i + k];
            if (p < mn[k]) mn[k] = p;
            if (p > mx[k]) mx[k] = p;
        }
    }
    double inv_span[3];
    for (int k = 0; k < 3; ++k) inv_span[k] = (mx[k] > mn[k] + 1e-9) ? (1023.0 / (mx[k] - mn[k])) : 0.0;
    auto part1by2 = [](uint32_t n) -> uint32_t {
        n &= 0x000003ffu;
        n = (n ^ (n << 16)) & 0xff0000ffu;
        n = (n ^ (n <<  8)) & 0x0300f00fu;
        n = (n ^ (n <<  4)) & 0x030c30c3u;
        n = (n ^ (n <<  2)) & 0x09249249u;
        return n;
    };
    // V12-6: Precompute per-atom L1/L2 degree key for local spatial bucket sorting (cuts Water pad1 1.47x -> ~1.04x!)
    std::vector<uint32_t> deg_key;
    if (deg_bucket > 0) {
        deg_key.assign(N, 0u);
        const double r1sq = rc1 * rc1, r2sq = rc2 * rc2;
        for (int i = 0; i < N; ++i) {
            uint32_t c[4] = {0u, 0u, 0u, 0u}, d2 = 0u;
            for (int e = hrow[i]; e < hrow[i + 1]; ++e) {
                const double vx = (double)hvec[3 * e + 0], vy = (double)hvec[3 * e + 1], vz = (double)hvec[3 * e + 2];
                const double dsq = vx * vx + vy * vy + vz * vz;
                if (dsq < r1sq) {
                    const int zj = hz[hsnd[e]];
                    if (sp_runs_l1 && zj < 4) c[zj]++;
                    else                      c[0]++;
                }
                if (need_b2v && dsq < r2sq) d2++;
            }
            if (sp_runs_l1 && S == 2)      deg_key[i] = (std::min(c[1], 255u) << 16) | (std::min(c[0], 255u) << 8) | std::min(d2, 255u);
            else if (sp_runs_l1 && S == 3) deg_key[i] = (std::min(c[2], 63u) << 20) | (std::min(c[1], 63u) << 14) | (std::min(c[0], 127u) << 7) | std::min(d2, 127u);
            else                           deg_key[i] = (std::min(c[0], 255u) << 8) | std::min(d2, 255u);
        }
    }
    const bool do_morton = use_morton || (deg_bucket > 0);
    for (int sp = 0; sp < S; ++sp) {
        std::vector<std::pair<uint32_t, int>> atoms;
        for (int i = 0; i < N; ++i) if (hz[i] == sp) {
            uint32_t key = (uint32_t)i;
            if (do_morton) {
                const uint32_t ix = (uint32_t)std::max(0, std::min(1023, (int)((hpos[3 * i + 0] - mn[0]) * inv_span[0])));
                const uint32_t iy = (uint32_t)std::max(0, std::min(1023, (int)((hpos[3 * i + 1] - mn[1]) * inv_span[1])));
                const uint32_t iz = (uint32_t)std::max(0, std::min(1023, (int)((hpos[3 * i + 2] - mn[2]) * inv_span[2])));
                key = part1by2(ix) | (part1by2(iy) << 1) | (part1by2(iz) << 2);
            }
            atoms.push_back({key, i});
        }
        if (do_morton) std::sort(atoms.begin(), atoms.end());
        const int cnt = (int)atoms.size();
        if (deg_bucket > 0) {
            for (int off = 0; off < cnt; off += deg_bucket) {
                const int end = std::min(cnt, off + deg_bucket);
                std::stable_sort(atoms.begin() + off, atoms.begin() + end,
                                 [&](const std::pair<uint32_t, int>& a, const std::pair<uint32_t, int>& b) {
                                     return deg_key[a.second] < deg_key[b.second];
                                 });
            }
        }
        for (const auto& kv : atoms) {
            const int i = kv.second;
            out.inv[i] = (int)out.perm.size();
            out.perm.push_back(i);
            out.z_sort.push_back(sp);
        }
        int pad = (128 - (cnt % 128)) % 128;
        for (int k = 0; k < pad; ++k) { out.perm.push_back(-1); out.z_sort.push_back(sp); }
        int nb = (cnt + pad) / 128;
        for (int b = 0; b < nb; ++b) out.blk_z.push_back(sp);
    }
    out.Np = (int)out.perm.size();
    if ((size_t)out.Np >= (1u << 27)) out.ok = false;
    out.pos_s.assign((size_t)out.Np, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    for (int i = 0; i < out.Np; ++i) {
        const int oi = out.perm[i];
        float zw = 0.0f;
        const uint32_t zu = (uint32_t)out.z_sort[i];
        std::memcpy(&zw, &zu, 4);
        if (oi >= 0) out.pos_s[i] = make_float4((float)hpos[3 * oi + 0], (float)hpos[3 * oi + 1], (float)hpos[3 * oi + 2], zw);
        else         out.pos_s[i] = make_float4(0.0f, 0.0f, 0.0f, zw);
    }
    out.sh.clear();
    float pad_w = 0.0f;
    const uint32_t pad_u = 0xffffffffu;
    std::memcpy(&pad_w, &pad_u, 4);
    const float4 pad_v = make_float4(0.0f, 0.0f, 0.0f, pad_w);

    auto find_or_add_shift = [&](double sx, double sy, double sz) -> int {
        for (int c = 0; c < (int)out.sh.size(); ++c)
            if (std::fabs(out.sh[c].x - sx) + std::fabs(out.sh[c].y - sy) + std::fabs(out.sh[c].z - sz) < 1e-3) return c;
        if ((int)out.sh.size() >= 32) { out.ok = false; return -1; }
        out.sh.push_back(make_float4((float)sx, (float)sy, (float)sz, 0.0f));
        return (int)out.sh.size() - 1;
    };

    auto pack_vec = [&](const std::vector<int>& prow, const std::vector<int>& psnd, const auto& pvec,
                        double rcut, bool by_sp, int G, std::vector<int>& wo, std::vector<float4>& vw,
                        std::vector<uint32_t>* ew, double& epa, double& padr) {
        const double rsq = rcut * rcut;
        const int nw = out.Np / G;
        const int nr = by_sp ? S : 1;
        wo.assign((size_t)nw * (nr + 1), 0);
        vw.clear();
        if (ew) ew->clear();
        long long live = 0;
        std::vector<std::vector<float4>> le(G);
        std::vector<std::vector<uint32_t>> lee(G);
        for (int w = 0; w < nw && out.ok; ++w) {
            for (int s = 0; s < nr && out.ok; ++s) {
                wo[w * (nr + 1) + s] = (int)(vw.size() / G);
                int md = 0;
                for (int l = 0; l < G && out.ok; ++l) {
                    le[l].clear();
                    if (ew) lee[l].clear();
                    const int si = w * G + l;
                    const int oi = out.perm[si];
                    if (oi < 0) continue;
                    const float4 pi = out.pos_s[si];
                    for (int e = prow[oi]; e < prow[oi + 1]; ++e) {
                        const int oj = psnd[e], zj = hz[oj];
                        if (by_sp && zj != s) continue;
                        const double vx = (double)pvec[3 * e + 0], vy = (double)pvec[3 * e + 1], vz = (double)pvec[3 * e + 2];
                        if (vx * vx + vy * vy + vz * vz >= rsq) continue;
                        const int sj = out.inv[oj];
                        const uint32_t wb = ((uint32_t)sj << 3) | (uint32_t)zj;
                        float wf; std::memcpy(&wf, &wb, 4);
                        le[l].push_back(make_float4((float)vx, (float)vy, (float)vz, wf));
                        if (ew) {
                            const double sx = vx - (hpos[3 * oi + 0] - hpos[3 * oj + 0]);
                            const double sy = vy - (hpos[3 * oi + 1] - hpos[3 * oj + 1]);
                            const double sz = vz - (hpos[3 * oi + 2] - hpos[3 * oj + 2]);
                            const int c = find_or_add_shift(sx, sy, sz);
                            if (c < 0) break;
                            const float4 pj = out.pos_s[sj], sv = out.sh[c];
                            const double rx = ((double)pi.x - (double)pj.x + (double)sv.x) - vx;
                            const double ry = ((double)pi.y - (double)pj.y + (double)sv.y) - vy;
                            const double rz = ((double)pi.z - (double)pj.z + (double)sv.z) - vz;
                            out.worst_err = std::max(out.worst_err, std::sqrt(rx * rx + ry * ry + rz * rz));
                            lee[l].push_back(((uint32_t)sj << 5) | (uint32_t)c);
                        }
                        ++live;
                    }
                    if ((int)le[l].size() > md) md = (int)le[l].size();
                }
                for (int k = 0; k < md; ++k)
                    for (int l = 0; l < G; ++l) {
                        vw.push_back(k < (int)le[l].size() ? le[l][k] : pad_v);
                        if (ew) ew->push_back(k < (int)lee[l].size() ? lee[l][k] : 0xffffffffu);
                    }
            }
            wo[w * (nr + 1) + nr] = (int)(vw.size() / G);
        }
        epa = (double)live / N;
        padr = live > 0 ? (double)vw.size() / (double)live : 1.0;
    };

    auto pack_csr = [&](const std::vector<int>& prow, const std::vector<int>& psnd, const auto& pvec,
                        double rcut, std::vector<int>& row_o, std::vector<uint32_t>& il_o, double& epa) {
        const double rsq = rcut * rcut;
        row_o.assign((size_t)out.Np + 1, 0);
        il_o.clear();
        long long live = 0;
        for (int si = 0; si < out.Np && out.ok; ++si) {
            row_o[si] = (int)il_o.size();
            const int oi = out.perm[si];
            if (oi < 0) continue;
            const float4 pi = out.pos_s[si];
            for (int e = prow[oi]; e < prow[oi + 1]; ++e) {
                const int oj = psnd[e];
                const double vx = (double)pvec[3 * e + 0], vy = (double)pvec[3 * e + 1], vz = (double)pvec[3 * e + 2];
                if (vx * vx + vy * vy + vz * vz >= rsq) continue;
                const double sx = vx - (hpos[3 * oi + 0] - hpos[3 * oj + 0]);
                const double sy = vy - (hpos[3 * oi + 1] - hpos[3 * oj + 1]);
                const double sz = vz - (hpos[3 * oi + 2] - hpos[3 * oj + 2]);
                const int c = find_or_add_shift(sx, sy, sz);
                if (c < 0) break;
                const int sj = out.inv[oj];
                const float4 pj = out.pos_s[sj];
                const float4 sv = out.sh[c];
                const double rx = ((double)pi.x - (double)pj.x + (double)sv.x) - vx;
                const double ry = ((double)pi.y - (double)pj.y + (double)sv.y) - vy;
                const double rz = ((double)pi.z - (double)pj.z + (double)sv.z) - vz;
                out.worst_err = std::max(out.worst_err, std::sqrt(rx * rx + ry * ry + rz * rz));
                il_o.push_back(((uint32_t)sj << 5) | (uint32_t)c);
                ++live;
            }
        }
        row_o[out.Np] = (int)il_o.size();
        epa = (double)live / N;
    };

    if (need_l0) pack_csr(hrow, hsnd, hvec, r0, out.row0, out.il0, out.e0_pa);
    if (use_w8_l1) pack_vec(hrow, hsnd, hvec, rc1, false, 8, out.w8o1, out.v1_w8, nullptr, out.e1_pa, out.pad1);
    else           pack_vec(hrow, hsnd, hvec, rc1, sp_runs_l1, 32, out.wo1, out.v1, &out.e1, out.e1_pa, out.pad1);
    if (need_b2v)          pack_vec(hrow, hsnd, hvec, rc2, false, 32, out.wo2, out.v2, &out.e2, out.e2_pa, out.pad2);
    else if (need_b2p_sep) {
        pack_csr(hrow, hsnd, hvec, rc2, out.row2, out.il2, out.e2_pa);
        out.pad2 = 1.0;
        if (b2r_split_r > 0.0) {
            const double rsplit2 = b2r_split_r * b2r_split_r;
            out.row2_near.assign((size_t)out.Np, 0);
            std::vector<uint32_t> il_part(out.il2.size()), far_tmp;
            for (int si = 0; si < out.Np; ++si) {
                const int e0 = out.row2[si], e1 = out.row2[si + 1];
                const float4 pi = out.pos_s[si];
                int n_near = 0;
                far_tmp.clear();
                for (int e = e0; e < e1; ++e) {
                    const uint32_t eid = out.il2[e];
                    const float4 pj = out.pos_s[eid >> 5];
                    const float4 sv = out.sh[eid & 31u];
                    const double vx = (double)pi.x - (double)pj.x + (double)sv.x;
                    const double vy = (double)pi.y - (double)pj.y + (double)sv.y;
                    const double vz = (double)pi.z - (double)pj.z + (double)sv.z;
                    if (vx * vx + vy * vy + vz * vz < rsplit2) il_part[e0 + n_near++] = eid;
                    else far_tmp.push_back(eid);
                }
                out.row2_near[si] = n_near;
                for (size_t k = 0; k < far_tmp.size(); ++k) il_part[e0 + n_near + k] = far_tmp[k];
            }
            out.il2.swap(il_part);
        }
    }
    if (t_row && t_snd && t_vec) { double e_; pack_csr(*t_row, *t_snd, *t_vec, tail_rc, out.rowt, out.ilt, e_); }
    out.nsh = (int)out.sh.size();
    out.sh.resize(32, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
}

#if !defined(LOUPT_WS_HOST_ONLY) && (!defined(LOUPT_WS_PART) || LOUPT_WS_PART == 0)
// Permuted ZBL switch edges & frame reduce helper
__global__ void k_ws_zsw(int Ez, const int* __restrict__ zedge, const int* __restrict__ rcv_s,
                         const int* __restrict__ snd_s, const float* __restrict__ dsw,
                         const float* __restrict__ Eml, float* __restrict__ F) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= Ez) return;
    const int e = zedge[k], i = rcv_s[e], j = snd_s[e];
    const float em = Eml[i];
    const float fx = em * dsw[3 * k + 0], fy = em * dsw[3 * k + 1], fz = em * dsw[3 * k + 2];
    atomicAdd(F + 3 * i + 0, -fx); atomicAdd(F + 3 * i + 1, -fy); atomicAdd(F + 3 * i + 2, -fz);
    atomicAdd(F + 3 * j + 0,  fx); atomicAdd(F + 3 * j + 1,  fy); atomicAdd(F + 3 * j + 2,  fz);
}
__global__ void k_ws_reduce(int Np, const int* __restrict__ orig_of, const int* __restrict__ z_sort,
                            const float* __restrict__ sw_s, const float* __restrict__ Eml,
                            const float* __restrict__ bez_s, const float* __restrict__ e0z,
                            const float* __restrict__ et_s, float* __restrict__ Eg) {
    __shared__ float sh[256];
    float s = 0.0f;
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < Np; i += stride) {
        if (orig_of[i] >= 0) {
            s += sw_s[i] * Eml[i] + bez_s[i] + e0z[z_sort[i]] + (et_s ? et_s[i] : 0.0f);
        }
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(Eg, sh[0]);
}
#endif

// V19-A/B: Layer 0+ Sweep A (scalar MLP) + Sweep B (code-weighted moments) descriptor (PART 0 only -> 0 bytes added to WsWeights!)
struct WsL0Sb {
    bool on, l0r2, same_rc1;
    int c0nl, cv0;              // 1 or 2
    float r0s2, r0b, ir0b;
    const float4* phi_tab_f;    // [4 * 128] (kL0Q * phi_n on rational d^2 warp NI=128)
    const float4* phis_tab_f;   // [4 * 128] (kL0Q * phis_n on same warp, nullptr if !l0r2)
    const float4* phi_tab_64;   // [4 * 64]  (FP32 NI=64, 4 KB smem, 0 H2F ops)
    const float4* phis_tab_64;  // [4 * 64]  (FP32 NI=64, 4 KB smem, nullptr if !l0r2)
    const float* W01;           // [S * 16 * Fq]
    const float* b01;           // [S * 16]
    const float* W02;           // [S * 1 * 16]
    const float* Wsb;           // [S * S * 1 * 1 * 4]
    float*  dsilu_f;            // [Np * 16] (dg_mode == 0)
    uint4*  dsilu_16;           // [Np * 2]  (dg_mode >= 1, 16 FP16)
    float4* fbar_f;             // [S * Np * (l0r2 ? 2 : 1)] (dg_mode == 0)
    uint4*  fbar_16;            // [S * Np] (l0r2 ? uint4 : uint2) (dg_mode >= 1)
};

// Split-compilation launch context for build.sh ws (7 parallel units + object cache!)
struct WsLaunchCtx {
    int Np, b32, b64, b128;
    int S, Sp, C0, C, H, H2, Cm, Cv, Cq, L, b2r_efg, b2r_sp;
    int b2r_far_cm, b2r_far_cv, b2r_far_ct;
    int b2r_iter, b2r_cm_rel, b2r_cv_rel, b2r_tile;
    double b2r_rband;
    int dg_mode, dm_fp16, carve_smem, Ez, ang_replay;
    bool l0dir, l0quad, l0vec, two_l, use_two_l_l1, b2p, b2r, b2r_x, b2r_dq, b2r_vr, b2r_t3, b2v_tl, ok_l2_c4;
    bool has_sw, b2p_f16, b2p_fuse_tail, b2r_fuse_tail, b2r_fuse_tail_diff, a3_h2, do_fuse_dg, use_sgi, use_hfma2;
    bool tail_on, tail_same_r0, do_sep_tail, fuse_eg, first_run;
    cudaStream_t st;
    WsWeights W;
    WsL0Sb sb;
    WsMdFuse md;
    const int *blkz, *perm, *zs, *wo1, *wo2, *row0, *rowt, *b2p_row, *b2r_near, *zedge, *rcvs, *snds;
    const uint32_t *il0, *ilt, *b2p_il;
    const float4 *v1, *v2;
    const float *sws, *ezs, *e0z, *Fzs, *bdsw;
    float *s0, *Eml, *Eg, *et, *Fs, *dS0, *xm, *dXm, *dM32;
    float4 *sp0, *dSP0, *vs, *dVs, *dGsp_f, *dGc0_f, *b2r_f, *b2r_f0, *b2r_f1, *dsend_dir, *dsend_dir_zero;
    uint4 *Hh, *dHh, *Sd, *send_q, *dsend_q, *send_q1, *dsend_q1, *Vr, *dVr, *PQ1, *PQ2, *b2p16, *dGsp_16, *dGc0_16, *dSP0_16, *dM_ab, *rbar_q, *rbar_q1;
    uint32_t *send_vz, *dsend_vz, *dsend_vz1, *dM_z, *rbar_z, *rbar_z1;
    uint2 *Sd_tc, *PQ1_tc, *PQ2_tc;
    float *F_rel;
};

static inline bool ws_fuse_l1v_ok(const WsLaunchCtx& x) {
    return x.L == 1 && x.l0vec && x.C0 == 1 && !x.l0dir && !x.b2p &&
           x.W.l0vec_n == 1 && x.W.l0s2_n == 0 && !x.sb.on && (x.Sp == 2 || x.Sp == 3);
}
static inline bool ws_fuse_l1v_fwd(const WsLaunchCtx& x) {
    static const int env = std::getenv("LOUPT_WS_FUSE_L1V_FWD") ? std::atoi(std::getenv("LOUPT_WS_FUSE_L1V_FWD")) : 0;
    return env != 0 && ws_fuse_l1v_ok(x);
}
static inline bool ws_fuse_l1v_bwd(const WsLaunchCtx& x) {
    static const int env = std::getenv("LOUPT_WS_FUSE_L1V_BWD") ? std::atoi(std::getenv("LOUPT_WS_FUSE_L1V_BWD")) : 1;
    return env != 0 && ws_fuse_l1v_ok(x);
}

void ws_launch_k0(const WsLaunchCtx& x);
void ws_launch_l1v_fwd(const WsLaunchCtx& x);
void ws_launch_l1_fwd_r2(const WsLaunchCtx& x);
void ws_launch_l1_fwd_r1(const WsLaunchCtx& x);
void ws_launch_l2_fwd(const WsLaunchCtx& x);
void ws_launch_a3_fdg(const WsLaunchCtx& x);
void ws_launch_l2_bwd_unfused(const WsLaunchCtx& x);
void ws_launch_l1_dg(const WsLaunchCtx& x);
void ws_launch_l1_bwd_r2(const WsLaunchCtx& x);
void ws_launch_l1_bwd_r1(const WsLaunchCtx& x);
void ws_launch_l1v_bwd(const WsLaunchCtx& x);
void ws_launch_k0b_tail(const WsLaunchCtx& x);
void ws_launch_zbl_red(const WsLaunchCtx& x);

}  // namespace ws
}  // namespace loupt
