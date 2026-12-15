// Smooth particle-mesh Ewald pieces shared by the D3 split sum (src/dispersion/d3_mesh.cuh, S6-D06, D78, D79) and
// MACE-POLAR-1's k-space on a mesh (src/polar_mesh.cu, ERSTREAM_IDEAS.md item 1): the cuFFT loader (dlopen, so the
// library loads and every other method runs without cuFFT), cardinal B-splines with their first and second
// derivatives (Essmann et al., J. Chem. Phys. 103, 8577 (1995)), the Euler-spline moduli and the 2-3-5 mesh sizes.
// Moved here from d3_mesh.cuh unchanged except for the second derivatives (bspline2) and a generic cuFFT message.
#pragma once

#include "gpu_api.hpp"

#if !defined(LOUP_HIP)
#include <cufft.h>
#else
using cufftResult = hipfftResult;
using cufftHandle = hipfftHandle;
using cufftType = hipfftType;
using cufftReal = hipfftReal;
using cufftComplex = hipfftComplex;
using cufftDoubleReal = hipfftDoubleReal;
using cufftDoubleComplex = hipfftDoubleComplex;
#ifndef CUFFT_SUCCESS
#define CUFFT_SUCCESS HIPFFT_SUCCESS
#endif
#ifndef CUFFT_R2C
#define CUFFT_R2C HIPFFT_R2C
#endif
#ifndef CUFFT_C2R
#define CUFFT_C2R HIPFFT_C2R
#endif
#ifndef CUFFT_D2Z
#define CUFFT_D2Z HIPFFT_D2Z
#endif
#ifndef CUFFT_Z2D
#define CUFFT_Z2D HIPFFT_Z2D
#endif
__host__ __device__ __forceinline__ hipfftComplex make_cuComplex(float x, float y) {
    return make_hipFloatComplex(x, y);
}
__host__ __device__ __forceinline__ hipfftDoubleComplex make_cuDoubleComplex(double x, double y) {
    return make_hipDoubleComplex(x, y);
}
#endif

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace loup::pme {

struct CufftApi {
    cufftResult (*plan3d)(cufftHandle*, int, int, int, cufftType) = nullptr;
    cufftResult (*plan_many)(cufftHandle*, int, int*, int*, int, int, int*, int, int, cufftType, int) = nullptr;
    cufftResult (*set_stream)(cufftHandle, cudaStream_t) = nullptr;
    cufftResult (*d2z)(cufftHandle, cufftDoubleReal*, cufftDoubleComplex*) = nullptr;
    cufftResult (*z2d)(cufftHandle, cufftDoubleComplex*, cufftDoubleReal*) = nullptr;
    cufftResult (*destroy)(cufftHandle) = nullptr;
    // optional (the FP32 POLAR mesh, LOUP_POLAR_MESH_FP32): null when this cuFFT / hipFFT lacks them
    cufftResult (*r2c)(cufftHandle, cufftReal*, cufftComplex*) = nullptr;
    cufftResult (*c2r)(cufftHandle, cufftComplex*, cufftReal*) = nullptr;
    std::string error;
};

inline const CufftApi& cufft_api() {
    static std::atomic<bool> ready{false};
    static CufftApi good;
    if (ready.load(std::memory_order_acquire)) return good;
    static std::mutex mu;
    static thread_local CufftApi last_err;
    std::lock_guard<std::mutex> lock(mu);
    if (ready.load(std::memory_order_acquire)) return good;
    auto probe = []() -> CufftApi {
        CufftApi a;
        void* h = nullptr;
#if !defined(LOUP_HIP)
        for (const char* name : {"libcufft.so.12", "libcufft.so.13", "libcufft.so"})
            if ((h = dlopen(name, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
        if (!h) {
            a.error = "cuFFT (libcufft.so.12) was not found: install it with pip install 'cuda-toolkit[cufft]' at the "
                      "version of the CUDA runtime";
            return a;
        }
        a.plan3d = reinterpret_cast<decltype(a.plan3d)>(dlsym(h, "cufftPlan3d"));
        a.plan_many = reinterpret_cast<decltype(a.plan_many)>(dlsym(h, "cufftPlanMany"));
        a.set_stream = reinterpret_cast<decltype(a.set_stream)>(dlsym(h, "cufftSetStream"));
        a.d2z = reinterpret_cast<decltype(a.d2z)>(dlsym(h, "cufftExecD2Z"));
        a.z2d = reinterpret_cast<decltype(a.z2d)>(dlsym(h, "cufftExecZ2D"));
        a.destroy = reinterpret_cast<decltype(a.destroy)>(dlsym(h, "cufftDestroy"));
        a.r2c = reinterpret_cast<decltype(a.r2c)>(dlsym(h, "cufftExecR2C"));
        a.c2r = reinterpret_cast<decltype(a.c2r)>(dlsym(h, "cufftExecC2R"));
        if (!a.plan3d || !a.set_stream || !a.d2z || !a.z2d || !a.destroy) a.error = "cuFFT lacks a needed function";
#else
        const char* env_hip = std::getenv("LOUP_HIPFFT");
        const char* env_cu = std::getenv("LOUP_CUFFT");
        const char* env = (env_hip && env_hip[0]) ? env_hip : ((env_cu && env_cu[0]) ? env_cu : nullptr);
        if (env) {
            h = dlopen(env, RTLD_NOW | RTLD_LOCAL);
        } else {
            std::vector<std::string> candidates = {"libhipfft.so.0", "libhipfft.so"};
            if (const char* rp = std::getenv("ROCM_PATH"); rp && rp[0]) {
                candidates.push_back(std::string(rp) + "/lib/libhipfft.so.0");
                candidates.push_back(std::string(rp) + "/lib/libhipfft.so");
            }
            candidates.push_back("/opt/rocm/lib/libhipfft.so.0");
            candidates.push_back("/opt/rocm/lib/libhipfft.so");
            for (const auto& name : candidates)
                if ((h = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
        }
        if (!h) {
            a.error = env ? (std::string("hipFFT could not be loaded from ") + env)
                          : "hipFFT (libhipfft.so.0) was not found: install ROCm hipFFT or set LOUP_HIPFFT";
            return a;
        }
        a.plan3d = reinterpret_cast<decltype(a.plan3d)>(dlsym(h, "hipfftPlan3d"));
        a.plan_many = reinterpret_cast<decltype(a.plan_many)>(dlsym(h, "hipfftPlanMany"));
        a.set_stream = reinterpret_cast<decltype(a.set_stream)>(dlsym(h, "hipfftSetStream"));
        a.d2z = reinterpret_cast<decltype(a.d2z)>(dlsym(h, "hipfftExecD2Z"));
        a.z2d = reinterpret_cast<decltype(a.z2d)>(dlsym(h, "hipfftExecZ2D"));
        a.destroy = reinterpret_cast<decltype(a.destroy)>(dlsym(h, "hipfftDestroy"));
        a.r2c = reinterpret_cast<decltype(a.r2c)>(dlsym(h, "hipfftExecR2C"));
        a.c2r = reinterpret_cast<decltype(a.c2r)>(dlsym(h, "hipfftExecC2R"));
        if (!a.plan3d || !a.plan_many || !a.set_stream || !a.d2z || !a.z2d || !a.destroy)
            a.error = "hipFFT lacks a needed function";
#endif
        return a;
    };
    CufftApi a = probe();
    if (a.error.empty()) {
        good = std::move(a);
        ready.store(true, std::memory_order_release);
        return good;
    }
    last_err = std::move(a);
    return last_err;
}

// Cardinal B-spline weights of order P at the offset w in [0, 1) and their w-derivatives (Essmann et al. 1995).
template <int P>
__device__ __forceinline__ void bspline(float w, float* m, float* dm) {
    m[P - 1] = 0.0f;
    m[1] = w;
    m[0] = 1.0f - w;
#pragma unroll
    for (int j = 3; j < P; ++j) {
        const float div = 1.0f / (j - 1);
        m[j - 1] = div * w * m[j - 2];
#pragma unroll
        for (int k = 1; k < j - 1; ++k) m[j - k - 1] = div * ((w + k) * m[j - k - 2] + (j - k - w) * m[j - k - 1]);
        m[0] = div * (1.0f - w) * m[0];
    }
    dm[0] = -m[0];
#pragma unroll
    for (int j = 1; j < P; ++j) dm[j] = m[j - 1] - m[j];
    const float div = 1.0f / (P - 1);
    m[P - 1] = div * w * m[P - 2];
#pragma unroll
    for (int k = 1; k < P - 1; ++k) m[P - k - 1] = div * ((w + k) * m[P - k - 2] + (P - k - w) * m[P - k - 1]);
    m[0] = div * (1.0f - w) * m[0];
}

// As bspline, plus the second w-derivatives (from order P - 2: M_P'' = M_{P-2}(x) - 2 M_{P-2}(x - 1) + M_{P-2}(x - 2)),
// for the forces of dipole stencils (ERSTREAM_IDEAS.md item 1). Same point order as bspline: m[j] is the weight of
// mesh point base + j. P >= 4.
template <int P>
__device__ __forceinline__ void bspline2(float w, float* m, float* dm, float* d2m) {
    static_assert(P >= 4, "second derivatives need order 4 or more");
    float b[P];  // order P - 2 in b[0 .. P - 3]
    b[P - 3] = 0.0f;
    b[1] = w;
    b[0] = 1.0f - w;
#pragma unroll
    for (int j = 3; j <= P - 2; ++j) {
        const float div = 1.0f / (j - 1);
        b[j - 1] = div * w * b[j - 2];
#pragma unroll
        for (int k = 1; k < j - 1; ++k) b[j - k - 1] = div * ((w + k) * b[j - k - 2] + (j - k - w) * b[j - k - 1]);
        b[0] = div * (1.0f - w) * b[0];
    }
    // order P - 2 sits at points base .. base + P - 3; its second difference spreads over base .. base + P - 1
    d2m[0] = b[0];
    d2m[1] = b[1] - 2.0f * b[0];
#pragma unroll
    for (int j = 2; j < P - 2; ++j) d2m[j] = b[j] - 2.0f * b[j - 1] + b[j - 2];
    d2m[P - 2] = -2.0f * b[P - 3] + b[P - 4];
    d2m[P - 1] = b[P - 3];
    bspline<P>(w, m, dm);
}

struct MeshDims {
    int k[3];
};

// Host: the Euler-spline moduli |b(m)|^2 of order P along an axis of K points.
inline std::vector<double> pme_moduli(int K, int P) {
    // M_P at the integers by M_n(x) = (x M_{n-1}(x) + (n - x) M_{n-1}(x - 1)) / (n - 1), M_2(1) = 1
    std::vector<double> mp(P + 1, 0.0);
    mp[1] = 1.0;
    for (int n = 3; n <= P; ++n) {
        std::vector<double> cur(P + 1, 0.0);
        for (int x = 1; x < n; ++x) cur[x] = (x * mp[x] + (n - x) * mp[x - 1]) / (n - 1);
        mp = cur;
    }
    std::vector<double> out(K);
    for (int m = 0; m < K; ++m) {
        double re = 0.0, im = 0.0;
        for (int k = 0; k <= P - 2; ++k) {
            const double a = 2.0 * M_PI * m * k / K;
            re += mp[k + 1] * std::cos(a);
            im += mp[k + 1] * std::sin(a);
        }
        const double den = re * re + im * im;
        out[m] = den > 1e-14 ? 1.0 / den : 0.0;
    }
    for (int m = 0; m < K; ++m)          // a zero of the denominator (odd orders at K / 2): the neighbours' mean
        if (out[m] == 0.0) out[m] = 0.5 * (out[(m + K - 1) % K] + out[(m + 1) % K]);
    return out;
}

// Host: the smallest K >= k whose prime factors are 2, 3 and 5.
inline int pme_good_size(int k) {
    for (int n = std::max(k, 1);; ++n) {
        int r = n;
        for (int p : {2, 3, 5})
            while (r % p == 0) r /= p;
        if (r == 1) return n;
    }
}

}  // namespace loup::pme
