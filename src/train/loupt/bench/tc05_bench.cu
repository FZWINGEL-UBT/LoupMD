// tc05_bench.cu (3 Dec 2026): Blackwell (sm_100a) tcgen05 / TMEM building blocks for the V16 dense phases, checked on
// the GPU against a float64 reference, and the dense phase's GEMM timed as tcgen05 against warp-level mma.sync.
//
//   nvcc -O3 -std=c++17 -arch=sm_100a tc05_bench.cu -o tc05_bench && ./tc05_bench
//
// The dense phase of kt_v16_k1 / k3 (one-layer, lmax 2, OPT & 32 / 64): for each of NLM rows lm of G (16 atoms x
// SNP 16, FP16 high halves), R = G_lm W_l[z] with W split into high and low FP16 halves (the cross term scaled by
// 2^11, kept in its own FP32 accumulator). Here 128 atoms (8 such tiles) form one tcgen05 M = 128 product; the species
// are handled by concatenating the S species' weights along N (each row later reads its own species' columns).
//
// Part 1 (check): one block, A 128 x 32, B N x 32 (K-major, no swizzle); D = Ah Bh and Dx = Al Bh + Ah Bl through
//   tcgen05.mma (two K = 16 steps, accumulate), commit -> mbarrier, tcgen05.ld; four layout / descriptor variants
//   (which byte offset is "leading" and which "stride" in the no-swizzle K-major canonical layout), so the run itself
//   says which reading is right.
// Part 2 (rate): the dense phase's products for many 128-atom groups: tcgen05 (one thread issues, TMEM accumulators,
//   tcgen05.ld) against mma.sync m16n8k16 (4 warps x 32 rows, B fragments from L1 as the engine's ldw) on the same
//   shapes. Prints ns per atom (whole GPU) and a checksum.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

// ------------------------------------------------------------------------------------------------ tcgen05 primitives
__device__ __forceinline__ uint32_t s_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// shared-memory matrix descriptor (sm_100: version 1), no swizzle; byte offsets in units of 16 B
__device__ __forceinline__ uint64_t umma_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
    uint64_t d = 0;
    d |= (uint64_t)((saddr >> 4) & 0x3FFFu);
    d |= (uint64_t)((lbo >> 4) & 0x3FFFu) << 16;
    d |= (uint64_t)((sbo >> 4) & 0x3FFFu) << 32;
    d |= (uint64_t)1 << 46;  // version 1
    return d;                // base offset 0, lbo mode 0, layout 0 (SWIZZLE_NONE)
}
// instruction descriptor, kind::f16: A / B FP16, D FP32, both K-major
__host__ __device__ constexpr uint32_t umma_idesc_f16(int M, int N) {
    return (1u << 4)                       // D format F32
           | (0u << 7) | (0u << 10)        // A, B F16
           | (0u << 15) | (0u << 16)       // A, B K-major
           | ((uint32_t)(N >> 3) << 17)    // N / 8
           | ((uint32_t)(M >> 4) << 24);   // M / 16
}
__device__ __forceinline__ void umma_f16(uint32_t dt, uint64_t ad, uint64_t bd, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(dt),
        "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void umma_commit(uint64_t* mbar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(s_u32(mbar))
                 : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(s_u32(mbar)), "r"(count) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    asm volatile(
        "{\n.reg .pred P1;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE_%=;\nbra WAIT_%=;\nDONE_%=:\n}\n" ::"r"(s_u32(mbar)),
        "r"(phase)
        : "memory");
}
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// warp-wide: allocate ncols (power of two >= 32) TMEM columns, the base address written to *dst (shared)
__device__ __forceinline__ void tmem_alloc(uint32_t* dst, uint32_t ncols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(s_u32(dst)), "r"(ncols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t taddr, uint32_t ncols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(ncols) : "memory");
}
// warp-wide: 16 consecutive FP32 columns of this thread's TMEM lane (32x32b shape: thread t <-> lane base + t)
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float (&v)[16]) {
    uint32_t r[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
        "%15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
          "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr));
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ void tmem_ld_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// canonical K-major no-swizzle placement: core matrix (row / 8, k / 8) at (k / 8) KS + (row / 8) RS bytes, its 8 rows of
// 16 B contiguous. Returns the half index.
__host__ __device__ inline int core_off(int row, int k, int KS, int RS) {
    return ((k >> 3) * KS + (row >> 3) * RS) / 2 + (row & 7) * 8 + (k & 7);
}

// ------------------------------------------------------------------------------------------------ part 1: check
// V & 1: layout (0: K-adjacent cores contiguous, KS 128, RS 128 K / 8; 1: row-adjacent contiguous, RS 128, KS 128 R / 8)
// V & 2: the descriptor's LBO / SBO swapped (0: LBO = KS (K direction), SBO = RS)
constexpr int KC = 32;  // K of the check
__global__ void __launch_bounds__(128) t05_check(int V, int N, const __half* Ah, const __half* Al, const __half* Bh,
                                                 const __half* Bl, float* D, float* Dx) {
    extern __shared__ __align__(1024) unsigned char sm[];
    __half* sAh = reinterpret_cast<__half*>(sm);
    __half* sAl = sAh + 128 * KC;
    __half* sBh = sAl + 128 * KC;
    __half* sBl = sBh + 256 * KC;
    __shared__ __align__(8) uint64_t mbar;
    __shared__ uint32_t tbase;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int lay = V & 1;
    const int KSa = lay ? 128 * (128 / 8) : 128, RSa = lay ? 128 : 128 * (KC / 8);
    const int KSb = lay ? 128 * (N / 8) : 128, RSb = lay ? 128 : 128 * (KC / 8);
    for (int i = tid; i < 128 * KC; i += 128) {
        const int r = i / KC, k = i % KC;
        sAh[core_off(r, k, KSa, RSa)] = Ah[i];
        sAl[core_off(r, k, KSa, RSa)] = Al[i];
    }
    for (int i = tid; i < N * KC; i += 128) {
        const int r = i / KC, k = i % KC;
        sBh[core_off(r, k, KSb, RSb)] = Bh[i];
        sBl[core_off(r, k, KSb, RSb)] = Bl[i];
    }
    fence_async_smem();
    if (tid == 0) mbar_init(&mbar, 1);
    if (warp == 0) tmem_alloc(&tbase, 512);
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const uint32_t tD = tbase, tX = tbase + 256;
    if (tid == 0) {
        const uint32_t idesc = umma_idesc_f16(128, N);
        const bool sw = (V & 2) != 0;
        for (int ks = 0; ks < KC / 16; ++ks) {
            const uint32_t aoff = ks * 2 * KSa, boff = ks * 2 * KSb;
            const uint64_t dAh = umma_desc(s_u32(sAh) + aoff, sw ? RSa : KSa, sw ? KSa : RSa);
            const uint64_t dAl = umma_desc(s_u32(sAl) + aoff, sw ? RSa : KSa, sw ? KSa : RSa);
            const uint64_t dBh = umma_desc(s_u32(sBh) + boff, sw ? RSb : KSb, sw ? KSb : RSb);
            const uint64_t dBl = umma_desc(s_u32(sBl) + boff, sw ? RSb : KSb, sw ? KSb : RSb);
            umma_f16(tD, dAh, dBh, idesc, ks > 0);
            umma_f16(tX, dAl, dBh, idesc, ks > 0);
            umma_f16(tX, dAh, dBl, idesc, 1);
        }
        umma_commit(&mbar);
    }
    mbar_wait(&mbar, 0);
    tc_fence_after();
    const int row = 32 * warp + lane;
    const uint32_t lofs = (uint32_t)(32 * warp) << 16;
    for (int c = 0; c < N; c += 16) {
        float v[16], x[16];
        tmem_ld16(tD + lofs + c, v);
        tmem_ld16(tX + lofs + c, x);
        tmem_ld_wait();
        for (int i = 0; i < 16; ++i) {
            D[row * N + c + i] = v[i];
            Dx[row * N + c + i] = x[i];
        }
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 0) tmem_free(tbase, 512);
}

// ------------------------------------------------------------------------------------------------ part 2: rate
// The dense phase of one 128-atom group: NLM rows of G (A_lm 128 x 16 FP16 high halves, K = SNP = 16), each times the
// weight of its l (B_l N x 16, high and low halves): D_lm = A_lm B_l^h, X_lm = A_lm B_l^l (the engine's OPT & 32 form:
// two products a k step). tcgen05: LB rows lm a batch (2 N LB TMEM columns), commit, wait, every warp reads its 32 rows.
template <int NLM, int N, int LB>
__global__ void __launch_bounds__(128) t05_rate(int iters, const __half* A, const __half* Bh, const __half* Bl, float* out) {
    static_assert(NLM % LB == 0 && 2 * N * LB <= 256, "batch fits 256 TMEM columns");
    extern __shared__ __align__(1024) unsigned char sm[];
    __half* sA = reinterpret_cast<__half*>(sm);           // NLM x [128 x 16]
    __half* sBh = sA + NLM * 128 * 16;                    // 3 l x [N x 16]
    __half* sBl = sBh + 3 * N * 16;
    __shared__ __align__(8) uint64_t mbar;
    __shared__ uint32_t tbase;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int KS = 128, RSA = 256, RSB = 256;  // K 16: two cores along K (128 B apart), row groups 256 B apart
    for (int i = tid; i < NLM * 128 * 16; i += 128) {
        const int lm = i / (128 * 16), r = (i / 16) % 128, k = i % 16;
        sA[lm * 128 * 16 + core_off(r, k, KS, RSA)] = A[i];
    }
    for (int i = tid; i < 3 * N * 16; i += 128) {
        const int l = i / (N * 16), r = (i / 16) % N, k = i % 16;
        sBh[l * N * 16 + core_off(r, k, KS, RSB)] = Bh[i];
        sBl[l * N * 16 + core_off(r, k, KS, RSB)] = Bl[i];
    }
    fence_async_smem();
    if (tid == 0) mbar_init(&mbar, 1);
    if (warp == 0) tmem_alloc(&tbase, 256);
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    constexpr uint32_t idesc = umma_idesc_f16(128, N);
    const uint32_t lofs = (uint32_t)(32 * warp) << 16;
    float acc = 0.0f;
    uint32_t phase = 0;
    for (int it = 0; it < iters; ++it) {
        for (int b0 = 0; b0 < NLM; b0 += LB) {
            if (tid == 0) {
                for (int q = 0; q < LB; ++q) {
                    const int lm = b0 + q, l = lm == 0 ? 0 : (lm < 4 ? 1 : 2);
                    const uint64_t dA = umma_desc(s_u32(sA + lm * 128 * 16), KS, RSA);
                    const uint64_t dBh = umma_desc(s_u32(sBh + l * N * 16), KS, RSB);
                    const uint64_t dBl = umma_desc(s_u32(sBl + l * N * 16), KS, RSB);
                    umma_f16(tbase + 2 * N * q, dA, dBh, idesc, 0);
                    umma_f16(tbase + 2 * N * q + N, dA, dBl, idesc, 0);
                }
                umma_commit(&mbar);
            }
            mbar_wait(&mbar, phase);
            phase ^= 1u;
            tc_fence_after();
#pragma unroll
            for (int c = 0; c < 2 * N * LB; c += 16) {
                float v[16];
                tmem_ld16(tbase + lofs + c, v);
                tmem_ld_wait();
#pragma unroll
                for (int i = 0; i < 16; ++i) acc += v[i];
            }
            tc_fence_before();
            __syncthreads();  // every warp has read the batch before the next one overwrites its columns
            tc_fence_after();
        }
    }
    out[blockIdx.x * 128 + tid] = acc;
    tc_fence_before();
    __syncthreads();
    if (warp == 0) tmem_free(tbase, 256);
}

// mma.sync baseline: the same products, 4 warps x 32 rows (two m16 tiles), A by ldmatrix from shared memory, B
// fragments from global (L1-resident), as the engine's ldw; N / 8 n tiles, two products (hi, lo) a tile
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const __half* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NLM, int N>
__global__ void __launch_bounds__(128) mma_rate(int iters, const __half* A, const uint2* Bf, float* out) {
    extern __shared__ __align__(1024) unsigned char sm[];
    __half* sA = reinterpret_cast<__half*>(sm);  // NLM x [128 rows x 24 halves (16 + 8 pad)]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < NLM * 128 * 16; i += 128) {
        const int lm = i / (128 * 16), r = (i / 16) % 128, k = i % 16;
        sA[(lm * 128 + r) * 24 + k] = A[i];
    }
    __syncthreads();
    const int mat = lane >> 3, r8 = lane & 7;
    const int arow = r8 + 8 * (mat & 1), acol = 8 * (mat >> 1);
    float acc = 0.0f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int lm = 0; lm < NLM; ++lm) {
            const int l = lm == 0 ? 0 : (lm < 4 ? 1 : 2);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t a[4];
                ldsm4(a, sA + (lm * 128 + 32 * warp + 16 * mt + arow) * 24 + acol);
                float d[N / 8][4], x[N / 8][4];
#pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const uint2 bh = __ldg(Bf + ((l * (N / 8) + j) * 2 + 0) * 32 + lane);
                    const uint2 bl = __ldg(Bf + ((l * (N / 8) + j) * 2 + 1) * 32 + lane);
                    d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.0f;
                    x[j][0] = x[j][1] = x[j][2] = x[j][3] = 0.0f;
                    mma16816(d[j], a, bh.x, bh.y);
                    mma16816(x[j], a, bl.x, bl.y);
                }
#pragma unroll
                for (int j = 0; j < N / 8; ++j) acc += d[j][0] + d[j][1] + d[j][2] + d[j][3] + x[j][0] + x[j][1] + x[j][2] + x[j][3];
            }
        }
    }
    out[blockIdx.x * 128 + tid] = acc;
}

// ------------------------------------------------------------------------------------------------ host
static float frand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}
static void split(float x, __half& h, __half& l) {
    h = __float2half_rn(x);
    l = __float2half_rn((x - __half2float(h)) * 2048.0f);
}

template <int NLM, int N, int LB>
static void rate(int sms) {
    const int blocks = sms * 2, iters = 4000;
    std::vector<__half> A(NLM * 128 * 16), Bh(3 * N * 16), Bl(3 * N * 16);
    uint32_t s = 7;
    for (auto& a : A) a = __float2half_rn(frand(s));
    for (size_t i = 0; i < Bh.size(); ++i) split(frand(s), Bh[i], Bl[i]);
    // mma.sync B fragments: tile (l, j), part p (hi / lo), lane: b0 = rows k 2 t4, 2 t4 + 1 of column g8, b1 = + 8
    std::vector<uint2> Bf(3 * (N / 8) * 2 * 32);
    for (int l = 0; l < 3; ++l)
        for (int j = 0; j < N / 8; ++j)
            for (int p = 0; p < 2; ++p)
                for (int ln = 0; ln < 32; ++ln) {
                    const int n = 8 * j + (ln >> 2), k0 = 2 * (ln & 3);
                    const auto& B = p ? Bl : Bh;
                    auto pk = [&](int k) {
                        const __half a = B[(l * N + n) * 16 + k], b = B[(l * N + n) * 16 + k + 1];
                        return (uint32_t)__half_as_ushort(a) | ((uint32_t)__half_as_ushort(b) << 16);
                    };
                    Bf[((l * (N / 8) + j) * 2 + p) * 32 + ln] = make_uint2(pk(k0), pk(k0 + 8));
                }
    __half *dA, *dBh, *dBl;
    uint2* dBf;
    float* dOut;
    CK(cudaMalloc(&dA, A.size() * 2));
    CK(cudaMalloc(&dBh, Bh.size() * 2));
    CK(cudaMalloc(&dBl, Bl.size() * 2));
    CK(cudaMalloc(&dBf, Bf.size() * sizeof(uint2)));
    CK(cudaMalloc(&dOut, blocks * 128 * sizeof(float)));
    CK(cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBh, Bh.data(), Bh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBl, Bl.data(), Bl.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBf, Bf.data(), Bf.size() * sizeof(uint2), cudaMemcpyHostToDevice));
    const size_t sm5 = (NLM * 128 * 16 + 2 * 3 * N * 16) * 2, smm = NLM * 128 * 24 * 2;
    CK(cudaFuncSetAttribute(t05_rate<NLM, N, LB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm5));
    CK(cudaFuncSetAttribute(mma_rate<NLM, N>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smm));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int rep = 0; rep < 2; ++rep) {
        float ms5 = 0.0f, msm = 0.0f;
        t05_rate<NLM, N, LB><<<blocks, 128, sm5>>>(iters / 10, dA, dBh, dBl, dOut);
        CK(cudaGetLastError());
        CK(cudaEventRecord(e0));
        t05_rate<NLM, N, LB><<<blocks, 128, sm5>>>(iters, dA, dBh, dBl, dOut);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms5, e0, e1));
        std::vector<float> o(blocks * 128);
        CK(cudaMemcpy(o.data(), dOut, o.size() * 4, cudaMemcpyDeviceToHost));
        double c5 = 0;
        for (float v : o) c5 += v;
        mma_rate<NLM, N><<<blocks, 128, smm>>>(iters / 10, dA, dBf, dOut);
        CK(cudaGetLastError());
        CK(cudaEventRecord(e0));
        mma_rate<NLM, N><<<blocks, 128, smm>>>(iters, dA, dBf, dOut);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&msm, e0, e1));
        CK(cudaMemcpy(o.data(), dOut, o.size() * 4, cudaMemcpyDeviceToHost));
        double cm = 0;
        for (float v : o) cm += v;
        const double atoms = (double)blocks * iters * 128;
        std::printf("rate NLM %d N %d LB %d: tcgen05 %.4f ns/atom, mma.sync %.4f ns/atom (ratio %.2f); checksums %.6e / %.6e\n",
                    NLM, N, LB, ms5 * 1e6 / atoms, msm * 1e6 / atoms, msm / ms5, c5, cm);
    }
    CK(cudaFree(dA)); CK(cudaFree(dBh)); CK(cudaFree(dBl)); CK(cudaFree(dBf)); CK(cudaFree(dOut));
}

int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("%s, cc %d.%d, %d SMs\n", p.name, p.major, p.minor, p.multiProcessorCount);
    if (p.major != 10) {
        std::printf("tcgen05 needs cc 10.x; nothing to run\n");
        return 0;
    }
    // part 1: check, N 32 and 96 (three species of 32 concatenated)
    for (int N : {32, 96}) {
        std::vector<float> a(128 * KC), b(N * KC);
        std::vector<__half> Ah(a.size()), Al(a.size()), Bh(b.size()), Bl(b.size());
        uint32_t s = 12345 + N;
        for (size_t i = 0; i < a.size(); ++i) { a[i] = frand(s); split(a[i], Ah[i], Al[i]); }
        for (size_t i = 0; i < b.size(); ++i) { b[i] = frand(s); split(b[i], Bh[i], Bl[i]); }
        __half *dAh, *dAl, *dBh, *dBl;
        float *dD, *dX;
        CK(cudaMalloc(&dAh, a.size() * 2)); CK(cudaMalloc(&dAl, a.size() * 2));
        CK(cudaMalloc(&dBh, b.size() * 2)); CK(cudaMalloc(&dBl, b.size() * 2));
        CK(cudaMalloc(&dD, 128 * N * 4)); CK(cudaMalloc(&dX, 128 * N * 4));
        CK(cudaMemcpy(dAh, Ah.data(), a.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dAl, Al.data(), a.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBh, Bh.data(), b.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dBl, Bl.data(), b.size() * 2, cudaMemcpyHostToDevice));
        const size_t smem = (2 * 128 * KC + 2 * 256 * KC) * 2;
        CK(cudaFuncSetAttribute(t05_check, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        for (int V = 0; V < 2; ++V) {  // V 2 / 3 (LBO / SBO swapped) were wrong on the B200 (round h) and V 3 faulted
            CK(cudaMemset(dD, 0, 128 * N * 4));
            CK(cudaMemset(dX, 0, 128 * N * 4));
            t05_check<<<1, 128, smem>>>(V, N, dAh, dAl, dBh, dBl, dD, dX);
            const cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                std::printf("check N %d V %d: %s (the context is lost; stopping)\n", N, V, cudaGetErrorString(e));
                return 1;
            }
            std::vector<float> D(128 * N), X(128 * N);
            CK(cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(X.data(), dX, X.size() * 4, cudaMemcpyDeviceToHost));
            double eh = 0, ef = 0, ex = 0, rms = 0;
            for (int r = 0; r < 128; ++r)
                for (int n = 0; n < N; ++n) {
                    double hh = 0, xx = 0, ex64 = 0;
                    for (int k = 0; k < KC; ++k) {
                        const double ah = __half2float(Ah[r * KC + k]), al = __half2float(Al[r * KC + k]);
                        const double bh = __half2float(Bh[n * KC + k]), bl = __half2float(Bl[n * KC + k]);
                        hh += ah * bh;
                        xx += al * bh + ah * bl;
                        ex64 += (double)a[r * KC + k] * b[n * KC + k];
                    }
                    eh = std::fmax(eh, std::fabs(D[r * N + n] - hh));
                    ex = std::fmax(ex, std::fabs(X[r * N + n] - xx));
                    ef = std::fmax(ef, std::fabs(D[r * N + n] + X[r * N + n] / 2048.0 - ex64));
                    rms += ex64 * ex64;
                }
            rms = std::sqrt(rms / (128.0 * N));
            std::printf("check N %d V %d (layout %d, LBO/SBO %s): max |D - Ah Bh| %.3e, max |X - cross| %.3e, "
                        "max |D + X/2048 - AB (fp64)| %.3e (rms AB %.3f) %s\n",
                        N, V, V & 1, (V & 2) ? "swapped" : "K / row", eh, ex, ef, rms, eh < 1e-3 && ex < 1e-2 ? "OK" : "WRONG");
        }
        CK(cudaFree(dAh)); CK(cudaFree(dAl)); CK(cudaFree(dBh)); CK(cudaFree(dBl)); CK(cudaFree(dD)); CK(cudaFree(dX));
    }
    // part 2: the dense phase's products, lmax 2 (NLM 9): own species (N 32: P | Q | P112 | Q112 of the K3 fold) and
    // the three species concatenated (N 96); lmax 3 (NLM 16, N 32)
    rate<9, 32, 3>(p.multiProcessorCount);
    rate<9, 96, 1>(p.multiProcessorCount);
    rate<16, 32, 4>(p.multiProcessorCount);
    return 0;
}
