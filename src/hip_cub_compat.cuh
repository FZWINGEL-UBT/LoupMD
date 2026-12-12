#pragma once
// Self-contained HIP compatibility layer for the two CUB device primitives used by LoupMD
// (cub::DeviceScan::ExclusiveSum and cub::DeviceRadixSort::SortPairs), used when LOUP_HIP is
// defined and hipCUB / rocPRIM is not installed in ROCm.
//
// Properties:
//   - Zero external dependencies beyond HIP runtime + src/gpu_compat.cuh.
//   - Stream-capture safe (no host synchronization, no internal allocations).
//   - Wave32 and wave64 safe (32-lane sub-group shuffles and ballots only).
//   - Supports arbitrary item counts (0 .. 10^8+), in-place ExclusiveSum (d_in == d_out),
//     stable deterministic SortPairs for signed and unsigned 32/64-bit keys with arbitrary
//     [begin_bit, end_bit) ranges.

#if defined(LOUP_HIP)

#include "gpu_compat.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cub {

namespace detail {

constexpr int kScanThreads = 256;
constexpr int kScanItems = 4;
constexpr int kScanTile = kScanThreads * kScanItems;  // 1024 items/block

constexpr int kRadixThreads = 256;
constexpr int kRadixBins = 16;  // 4 bits per pass

inline size_t align_up(size_t x, size_t a = 256) { return (x + a - 1) & ~(a - 1); }

template <typename T>
__global__ LOUP_HIP_BOUNDS(kScanThreads) void exclusive_sum_tile_kernel(
    const T* __restrict__ d_in, T* __restrict__ d_out, T* __restrict__ block_sums, int n) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = blockIdx.x * kScanTile + tid * kScanItems;

    T v[kScanItems];
    T tsum = T(0);
    #pragma unroll
    for (int k = 0; k < kScanItems; ++k) {
        const int idx = base + k;
        v[k] = (idx < n) ? d_in[idx] : T(0);
        tsum += v[k];
    }

    // Inclusive scan within 32-lane logical warp
    T w = tsum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const T u = loup_shfl_up32(w, d);
        if (lane >= d) w += u;
    }

    __shared__ T s_warp[8];
    if (lane == 31) s_warp[warp] = w;
    __syncthreads();

    if (tid == 0) {
        T run = T(0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const T t = s_warp[i];
            s_warp[i] = run;
            run += t;
        }
        if (block_sums) block_sums[blockIdx.x] = run;
    }
    __syncthreads();

    T pref = (w - tsum) + s_warp[warp];
    #pragma unroll
    for (int k = 0; k < kScanItems; ++k) {
        const int idx = base + k;
        if (idx < n) d_out[idx] = pref;
        pref += v[k];
    }
}

template <typename T>
__global__ LOUP_HIP_BOUNDS(kScanThreads) void exclusive_sum_add_kernel(
    T* __restrict__ d_out, const T* __restrict__ block_offsets, int n) {
    const T off = block_offsets[blockIdx.x];
    const int base = blockIdx.x * kScanTile + threadIdx.x * kScanItems;
    #pragma unroll
    for (int k = 0; k < kScanItems; ++k) {
        const int idx = base + k;
        if (idx < n) d_out[idx] += off;
    }
}

template <typename T>
inline size_t exclusive_sum_temp_bytes(int n) {
    if (n <= kScanTile) return 256;
    size_t total = 0;
    int cur = n;
    while (cur > kScanTile) {
        const int nb = (cur + kScanTile - 1) / kScanTile;
        total += align_up((size_t)nb * sizeof(T));
        cur = nb;
    }
    return total < 256 ? 256 : total;
}

template <typename T>
inline hipError_t exclusive_sum_run(void* tmp, size_t tmp_bytes, const T* d_in, T* d_out, int n, hipStream_t stream) {
    if (n <= 0) return hipSuccess;
    const int nb = (n + kScanTile - 1) / kScanTile;
    if (nb == 1) {
        exclusive_sum_tile_kernel<T><<<1, kScanThreads, 0, stream>>>(d_in, d_out, nullptr, n);
        return hipGetLastError();
    }
    const size_t level_bytes = align_up((size_t)nb * sizeof(T));
    if (tmp_bytes < level_bytes) return hipErrorInvalidValue;
    T* block_sums = reinterpret_cast<T*>(tmp);
    void* next_tmp = reinterpret_cast<char*>(tmp) + level_bytes;
    const size_t next_bytes = tmp_bytes - level_bytes;

    exclusive_sum_tile_kernel<T><<<nb, kScanThreads, 0, stream>>>(d_in, d_out, block_sums, n);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    err = exclusive_sum_run<T>(next_tmp, next_bytes, block_sums, block_sums, nb, stream);
    if (err != hipSuccess) return err;

    exclusive_sum_add_kernel<T><<<nb, kScanThreads, 0, stream>>>(d_out, block_sums, n);
    return hipGetLastError();
}

template <typename KeyT>
struct RadixKeyTraits {
    using UKey = typename std::make_unsigned<KeyT>::type;
    static __device__ __forceinline__ UKey to_ordered(KeyT k) {
        UKey u = static_cast<UKey>(k);
        if constexpr (std::is_signed<KeyT>::value) {
            u ^= (UKey(1) << (sizeof(KeyT) * 8 - 1));
        }
        return u;
    }
};

template <typename KeyT>
__global__ LOUP_HIP_BOUNDS(kRadixThreads) void radix_hist_kernel(
    const KeyT* __restrict__ keys, int* __restrict__ block_hist, int n, int n_blk, int shift, unsigned mask) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int idx = blockIdx.x * kRadixThreads + tid;
    const bool valid = idx < n;
    const unsigned digit = valid ? (static_cast<unsigned>(RadixKeyTraits<KeyT>::to_ordered(keys[idx]) >> shift) & mask)
                                 : 0u;

    __shared__ int s_wc[8][kRadixBins];
    #pragma unroll
    for (int d = 0; d < kRadixBins; ++d) {
        const unsigned m = loup_ballot32(valid && digit == (unsigned)d);
        if (lane == 0) s_wc[warp][d] = __popc(m);
    }
    __syncthreads();

    if (tid < kRadixBins) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wc[w][tid];
        block_hist[(size_t)tid * n_blk + blockIdx.x] = tot;
    }
}

template <typename KeyT, typename ValT>
__global__ LOUP_HIP_BOUNDS(kRadixThreads) void radix_scatter_kernel(
    const KeyT* __restrict__ keys_in, KeyT* __restrict__ keys_out,
    const ValT* __restrict__ vals_in, ValT* __restrict__ vals_out,
    const int* __restrict__ block_offsets, int n, int n_blk, int shift, unsigned mask) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int idx = blockIdx.x * kRadixThreads + tid;
    const bool valid = idx < n;
    const KeyT key = valid ? keys_in[idx] : KeyT(0);
    const ValT val = valid ? vals_in[idx] : ValT(0);
    const unsigned digit = valid ? (static_cast<unsigned>(RadixKeyTraits<KeyT>::to_ordered(key) >> shift) & mask) : 0u;

    __shared__ int s_wc[8][kRadixBins];
    unsigned my_mask = 0u;
    #pragma unroll
    for (int d = 0; d < kRadixBins; ++d) {
        const unsigned m = loup_ballot32(valid && digit == (unsigned)d);
        if (lane == 0) s_wc[warp][d] = __popc(m);
        if (valid && digit == (unsigned)d) my_mask = m;
    }
    __syncthreads();

    if (tid < kRadixBins) {
        int run = block_offsets[(size_t)tid * n_blk + blockIdx.x];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = s_wc[w][tid];
            s_wc[w][tid] = run;
            run += c;
        }
    }
    __syncthreads();

    if (valid) {
        const int rank_in_warp = __popc(my_mask & ((1u << lane) - 1u));
        const int dst = s_wc[warp][digit] + rank_in_warp;
        keys_out[dst] = key;
        vals_out[dst] = val;
    }
}

}  // namespace detail

struct DeviceScan {
    template <typename InputIteratorT, typename OutputIteratorT>
    static hipError_t ExclusiveSum(void* d_temp_storage, size_t& temp_storage_bytes,
                                   InputIteratorT d_in, OutputIteratorT d_out, int num_items,
                                   hipStream_t stream = nullptr) {
        using T = typename std::remove_cv<typename std::remove_pointer<OutputIteratorT>::type>::type;
        const size_t need = detail::exclusive_sum_temp_bytes<T>(num_items);
        if (d_temp_storage == nullptr) {
            temp_storage_bytes = need;
            return hipSuccess;
        }
        return detail::exclusive_sum_run<T>(d_temp_storage, temp_storage_bytes, d_in, d_out, num_items, stream);
    }
};

struct DeviceRadixSort {
    template <typename KeyT, typename ValT>
    static hipError_t SortPairs(void* d_temp_storage, size_t& temp_storage_bytes,
                                const KeyT* d_keys_in, KeyT* d_keys_out,
                                const ValT* d_values_in, ValT* d_values_out,
                                int num_items, int begin_bit = 0, int end_bit = sizeof(KeyT) * 8,
                                hipStream_t stream = nullptr) {
        const int max_bits = static_cast<int>(sizeof(KeyT) * 8);
        if (begin_bit < 0) begin_bit = 0;
        if (end_bit > max_bits) end_bit = max_bits;
        const int n_bits = end_bit > begin_bit ? (end_bit - begin_bit) : 0;
        const int n_passes = (n_bits + 3) / 4;
        const int n_blk = num_items > 0 ? (num_items + detail::kRadixThreads - 1) / detail::kRadixThreads : 1;
        const int hist_len = detail::kRadixBins * n_blk;

        const size_t hist_bytes = detail::align_up((size_t)hist_len * sizeof(int));
        const size_t scan_bytes = detail::align_up(detail::exclusive_sum_temp_bytes<int>(hist_len));
        const size_t ping_k_bytes = (n_passes >= 2 && num_items > 0) ? detail::align_up((size_t)num_items * sizeof(KeyT)) : 0;
        const size_t ping_v_bytes = (n_passes >= 2 && num_items > 0) ? detail::align_up((size_t)num_items * sizeof(ValT)) : 0;
        const size_t total = hist_bytes + scan_bytes + ping_k_bytes + ping_v_bytes;

        if (d_temp_storage == nullptr) {
            temp_storage_bytes = total < 256 ? 256 : total;
            return hipSuccess;
        }
        if (num_items <= 0) return hipSuccess;
        if (n_passes == 0) {
            hipError_t err = hipMemcpyAsync(d_keys_out, d_keys_in, (size_t)num_items * sizeof(KeyT),
                                            hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) return err;
            return hipMemcpyAsync(d_values_out, d_values_in, (size_t)num_items * sizeof(ValT),
                                  hipMemcpyDeviceToDevice, stream);
        }
        if (temp_storage_bytes < total) return hipErrorInvalidValue;

        char* base = reinterpret_cast<char*>(d_temp_storage);
        int* d_hist = reinterpret_cast<int*>(base);
        void* d_scan_tmp = base + hist_bytes;
        KeyT* d_tmp_k = reinterpret_cast<KeyT*>(base + hist_bytes + scan_bytes);
        ValT* d_tmp_v = reinterpret_cast<ValT*>(base + hist_bytes + scan_bytes + ping_k_bytes);

        const KeyT* cur_k_in = d_keys_in;
        const ValT* cur_v_in = d_values_in;
        // Choose first destination so that the final pass (pass n_passes - 1) always writes to (d_keys_out, d_values_out).
        KeyT* cur_k_out = (n_passes & 1) ? d_keys_out : d_tmp_k;
        ValT* cur_v_out = (n_passes & 1) ? d_values_out : d_tmp_v;

        for (int p = 0; p < n_passes; ++p) {
            const int shift = begin_bit + 4 * p;
            const int rem = end_bit - shift;
            const unsigned mask = (rem >= 4) ? 0xFu : ((1u << rem) - 1u);

            detail::radix_hist_kernel<KeyT><<<n_blk, detail::kRadixThreads, 0, stream>>>(
                cur_k_in, d_hist, num_items, n_blk, shift, mask);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            err = detail::exclusive_sum_run<int>(d_scan_tmp, scan_bytes, d_hist, d_hist, hist_len, stream);
            if (err != hipSuccess) return err;

            detail::radix_scatter_kernel<KeyT, ValT><<<n_blk, detail::kRadixThreads, 0, stream>>>(
                cur_k_in, cur_k_out, cur_v_in, cur_v_out, d_hist, num_items, n_blk, shift, mask);
            err = hipGetLastError();
            if (err != hipSuccess) return err;

            cur_k_in = cur_k_out;
            cur_v_in = cur_v_out;
            if (cur_k_out == d_keys_out) {
                cur_k_out = d_tmp_k;
                cur_v_out = d_tmp_v;
            } else {
                cur_k_out = d_keys_out;
                cur_v_out = d_values_out;
            }
        }
        return hipSuccess;
    }
};

}  // namespace cub

#endif  // LOUP_HIP
