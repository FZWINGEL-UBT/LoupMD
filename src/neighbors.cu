#include <type_traits>
#include "kernels_common.cuh"
#include "model.hpp"
#include "cell.hpp"
#include <cub/cub.cuh>
#include <cmath>

namespace loup {

struct CellMat64 {
    double c[9];     // row-major: row k is lattice vector a_k
    double inv[9];   // row-major inverse: frac = pos @ inv
};

__device__ __forceinline__ int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

__device__ __forceinline__ uint32_t float_to_ordered_uint(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__global__ void wrap_and_bin_kernel(
    int N, CellMat64 cell, int nx, int ny, int nz,
    const double* __restrict__ pos64,
    double* __restrict__ pos_wrapped,
    int* __restrict__ atom_wrap,
    int* __restrict__ atom_bin,
    int* __restrict__ bin_counts
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double x = pos64[i * 3 + 0], y = pos64[i * 3 + 1], z = pos64[i * 3 + 2];
    double fx = x * cell.inv[0] + y * cell.inv[3] + z * cell.inv[6];
    double fy = x * cell.inv[1] + y * cell.inv[4] + z * cell.inv[7];
    double fz = x * cell.inv[2] + y * cell.inv[5] + z * cell.inv[8];
    int wx = (int)floor(fx);
    int wy = (int)floor(fy);
    int wz = (int)floor(fz);
    fx -= (double)wx;
    fy -= (double)wy;
    fz -= (double)wz;
    // Handle tiny negative rounding like -1e-16 -> wrap
    if (fx >= 1.0) { fx -= 1.0; wx += 1; } else if (fx < 0.0) { fx += 1.0; wx -= 1; }
    if (fy >= 1.0) { fy -= 1.0; wy += 1; } else if (fy < 0.0) { fy += 1.0; wy -= 1; }
    if (fz >= 1.0) { fz -= 1.0; wz += 1; } else if (fz < 0.0) { fz += 1.0; wz -= 1; }

    pos_wrapped[i * 3 + 0] = fx * cell.c[0] + fy * cell.c[3] + fz * cell.c[6];
    pos_wrapped[i * 3 + 1] = fx * cell.c[1] + fy * cell.c[4] + fz * cell.c[7];
    pos_wrapped[i * 3 + 2] = fx * cell.c[2] + fy * cell.c[5] + fz * cell.c[8];
    atom_wrap[i * 3 + 0] = wx;
    atom_wrap[i * 3 + 1] = wy;
    atom_wrap[i * 3 + 2] = wz;

    int bx = min(nx - 1, max(0, (int)(fx * nx)));
    int by = min(ny - 1, max(0, (int)(fy * ny)));
    int bz = min(nz - 1, max(0, (int)(fz * nz)));
    int bid = (bx * ny + by) * nz + bz;
    atom_bin[i] = bid;
    atomicAdd(bin_counts + bid, 1);
}

__device__ __forceinline__ unsigned long long spread_bits16(unsigned v) {
    unsigned long long x = v & 0xFFFFu;
    x = (x | (x << 16)) & 0x0000FF0000FFull;
    x = (x | (x << 8)) & 0x00F00F00F00Full;
    x = (x | (x << 4)) & 0x0C30C30C30C3ull;
    x = (x | (x << 2)) & 0x249249249249ull;
    return x;
}

// Atom order key: species in the top bits (keeps the species groups the GEMMs rely on), then the Morton code of the
// atom's cell-list bin, so atoms close in space are close in memory (sender rows and sender-gradient atomics of an
// edge tile then stay in L2 for large or shuffled systems).
__global__ void atom_order_keys_kernel(
    int N, int nx, int ny, int nz,
    const int* __restrict__ species,
    const int* __restrict__ atom_bin,
    unsigned long long* __restrict__ keys,
    int* __restrict__ vals
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int bid = atom_bin[i];
    const unsigned bz = (unsigned)(bid % nz);
    const unsigned by = (unsigned)((bid / nz) % ny);
    const unsigned bx = (unsigned)(bid / (ny * nz));
    const unsigned long long m = spread_bits16(min(bx, 0xFFFFu)) | (spread_bits16(min(by, 0xFFFFu)) << 1) |
                                 (spread_bits16(min(bz, 0xFFFFu)) << 2);
    keys[i] = ((unsigned long long)species[i] << 48) | m;
    vals[i] = i;
}

// dst[i, :] = src[order[i], :] for a row-major [n, width] float64 array.
__global__ void gather_rows_f64_kernel(int n, int width, const int* __restrict__ order,
                                       const double* __restrict__ src, double* __restrict__ dst) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * width) return;
    const int i = k / width, c = k - i * width;
    dst[k] = src[(int64_t)order[i] * width + c];
}

__global__ void scatter_bins_kernel(
    int N,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_wrap,
    const int* __restrict__ species,
    const int* __restrict__ atom_bin,
    int* __restrict__ bin_cursor,
    int* __restrict__ bin_atom_id,
    double* __restrict__ bin_pos,
    float4* __restrict__ bin_pos_f32,
    int* __restrict__ bin_wrap,
    int* __restrict__ bin_sp
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int bid = atom_bin[i];
    int slot = atomicAdd(bin_cursor + bid, 1);
    const double px = pos_wrapped[i * 3 + 0];
    const double py = pos_wrapped[i * 3 + 1];
    const double pz = pos_wrapped[i * 3 + 2];
    bin_atom_id[slot] = i;
    bin_pos[slot * 3 + 0] = px;
    bin_pos[slot * 3 + 1] = py;
    bin_pos[slot * 3 + 2] = pz;
    bin_pos_f32[slot] = make_float4((float)px, (float)py, (float)pz, 0.0f);
    bin_wrap[slot * 3 + 0] = atom_wrap[i * 3 + 0];
    bin_wrap[slot * 3 + 1] = atom_wrap[i * 3 + 1];
    bin_wrap[slot * 3 + 2] = atom_wrap[i * 3 + 2];
    bin_sp[slot] = species[i];
}

// count / fill: kNeighborLanes consecutive lanes share one atom and split its neighbouring bins round-robin (lane g
// scans scan-order bins g, g + G, ...), so each lane does a 1/G share of the per-atom work without duplicating the
// per-bin bookkeeping (one thread per atom left the grid at N / 32 warps, ~8% occupancy for 5,000 atoms).
// fill_neighbors_kernel keeps the exact row order of the one-thread kernels (bins in scan order, slots in bin order):
// it counts each bin's candidates into shared memory, turns the counts into running offsets from row_ptr[i], and
// then writes every bin's edges from its offset. The candidate tests are repeated, but in parallel.
__device__ __forceinline__ unsigned neighbor_group_mask() {
    constexpr unsigned G = kNeighborLanes;
    constexpr unsigned ones = G == 32 ? 0xffffffffu : ((1u << G) - 1u);
    return ones << ((threadIdx.x & 31u) & ~(G - 1u));
}

// Walks the scan-order bins b = first, first + step, ... of atom i's (2rx+1)(2ry+1)(2rz+1) neighbourhood and calls
// visit(b, slot, j, r, ix, iy, iz) for every candidate within the list radius (same float pre-test / double band as the
// one-thread kernels).
// S120: a bin that cannot hold a candidate is skipped. Along cell axis a the atom sits at u_a (in bin units) inside its
// own bin, so a bin at offset o lies at least L_a = (o > 0 ? o - u_a : o < 0 ? u_a - o - 1 : 0) bin heights h_a / n_a
// away (h_a the spacing of the lattice planes): the box is at least max_a L_a away, and sqrt(sum_a L_a^2) in an
// orthogonal cell. Bins whose bound reaches r_hi (the float pre-test's radius, r_list plus its margin) hold no atom
// within r_list, so the rows (and their order) are unchanged.
template <class Visit>
__device__ __forceinline__ void scan_neighbor_bins(
    int i, int first, int step, const CellMat64& cell, int nx, int ny, int nz, int rx, int ry, int rz, double r_list2,
    float r_lo2_f32, float r_hi2_f32, double xi, double yi, double zi, int bid, const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id, const double* __restrict__ bin_pos, const float4* __restrict__ bin_pos_f32,
    Visit&& visit) {
    const float fxi = (float)xi, fyi = (float)yi, fzi = (float)zi;
    const int bxi = bid / (ny * nz);
    const int rem = bid - bxi * (ny * nz);
    const int byi = rem / nz;
    const int bzi = rem - byi * nz;
    // All in float (sm_120's FP64 rate is 1/64): the rounding of u_a and of the bound (~1e-5 A at 100 A positions) is
    // far inside r_hi's margin (>= 0.01 A).
    const int nb[3] = {nx, ny, nz}, bi[3] = {bxi, byi, bzi};
    float u[3], bh[3];
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        // column a of inv: f_a = pos . (inv[a], inv[3 + a], inv[6 + a])
        const float v0 = (float)cell.inv[a], v1 = (float)cell.inv[3 + a], v2 = (float)cell.inv[6 + a];
        u[a] = fmaf(fxi, v0, fmaf(fyi, v1, fzi * v2)) * (float)nb[a] - (float)bi[a];
        bh[a] = 1.0f / ((float)nb[a] * sqrtf(fmaf(v0, v0, fmaf(v1, v1, v2 * v2))));
    }
    const bool ortho = cell.c[1] == 0.0 && cell.c[2] == 0.0 && cell.c[3] == 0.0 && cell.c[5] == 0.0 &&
                       cell.c[6] == 0.0 && cell.c[7] == 0.0;
    auto gap = [](int o, float ua) { return o > 0 ? (float)o - ua : (o < 0 ? ua - (float)(o + 1) : 0.0f); };
    const int wy = 2 * ry + 1, wz = 2 * rz + 1, nscan = (2 * rx + 1) * wy * wz;
    for (int b = first; b < nscan; b += step) {
        const int qx = b / (wy * wz), qr = b - qx * (wy * wz), qy = qr / wz, qz = qr - qy * wz;
        {
            const float lx = gap(qx - rx, u[0]) * bh[0], ly = gap(qy - ry, u[1]) * bh[1],
                        lz = gap(qz - rz, u[2]) * bh[2];
            const float lb2 = ortho ? lx * lx + ly * ly + lz * lz : fmaxf(lx * lx, fmaxf(ly * ly, lz * lz));
            if (lb2 >= r_hi2_f32) continue;
        }
        const int raw_x = bxi + qx - rx, raw_y = byi + qy - ry, raw_z = bzi + qz - rz;
        const int ix = floor_div(raw_x, nx), iy = floor_div(raw_y, ny), iz = floor_div(raw_z, nz);
        const int bxj = raw_x - ix * nx, byj = raw_y - iy * ny, bzj = raw_z - iz * nz;
        // Same evaluation order as the one-thread kernels (product, then the hierarchical sums), so the float shift and
        // every distance, and therefore the sort keys, are bit-identical.
        const double sx_x = (double)ix * cell.c[0], sx_y = (double)ix * cell.c[1], sx_z = (double)ix * cell.c[2];
        const double sxy_x = sx_x + (double)iy * cell.c[3];
        const double sxy_y = sx_y + (double)iy * cell.c[4];
        const double sxy_z = sx_z + (double)iy * cell.c[5];
        const double s_x = sxy_x + (double)iz * cell.c[6];
        const double s_y = sxy_y + (double)iz * cell.c[7];
        const double s_z = sxy_z + (double)iz * cell.c[8];
        const float fs_x = (float)s_x, fs_y = (float)s_y, fs_z = (float)s_z;
        const int nbid = (bxj * ny + byj) * nz + bzj;
        const int b0 = bin_offsets[nbid], b1 = bin_offsets[nbid + 1];
        const bool zero_img = (ix == 0 && iy == 0 && iz == 0);
        for (int slot = b0; slot < b1; ++slot) {
            const float4 pj = __ldg(bin_pos_f32 + slot);
            const float fx = fxi - (pj.x + fs_x);
            const float fy = fyi - (pj.y + fs_y);
            const float fz = fzi - (pj.z + fs_z);
            const float fr2 = fx * fx + fy * fy + fz * fz;
            if (fr2 >= r_hi2_f32) continue;
            const int j = bin_atom_id[slot];
            if (zero_img && j == i) continue;
            float r;
            if (fr2 < r_lo2_f32) {
                r = sqrtf(fr2);
            } else {
                const double vx = xi - (bin_pos[slot * 3 + 0] + s_x);
                const double vy = yi - (bin_pos[slot * 3 + 1] + s_y);
                const double vz = zi - (bin_pos[slot * 3 + 2] + s_z);
                const double r2 = vx * vx + vy * vy + vz * vz;
                if (!(r2 < r_list2)) continue;
                r = (float)sqrt(r2);
            }
            visit(b, slot, j, r, ix, iy, iz);
        }
    }
}

__global__ void count_neighbors_kernel(
    int N, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    int* __restrict__ deg
) {
    constexpr int G = kNeighborLanes;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = t / G, g = t % G;
    if (i >= N) return;  // N * G threads cover whole groups, so a group exits together
    int count = 0;
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32,
                       pos_wrapped[i * 3 + 0], pos_wrapped[i * 3 + 1], pos_wrapped[i * 3 + 2], atom_bin[i],
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int, int, int, float, int, int, int) { ++count; });
    #pragma unroll
    for (int off = G / 2; off > 0; off >>= 1) count += __shfl_xor_sync(neighbor_group_mask(), count, off);
    if (g == 0) deg[i] = count;
}

// Dynamic shared memory: (blockDim.x / kNeighborLanes) * nscan ints (one bin-offset table per atom of the block).
__global__ void fill_neighbors_kernel(
    int N, int S, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_wrap,
    const int* __restrict__ species,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    const int* __restrict__ bin_wrap,
    const int* __restrict__ bin_sp,
    const int* __restrict__ row_ptr,
    int* __restrict__ tmp_snd,
    int* __restrict__ tmp_shifts,
    uint32_t* __restrict__ sort_keys,
    const int* __restrict__ go  // MD step graph: run only if *go (the rebuild gate's verdict); nullptr = always
) {
    if (go && !*go) return;
    extern __shared__ int s_bin_off[];
    constexpr int G = kNeighborLanes;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = t / G, g = t % G;
    if (i >= N) return;  // whole groups exit together; no block-wide barrier below
    const unsigned gmask = neighbor_group_mask();
    const int nscan = (2 * rx + 1) * (2 * ry + 1) * (2 * rz + 1);
    int* off = s_bin_off + (threadIdx.x / G) * nscan;
    const double xi = pos_wrapped[i * 3 + 0], yi = pos_wrapped[i * 3 + 1], zi = pos_wrapped[i * 3 + 2];
    const int bid = atom_bin[i];
    // Pass 1: per-bin candidate counts (lane g owns bins g, g + G, ...).
    for (int b = g; b < nscan; b += G) off[b] = 0;
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, xi, yi, zi, bid,
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int b, int, int, float, int, int, int) { ++off[b]; });
    __syncwarp(gmask);
    // Running offsets in scan order (as the one-thread kernels' cursor walk).
    if (g == 0) {
        int run = row_ptr[i];
        for (int b = 0; b < nscan; ++b) {
            const int c = off[b];
            off[b] = run;
            run += c;
        }
    }
    __syncwarp(gmask);
    // Pass 2: each bin's edges from its offset, in slot order.
    const int row_end = row_ptr[i + 1];
    const int wi_x = atom_wrap[i * 3 + 0], wi_y = atom_wrap[i * 3 + 1], wi_z = atom_wrap[i * 3 + 2];
    const int sp_i = species[i];
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, xi, yi, zi, bid,
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int b, int slot, int j, float r, int ix, int iy, int iz) {
                           const int pos = off[b]++;
                           if (pos >= row_end) return;
                           const int p = sym_pair(bin_sp[slot], sp_i, S);
                           tmp_snd[pos] = j;
                           tmp_shifts[pos * 3 + 0] = bin_wrap[slot * 3 + 0] - wi_x - ix;
                           tmp_shifts[pos * 3 + 1] = bin_wrap[slot * 3 + 1] - wi_y - iy;
                           tmp_shifts[pos * 3 + 2] = bin_wrap[slot * 3 + 2] - wi_z - iz;
                           sort_keys[pos] = ((uint32_t)p << 19) | (__float_as_uint(r) >> 12);
                       });
}

// p9: G lanes per atom (G = 16 or 32; LOUP_NL_LANES), for GPUs with many SMs where N / 4 warps leave the 8-lane
// kernels at a few warps per SM. Same scan and the same rows as count / fill_neighbors_kernel; fill's running bin
// offsets come from a group-parallel exclusive scan over contiguous bin chunks (exact integer sums).
template <int G>
__device__ __forceinline__ unsigned neighbor_group_mask_w() {
    constexpr unsigned ones = G == 32 ? 0xffffffffu : ((1u << G) - 1u);
    return ones << ((threadIdx.x & 31u) & ~(unsigned)(G - 1));
}

template <int G>
__global__ void count_neighbors_w_kernel(
    int N, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    int* __restrict__ deg
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = t / G, g = t % G;
    if (i >= N) return;
    int count = 0;
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32,
                       pos_wrapped[i * 3 + 0], pos_wrapped[i * 3 + 1], pos_wrapped[i * 3 + 2], atom_bin[i],
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int, int, int, float, int, int, int) { ++count; });
    #pragma unroll
    for (int off = G / 2; off > 0; off >>= 1) count += __shfl_xor_sync(neighbor_group_mask_w<G>(), count, off);
    if (g == 0) deg[i] = count;
}

template <int G>
__global__ void fill_neighbors_w_kernel(
    int N, int S, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_wrap,
    const int* __restrict__ species,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    const int* __restrict__ bin_wrap,
    const int* __restrict__ bin_sp,
    const int* __restrict__ row_ptr,
    int* __restrict__ tmp_snd,
    int* __restrict__ tmp_shifts,
    uint32_t* __restrict__ sort_keys,
    const int* __restrict__ go
) {
    if (go && !*go) return;
    extern __shared__ int s_bin_off[];
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = t / G, g = t % G;
    if (i >= N) return;
    const unsigned gmask = neighbor_group_mask_w<G>();
    const int nscan = (2 * rx + 1) * (2 * ry + 1) * (2 * rz + 1);
    int* off = s_bin_off + (threadIdx.x / G) * nscan;
    const double xi = pos_wrapped[i * 3 + 0], yi = pos_wrapped[i * 3 + 1], zi = pos_wrapped[i * 3 + 2];
    const int bid = atom_bin[i];
    for (int b = g; b < nscan; b += G) off[b] = 0;
    __syncwarp(gmask);
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, xi, yi, zi, bid,
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int b, int, int, float, int, int, int) { ++off[b]; });
    __syncwarp(gmask);
    // Running offsets in scan order: lane g sums the contiguous chunk [g * C, (g + 1) * C), the group scans the chunk
    // sums, then each lane writes its chunk's offsets.
    {
        const int C = (nscan + G - 1) / G;
        const int b0 = g * C, b1 = min(nscan, b0 + C);
        int csum = 0;
        for (int b = b0; b < b1; ++b) csum += off[b];
        int incl = csum;
        #pragma unroll
        for (int d = 1; d < G; d <<= 1) {
            const int v = __shfl_up_sync(gmask, incl, d, G);
            if (g >= d) incl += v;
        }
        int run = row_ptr[i] + (incl - csum);
        __syncwarp(gmask);
        for (int b = b0; b < b1; ++b) {
            const int c = off[b];
            off[b] = run;
            run += c;
        }
    }
    __syncwarp(gmask);
    const int row_end = row_ptr[i + 1];
    const int wi_x = atom_wrap[i * 3 + 0], wi_y = atom_wrap[i * 3 + 1], wi_z = atom_wrap[i * 3 + 2];
    const int sp_i = species[i];
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, xi, yi, zi, bid,
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int b, int slot, int j, float r, int ix, int iy, int iz) {
                           const int pos = off[b]++;
                           if (pos >= row_end) return;
                           const int p = sym_pair(bin_sp[slot], sp_i, S);
                           tmp_snd[pos] = j;
                           tmp_shifts[pos * 3 + 0] = bin_wrap[slot * 3 + 0] - wi_x - ix;
                           tmp_shifts[pos * 3 + 1] = bin_wrap[slot * 3 + 1] - wi_y - iy;
                           tmp_shifts[pos * 3 + 2] = bin_wrap[slot * 3 + 2] - wi_z - iz;
                           sort_keys[pos] = ((uint32_t)p << 19) | (__float_as_uint(r) >> 12);
                       });
}
// Host launchers (lanes = 16 or 32): engine.cu cannot launch these template instances itself (TU-local stubs).
void launch_count_neighbors_w(int lanes, int grid, int blk, cudaStream_t st, int N, CellMat64 cell, int nx, int ny, int nz, int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32, const double* pos_wrapped, const int* atom_bin, const int* bin_offsets, const int* bin_atom_id, const double* bin_pos, const float4* bin_pos_f32, int* deg) {
    if (lanes == 32) count_neighbors_w_kernel<32><<<grid, blk, 0, st>>>(N, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, deg);
    else             count_neighbors_w_kernel<16><<<grid, blk, 0, st>>>(N, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, deg);
}
void launch_fill_neighbors_w(int lanes, int grid, int blk, size_t smem, cudaStream_t st, int N, int S, CellMat64 cell, int nx, int ny, int nz, int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32, const double* pos_wrapped, const int* atom_wrap, const int* species, const int* atom_bin, const int* bin_offsets, const int* bin_atom_id, const double* bin_pos, const float4* bin_pos_f32, const int* bin_wrap, const int* bin_sp, const int* row_ptr, int* tmp_snd, int* tmp_shifts, uint32_t* sort_keys, const int* go) {
    if (lanes == 32) fill_neighbors_w_kernel<32><<<grid, blk, smem, st>>>(N, S, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, atom_wrap, species, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, bin_wrap, bin_sp, row_ptr, tmp_snd, tmp_shifts, sort_keys, go);
    else             fill_neighbors_w_kernel<16><<<grid, blk, smem, st>>>(N, S, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, atom_wrap, species, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, bin_wrap, bin_sp, row_ptr, tmp_snd, tmp_shifts, sort_keys, go);
}

// p12: the one-pass rebuild (LOUP_NL_ONEPASS=1, the MD step graph's rebuild branch). One scan per atom: G lanes
// append the atom's candidates to its padded row (stride slots) through a shared-memory counter, each as one key,
// (sym_pair << 19 | length bits) << 32 | scan bin << 22 | bin slot, and write the degree (the true count, also when it
// exceeds the stride: the gate then sends the rebuild to the host). Needs nscan <= 1024 and NT <= 2^22.
template <int G>
__global__ __launch_bounds__(128) void fill1_neighbors_kernel(
    int N, int S, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ species,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    const int* __restrict__ bin_sp,
    int stride,
    unsigned long long* __restrict__ keys,
    int* __restrict__ deg
) {
    __shared__ int s_cnt[128 / G];
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = t / G, g = t % G, a = threadIdx.x / G;
    if (i >= N) return;  // whole groups exit together
    const unsigned gmask = neighbor_group_mask_w<G>();
    if (g == 0) s_cnt[a] = 0;
    __syncwarp(gmask);
    unsigned long long* row = keys + (size_t)i * stride;
    const int sp_i = species[i];
    scan_neighbor_bins(i, g, G, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32,
                       pos_wrapped[i * 3 + 0], pos_wrapped[i * 3 + 1], pos_wrapped[i * 3 + 2], atom_bin[i],
                       bin_offsets, bin_atom_id, bin_pos, bin_pos_f32,
                       [&](int b, int slot, int, float r, int, int, int) {
                           const int pos = atomicAdd(&s_cnt[a], 1);
                           if (pos >= stride) return;
                           const int p = sym_pair(bin_sp[slot], sp_i, S);
                           const uint32_t k = ((uint32_t)p << 19) | (__float_as_uint(r) >> 12);
                           row[pos] = ((unsigned long long)k << 32) | ((unsigned long long)b << 22) | (unsigned)slot;
                       });
    __syncwarp(gmask);
    if (g == 0) deg[i] = s_cnt[a];
}

// p12: sorts each padded row (keys are unique: the scan bin and slot break the length ties in the three-pass build's
// fill order) and gathers it as sort_gather_row does, the sender and the image shift decoded from (scan bin, slot).
__global__ void sort_gather_rows1_kernel(
    CellMat64 cell, int nx, int ny, int nz, int rx, int ry, int rz, int stride,
    const int* __restrict__ row_ptr, const unsigned long long* __restrict__ keys,
    const int* __restrict__ atom_bin, const int* __restrict__ atom_wrap,
    const int* __restrict__ bin_atom_id, const int* __restrict__ bin_wrap,
    const int* __restrict__ species, const double* __restrict__ pos64,
    int* __restrict__ senders, double* __restrict__ shift_cart, char4* __restrict__ cell_codes,
    float4* __restrict__ ref_vec_snd, int* __restrict__ order_err, const int* __restrict__ go
) {
    if (go && !*go) return;
    extern __shared__ unsigned long long smem_keys[];
    const int i = blockIdx.x;
    const int b = row_ptr[i];
    const int L = row_ptr[i + 1] - b;
    if (L == 0) return;
    unsigned long long* sk = smem_keys;
    int P = 1;
    while (P < L) P <<= 1;
    const unsigned long long* row = keys + (size_t)i * stride;
    for (int t = threadIdx.x; t < P; t += blockDim.x) sk[t] = t < L ? row[t] : ~0ull;
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int q = threadIdx.x; q < (P >> 1); q += blockDim.x) {
                const int t = 2 * q - (q & (j - 1));
                const unsigned long long x = sk[t], y = sk[t + j];
                if ((x > y) == ((t & k) == 0)) {
                    sk[t] = y;
                    sk[t + j] = x;
                }
            }
            __syncthreads();
        }
    }
    const int bid = atom_bin[i];
    const int bxi = bid / (ny * nz);
    const int brem = bid - bxi * (ny * nz);
    const int byi = brem / nz;
    const int bzi = brem - byi * nz;
    const int wy = 2 * ry + 1, wz = 2 * rz + 1;
    const int wi_x = atom_wrap[i * 3 + 0], wi_y = atom_wrap[i * 3 + 1], wi_z = atom_wrap[i * 3 + 2];
    const double px = (ref_vec_snd && pos64) ? pos64[i * 3 + 0] : 0.0;
    const double py = (ref_vec_snd && pos64) ? pos64[i * 3 + 1] : 0.0;
    const double pz = (ref_vec_snd && pos64) ? pos64[i * 3 + 2] : 0.0;
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        const unsigned lo = (unsigned)sk[t];
        const int bs = (int)(lo >> 22), slot = (int)(lo & 0x3FFFFFu);
        const int qx = bs / (wy * wz), qr = bs - qx * (wy * wz), qy = qr / wz, qz = qr - qy * wz;
        const int jx = floor_div(bxi + qx - rx, nx), jy = floor_div(byi + qy - ry, ny), jz = floor_div(bzi + qz - rz, nz);
        const int e = b + t;
        const int snd = bin_atom_id[slot];
        senders[e] = snd;
        const int ix = bin_wrap[slot * 3 + 0] - wi_x - jx;
        const int iy = bin_wrap[slot * 3 + 1] - wi_y - jy;
        const int iz = bin_wrap[slot * 3 + 2] - wi_z - jz;
        const double sx = (double)ix;
        const double sy = (double)iy;
        const double sz = (double)iz;
        const double scx = sx * cell.c[0] + sy * cell.c[3] + sz * cell.c[6];
        const double scy = sx * cell.c[1] + sy * cell.c[4] + sz * cell.c[7];
        const double scz = sx * cell.c[2] + sy * cell.c[5] + sz * cell.c[8];
        shift_cart[e * 3 + 0] = scx;
        shift_cart[e * 3 + 1] = scy;
        shift_cart[e * 3 + 2] = scz;
        if (cell_codes) {
            const bool ok = (ix >= -127 && ix <= 127 && iy >= -127 && iy <= 127 && iz >= -127 && iz <= 127);
            cell_codes[e] = ok ? make_char4((signed char)ix, (signed char)iy, (signed char)iz, 0)
                               : make_char4(0, 0, 0, 1);
        }
        if (ref_vec_snd && pos64) {
            const double vx = (px - pos64[snd * 3 + 0]) + scx;
            const double vy = (py - pos64[snd * 3 + 1]) + scy;
            const double vz = (pz - pos64[snd * 3 + 2]) + scz;
            ref_vec_snd[e] = make_float4((float)vx, (float)vy, (float)vz, __int_as_float(snd));
        }
        if (t > 0 && species[snd] < species[bin_atom_id[(int)((unsigned)sk[t - 1] & 0x3FFFFFu)]]) *order_err = 1;
    }
}

// p12 check (LOUP_NL_ONEPASS_CHECK=1): rows whose degree differs, edges whose sender, shift, reference vector or cell
// code differs in any bit.
__global__ void nl_cmp_deg_kernel(int N, const int* __restrict__ row_ptr, const int* __restrict__ deg,
                                  unsigned int* __restrict__ bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && row_ptr[i + 1] - row_ptr[i] != deg[i]) atomicAdd(bad, 1u);
}
__global__ void nl_cmp_edges_kernel(int E, const int* __restrict__ s1, const int* __restrict__ s2,
                                    const double* __restrict__ c1, const double* __restrict__ c2,
                                    const float4* __restrict__ r1, const float4* __restrict__ r2,
                                    const char4* __restrict__ k1, const char4* __restrict__ k2,
                                    unsigned int* __restrict__ bad) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    bool d = s1[e] != s2[e];
    for (int a = 0; a < 3; ++a) d |= __double_as_longlong(c1[e * 3 + a]) != __double_as_longlong(c2[e * 3 + a]);
    if (r1 && r2) {
        const float4 x = r1[e], y = r2[e];
        d |= __float_as_uint(x.x) != __float_as_uint(y.x) || __float_as_uint(x.y) != __float_as_uint(y.y) ||
             __float_as_uint(x.z) != __float_as_uint(y.z) || __float_as_uint(x.w) != __float_as_uint(y.w);
    }
    if (k1 && k2) {
        const char4 x = k1[e], y = k2[e];
        d |= x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w;
    }
    if (d) atomicAdd(bad, 1u);
}

// Host launchers (engine.cu cannot launch the template instances itself).
void launch_fill1_neighbors(int lanes, int grid, cudaStream_t st, int N, int S, CellMat64 cell, int nx, int ny, int nz, int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32, const double* pos_wrapped, const int* species, const int* atom_bin, const int* bin_offsets, const int* bin_atom_id, const double* bin_pos, const float4* bin_pos_f32, const int* bin_sp, int stride, unsigned long long* keys, int* deg) {
    if (lanes == 32)      fill1_neighbors_kernel<32><<<grid, 128, 0, st>>>(N, S, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, species, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, bin_sp, stride, keys, deg);
    else if (lanes == 16) fill1_neighbors_kernel<16><<<grid, 128, 0, st>>>(N, S, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, species, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, bin_sp, stride, keys, deg);
    else                  fill1_neighbors_kernel<8><<<grid, 128, 0, st>>>(N, S, cell, nx, ny, nz, rx, ry, rz, r_list2, r_lo2_f32, r_hi2_f32, pos_wrapped, species, atom_bin, bin_offsets, bin_atom_id, bin_pos, bin_pos_f32, bin_sp, stride, keys, deg);
}
void launch_sort_gather_rows1(int N, int threads, size_t smem, cudaStream_t st, CellMat64 cell, int nx, int ny, int nz, int rx, int ry, int rz, int stride, const int* row_ptr, const unsigned long long* keys, const int* atom_bin, const int* atom_wrap, const int* bin_atom_id, const int* bin_wrap, const int* species, const double* pos64, int* senders, double* shift_cart, char4* cell_codes, float4* ref_vec_snd, int* order_err, const int* go) {
    sort_gather_rows1_kernel<<<N, threads, smem, st>>>(cell, nx, ny, nz, rx, ry, rz, stride, row_ptr, keys, atom_bin, atom_wrap, bin_atom_id, bin_wrap, species, pos64, senders, shift_cart, cell_codes, ref_vec_snd, order_err, go);
}
void launch_nl_cmp(int N, int E, cudaStream_t st, const int* row_ptr, const int* deg, const int* s1, const int* s2, const double* c1, const double* c2, const float4* r1, const float4* r2, const char4* k1, const char4* k2, unsigned int* bad) {
    nl_cmp_deg_kernel<<<(N + 255) / 256, 256, 0, st>>>(N, row_ptr, deg, bad);
    nl_cmp_edges_kernel<<<(E + 255) / 256, 256, 0, st>>>(E, s1, s2, c1, c2, r1, r2, k1, k2, bad + 1);
}

// One thread per atom (32-thread blocks): the build used on GPUs other than sm_120, where the lane-group kernels
// above have not been measured. Rows are written in sequential (bin, slot) order.
__global__ void count_neighbors_scalar_kernel(
    int N, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    int* __restrict__ deg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double xi = pos_wrapped[i * 3 + 0];
    double yi = pos_wrapped[i * 3 + 1];
    double zi = pos_wrapped[i * 3 + 2];
    float fxi = (float)xi, fyi = (float)yi, fzi = (float)zi;
    int bid = atom_bin[i];
    int bxi = bid / (ny * nz);
    int rem = bid - bxi * (ny * nz);
    int byi = rem / nz;
    int bzi = rem - byi * nz;

    int count = 0;
    for (int dx = -rx; dx <= rx; ++dx) {
        int raw_x = bxi + dx;
        int ix = floor_div(raw_x, nx);
        int bxj = raw_x - ix * nx;
        double sx_x = (double)ix * cell.c[0];
        double sx_y = (double)ix * cell.c[1];
        double sx_z = (double)ix * cell.c[2];
        for (int dy = -ry; dy <= ry; ++dy) {
            int raw_y = byi + dy;
            int iy = floor_div(raw_y, ny);
            int byj = raw_y - iy * ny;
            double sxy_x = sx_x + (double)iy * cell.c[3];
            double sxy_y = sx_y + (double)iy * cell.c[4];
            double sxy_z = sx_z + (double)iy * cell.c[5];
            for (int dz = -rz; dz <= rz; ++dz) {
                int raw_z = bzi + dz;
                int iz = floor_div(raw_z, nz);
                int bzj = raw_z - iz * nz;
                double s_x = sxy_x + (double)iz * cell.c[6];
                double s_y = sxy_y + (double)iz * cell.c[7];
                double s_z = sxy_z + (double)iz * cell.c[8];
                float fs_x = (float)s_x, fs_y = (float)s_y, fs_z = (float)s_z;
                int nbid = (bxj * ny + byj) * nz + bzj;
                int b0 = bin_offsets[nbid];
                int b1 = bin_offsets[nbid + 1];
                bool zero_img = (ix == 0 && iy == 0 && iz == 0);
                for (int slot = b0; slot < b1; ++slot) {
                    const float4 pj = __ldg(bin_pos_f32 + slot);
                    const float fx = fxi - (pj.x + fs_x);
                    const float fy = fyi - (pj.y + fs_y);
                    const float fz = fzi - (pj.z + fs_z);
                    const float fr2 = fx * fx + fy * fy + fz * fz;
                    if (fr2 >= r_hi2_f32) continue;
                    if (zero_img && bin_atom_id[slot] == i) continue;
                    if (fr2 < r_lo2_f32) {
                        ++count;
                    } else {
                        double vx = xi - (bin_pos[slot * 3 + 0] + s_x);
                        double vy = yi - (bin_pos[slot * 3 + 1] + s_y);
                        double vz = zi - (bin_pos[slot * 3 + 2] + s_z);
                        if (vx * vx + vy * vy + vz * vz < r_list2) ++count;
                    }
                }
            }
        }
    }
    deg[i] = count;
}

__global__ void fill_neighbors_scalar_kernel(
    int N, int S, CellMat64 cell, int nx, int ny, int nz,
    int rx, int ry, int rz, double r_list2, float r_lo2_f32, float r_hi2_f32,
    const double* __restrict__ pos_wrapped,
    const int* __restrict__ atom_wrap,
    const int* __restrict__ species,
    const int* __restrict__ atom_bin,
    const int* __restrict__ bin_offsets,
    const int* __restrict__ bin_atom_id,
    const double* __restrict__ bin_pos,
    const float4* __restrict__ bin_pos_f32,
    const int* __restrict__ bin_wrap,
    const int* __restrict__ bin_sp,
    const int* __restrict__ row_ptr,
    int* __restrict__ tmp_snd,
    int* __restrict__ tmp_shifts,
    uint32_t* __restrict__ sort_keys,
    const int* __restrict__ go  // as fill_neighbors_kernel
) {
    if (go && !*go) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double xi = pos_wrapped[i * 3 + 0];
    double yi = pos_wrapped[i * 3 + 1];
    double zi = pos_wrapped[i * 3 + 2];
    float fxi = (float)xi, fyi = (float)yi, fzi = (float)zi;
    int wi_x = atom_wrap[i * 3 + 0];
    int wi_y = atom_wrap[i * 3 + 1];
    int wi_z = atom_wrap[i * 3 + 2];
    int sp_i = species[i];

    int bid = atom_bin[i];
    int bxi = bid / (ny * nz);
    int rem = bid - bxi * (ny * nz);
    int byi = rem / nz;
    int bzi = rem - byi * nz;

    int cursor = row_ptr[i];
    const int row_end = row_ptr[i + 1];
    for (int dx = -rx; dx <= rx; ++dx) {
        int raw_x = bxi + dx;
        int ix = floor_div(raw_x, nx);
        int bxj = raw_x - ix * nx;
        double sx_x = (double)ix * cell.c[0];
        double sx_y = (double)ix * cell.c[1];
        double sx_z = (double)ix * cell.c[2];
        for (int dy = -ry; dy <= ry; ++dy) {
            int raw_y = byi + dy;
            int iy = floor_div(raw_y, ny);
            int byj = raw_y - iy * ny;
            double sxy_x = sx_x + (double)iy * cell.c[3];
            double sxy_y = sx_y + (double)iy * cell.c[4];
            double sxy_z = sx_z + (double)iy * cell.c[5];
            for (int dz = -rz; dz <= rz; ++dz) {
                int raw_z = bzi + dz;
                int iz = floor_div(raw_z, nz);
                int bzj = raw_z - iz * nz;
                double s_x = sxy_x + (double)iz * cell.c[6];
                double s_y = sxy_y + (double)iz * cell.c[7];
                double s_z = sxy_z + (double)iz * cell.c[8];
                float fs_x = (float)s_x, fs_y = (float)s_y, fs_z = (float)s_z;
                int nbid = (bxj * ny + byj) * nz + bzj;
                int b0 = bin_offsets[nbid];
                int b1 = bin_offsets[nbid + 1];
                bool zero_img = (ix == 0 && iy == 0 && iz == 0);
                for (int slot = b0; slot < b1; ++slot) {
                    const float4 pj = __ldg(bin_pos_f32 + slot);
                    const float fx = fxi - (pj.x + fs_x);
                    const float fy = fyi - (pj.y + fs_y);
                    const float fz = fzi - (pj.z + fs_z);
                    const float fr2 = fx * fx + fy * fy + fz * fz;
                    if (fr2 >= r_hi2_f32) continue;
                    int j = bin_atom_id[slot];
                    if (zero_img && j == i) continue;
                    float r;
                    if (fr2 < r_lo2_f32) {
                        r = sqrtf(fr2);
                    } else {
                        double vx = xi - (bin_pos[slot * 3 + 0] + s_x);
                        double vy = yi - (bin_pos[slot * 3 + 1] + s_y);
                        double vz = zi - (bin_pos[slot * 3 + 2] + s_z);
                        double r2 = vx * vx + vy * vy + vz * vz;
                        if (!(r2 < r_list2)) continue;
                        r = (float)sqrt(r2);
                    }
                    if (cursor < row_end) {
                        int shx = bin_wrap[slot * 3 + 0] - wi_x - ix;
                        int shy = bin_wrap[slot * 3 + 1] - wi_y - iy;
                        int shz = bin_wrap[slot * 3 + 2] - wi_z - iz;
                        int sp_j = bin_sp[slot];
                        int p = sym_pair(sp_j, sp_i, S);
                        tmp_snd[cursor] = j;
                        tmp_shifts[cursor * 3 + 0] = shx;
                        tmp_shifts[cursor * 3 + 1] = shy;
                        tmp_shifts[cursor * 3 + 2] = shz;
                        sort_keys[cursor] = ((uint32_t)p << 19) | (__float_as_uint(r) >> 12);
                        ++cursor;
                    }
                }
            }
        }
    }
}

// Largest row length (count kernels' degrees) into *out (zeroed by the caller): sizes sort_gather_rows_kernel's
// shared memory.
__global__ void max_degree_kernel(int N, const int* __restrict__ deg, int* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int d = __reduce_max_sync(0xffffffffu, i < N ? deg[i] : 0);
    if ((threadIdx.x & 31) == 0 && d > 0) atomicMax(out, d);
}

// One block per receiver row: sorts the row's edges by (key, fill position) -- the order of a stable segmented sort,
// as each edge's index is its fill position -- with a bitonic network over the row padded to a power of two, gathers
// the sorted edges (each integer image shift turned into its Cartesian offset shift @ cell in float64, so the per-step
// edge-vector kernel does six float64 additions instead of the full shift-cell product) and flags a row whose sender
// species decreases (the contract of layer 0's receiver-owned first_fwd_kernel). The network runs in shared
// memory sized for the longest row, or (kGlobal, rows too long for it) in `scratch` at 2 x the row start (a row padded
// to P < 2L entries stays inside its own 2L slots). Unlike cub::DeviceSegmentedSort, which reads its segment partition
// back to the host, it needs no host round trip.
template <bool kGlobal>
__device__ __forceinline__ void sort_gather_row(
    CellMat64 cell, const int* __restrict__ row_ptr, const uint32_t* __restrict__ sort_keys,
    const int* __restrict__ tmp_snd, const int* __restrict__ tmp_shifts, const int* __restrict__ species,
    const double* __restrict__ pos64,
    int* __restrict__ senders, double* __restrict__ shift_cart, char4* __restrict__ cell_codes,
    float4* __restrict__ ref_vec_snd,
    int* __restrict__ order_err, unsigned long long* __restrict__ scratch
) {
    extern __shared__ unsigned long long smem_keys[];
    const int b = row_ptr[blockIdx.x];
    const int L = row_ptr[blockIdx.x + 1] - b;
    if (L == 0) return;
    unsigned long long* sk = kGlobal ? scratch + 2 * (size_t)b : smem_keys;
    int P = 1;
    while (P < L) P <<= 1;
    for (int t = threadIdx.x; t < P; t += blockDim.x)
        sk[t] = t < L ? ((unsigned long long)sort_keys[b + t] << 32) | (unsigned int)(b + t) : ~0ull;
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int q = threadIdx.x; q < (P >> 1); q += blockDim.x) {
                const int t = 2 * q - (q & (j - 1));  // lower index of the q-th pair at distance j
                const unsigned long long x = sk[t], y = sk[t + j];
                if ((x > y) == ((t & k) == 0)) {
                    sk[t] = y;
                    sk[t + j] = x;
                }
            }
            __syncthreads();
        }
    }
    const double rx = (ref_vec_snd && pos64) ? pos64[blockIdx.x * 3 + 0] : 0.0;
    const double ry = (ref_vec_snd && pos64) ? pos64[blockIdx.x * 3 + 1] : 0.0;
    const double rz = (ref_vec_snd && pos64) ? pos64[blockIdx.x * 3 + 2] : 0.0;
    for (int t = threadIdx.x; t < L; t += blockDim.x) {
        const int src = (int)(unsigned int)sk[t];
        const int e = b + t;
        const int snd = tmp_snd[src];
        senders[e] = snd;
        const int ix = tmp_shifts[src * 3 + 0];
        const int iy = tmp_shifts[src * 3 + 1];
        const int iz = tmp_shifts[src * 3 + 2];
        const double sx = (double)ix;
        const double sy = (double)iy;
        const double sz = (double)iz;
        const double scx = sx * cell.c[0] + sy * cell.c[3] + sz * cell.c[6];
        const double scy = sx * cell.c[1] + sy * cell.c[4] + sz * cell.c[7];
        const double scz = sx * cell.c[2] + sy * cell.c[5] + sz * cell.c[8];
        shift_cart[e * 3 + 0] = scx;
        shift_cart[e * 3 + 1] = scy;
        shift_cart[e * 3 + 2] = scz;
        if (cell_codes) {
            const bool ok = (ix >= -127 && ix <= 127 && iy >= -127 && iy <= 127 && iz >= -127 && iz <= 127);
            cell_codes[e] = ok ? make_char4((signed char)ix, (signed char)iy, (signed char)iz, 0)
                               : make_char4(0, 0, 0, 1);
        }
        if (ref_vec_snd && pos64) {
            const double vx = (rx - pos64[snd * 3 + 0]) + scx;
            const double vy = (ry - pos64[snd * 3 + 1]) + scy;
            const double vz = (rz - pos64[snd * 3 + 2]) + scz;
            ref_vec_snd[e] = make_float4((float)vx, (float)vy, (float)vz, __int_as_float(snd));
        }
        if (t > 0 && species[snd] < species[tmp_snd[(int)(unsigned int)sk[t - 1]]]) *order_err = 1;
    }
}
__global__ void sort_gather_rows_kernel(
    CellMat64 cell, const int* __restrict__ row_ptr, const uint32_t* __restrict__ sort_keys,
    const int* __restrict__ tmp_snd, const int* __restrict__ tmp_shifts, const int* __restrict__ species,
    const double* __restrict__ pos64,
    int* __restrict__ senders, double* __restrict__ shift_cart, char4* __restrict__ cell_codes,
    float4* __restrict__ ref_vec_snd,
    int* __restrict__ order_err, const int* __restrict__ go  // as fill_neighbors_kernel
) {
    if (go && !*go) return;
    sort_gather_row<false>(cell, row_ptr, sort_keys, tmp_snd, tmp_shifts, species, pos64, senders, shift_cart,
                           cell_codes, ref_vec_snd, order_err, nullptr);
}
__global__ void sort_gather_rows_global_kernel(
    CellMat64 cell, const int* __restrict__ row_ptr, const uint32_t* __restrict__ sort_keys,
    const int* __restrict__ tmp_snd, const int* __restrict__ tmp_shifts, const int* __restrict__ species,
    const double* __restrict__ pos64,
    int* __restrict__ senders, double* __restrict__ shift_cart, char4* __restrict__ cell_codes,
    float4* __restrict__ ref_vec_snd,
    int* __restrict__ order_err, unsigned long long* __restrict__ scratch
) {
    sort_gather_row<true>(cell, row_ptr, sort_keys, tmp_snd, tmp_shifts, species, pos64, senders, shift_cart,
                          cell_codes, ref_vec_snd, order_err, scratch);
}

// Zero-FP64 in-place active-edge compaction for fixed-cell arch=ilmlip MD steps:
// Reads 1x LDG.128 ref_vec_snd[e] = (ref_vx, ref_vy, ref_vz, int_as_float(snd)) computed in exact FP64 at rebuild
// plus L2-resident delta_f32[i] = (float3)(pos64[i] - ref_pos64[i]) (|delta| < half_skin -> ~1.5e-8 A accuracy),
// eliminates ALL FP64 instructions, skips sqrtf on inactive edges, and compacts directly into [row_ptr[i], row_end[i]).
// Single-cutoff specialization (0 B static SMEM -> 100% occupancy on STO, Salt, Water r=5.8/5.8!)
template <bool PACK_VS>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    (void)r_max2;
    (void)act_row_end2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) act_row_end[i] = eb;
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    const float r_max_sq = r_max * r_max;
    int out_cursor = eb;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        if (e < ee) {
            const float4 rv = __ldcs(ref_vec_snd + e);
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act = (r2 < r_max_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        if (act) {
            const int dst = out_cursor + __popc(mask & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_cursor += __popc(mask);
    }
    if (lane == 0) act_row_end[i] = out_cursor;
}

// Dual-cutoff single-pass SMEM-buffered partitioning:
// Inner edges (r < r_max2) stream directly to [eb, out_lo).
// Outer edges (r_max2 <= r < r_max) buffer in per-warp SoA SMEM (96 slots, 6.0 KB/block when PACK_VS=true!),
// overflowing to [out_hi, ee) only if an atom has >96 outer-shell neighbors.
template <bool PACK_VS>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_dual_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) {
            act_row_end[i] = eb;
            if (act_row_end2) act_row_end2[i] = eb;
        }
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    const float r_max_sq = r_max * r_max;
    constexpr int kSmemOuter = 96;
    __shared__ int   s_out_s[PACK_VS ? 1 : 4][PACK_VS ? 1 : kSmemOuter];
    __shared__ float s_out_x[4][kSmemOuter];
    __shared__ float s_out_y[4][kSmemOuter];
    __shared__ float s_out_z[4][kSmemOuter];
    __shared__ float s_out_r[4][kSmemOuter];
    const int wid = threadIdx.x >> 5;
    const float r_max2_sq = r_max2 * r_max2;
    int out_lo = eb;
    int out_hi = ee;
    int n_smem = 0;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act_in = false, act_out = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        if (e < ee) {
            const float4 rv = __ldcs(ref_vec_snd + e);
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act_in = (r2 < r_max2_sq);
            act_out = (!act_in && r2 < r_max_sq);
        }
        const unsigned mask_in = __ballot_sync(0xffffffffu, act_in);
        if (act_in) {
            const int dst = out_lo + __popc(mask_in & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_lo += __popc(mask_in);

        const unsigned mask_out = __ballot_sync(0xffffffffu, act_out);
        const int cnt_out = __popc(mask_out);
        if (cnt_out > 0) {
            const int rnk = __popc(mask_out & ((1u << lane) - 1u));
            if (n_smem + cnt_out <= kSmemOuter) {
                if (act_out) {
                    const int idx = n_smem + rnk;
                    s_out_x[wid][idx] = fx;
                    s_out_y[wid][idx] = fy;
                    s_out_z[wid][idx] = fz;
                    if constexpr (PACK_VS) {
                        s_out_r[wid][idx] = __int_as_float(s);
                    } else {
                        s_out_s[wid][idx] = s;
                        s_out_r[wid][idx] = sqrtf(r2);
                    }
                }
                n_smem += cnt_out;
            } else {
                out_hi -= cnt_out;
                if (act_out) {
                    const int dst = out_hi + rnk;
                    if constexpr (PACK_VS) {
                        act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
                    } else {
                        act_senders[dst] = s;
                        act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
                    }
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < n_smem; k += 32) {
        const int dst = out_lo + k;
        if constexpr (!PACK_VS) act_senders[dst] = s_out_s[wid][k];
        act_vec_len[dst] = make_float4(s_out_x[wid][k], s_out_y[wid][k], s_out_z[wid][k], s_out_r[wid][k]);
    }
    const int n_ovf = ee - out_hi;
    if (n_ovf > 0) {
        const int ovf_dst = out_lo + n_smem;
        if (ovf_dst < out_hi) {
            for (int k = 0; k < n_ovf; k += 32) {
                int s_tmp = 0;
                float4 vl_tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) s_tmp = act_senders[out_hi + k + lane];
                    vl_tmp = act_vec_len[out_hi + k + lane];
                }
                __syncwarp();
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) act_senders[ovf_dst + k + lane] = s_tmp;
                    act_vec_len[ovf_dst + k + lane] = vl_tmp;
                }
                __syncwarp();
            }
        }
    }
    if (lane == 0) {
        act_row_end2[i] = out_lo;
        act_row_end[i] = out_lo + n_smem + n_ovf;
    }
}

void launch_compact_active_ilmlip_f32(
    cudaStream_t st, int warpGridN, bool dual, bool pack_vs,
    int N, float r_max, float r_max2,
    const int* row_ptr, const float4* ref_vec_snd, const float4* delta_f32,
    int* act_senders, float4* act_vec_len, int* act_row_end, int* act_row_end2,
    const int* skip_if_nz
) {
    if (dual) {
        if (pack_vs) {
            compact_active_ilmlip_f32_dual_kernel<true><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                nullptr, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
        } else {
            compact_active_ilmlip_f32_dual_kernel<false><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
        }
    } else {
        if (pack_vs) {
            compact_active_ilmlip_f32_kernel<true><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                nullptr, act_vec_len, act_row_end, nullptr, skip_if_nz);
        } else {
            compact_active_ilmlip_f32_kernel<false><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                act_senders, act_vec_len, act_row_end, nullptr, skip_if_nz);
        }
    }
}

// p22 (LOUP_COMPACT_L2=1|2): copies of the two f32 compactions above whose reference-vector loads carry an L2
// cache policy instead of the streaming (evict-first) load, so that a list which fits in L2 is read from L2 in the
// next step instead of from DRAM. Mode 1: no L1 allocation, L2 evict-normal; mode 2: no L1 allocation, L2
// evict-last (createpolicy.fractional, fraction 1.0). The arithmetic and the output order are those of the kernels
// above: the active lists are bit-identical. Older GPUs than cc 8.0 get the streaming load.
template <int LM>
__device__ __forceinline__ unsigned long long p22_policy() {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)LM;  // p22b: mode 2 makes its policy inside the load
#endif
    return pol;
}

template <int LM>
__device__ __forceinline__ float4 p22_ld_rv(const float4* __restrict__ p, unsigned long long pol) {
    (void)pol;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    if constexpr (LM == 1) {
        asm("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    } else {
        // the policy is made next to the load (a PTX-local register): held across the loop as an operand it
        // cost the sm_80 dual kernel 8 general registers and a spill
        asm("{\n\t.reg .b64 p22pol;\n\t"
            "createpolicy.fractional.L2::evict_last.b64 p22pol, 1.0;\n\t"
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], p22pol;\n\t}"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    }
    return v;
#else
    return __ldcs(p);
#endif
}

template <bool PACK_VS, int LM>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_l2_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    (void)r_max2;
    (void)act_row_end2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    const unsigned long long l2pol = p22_policy<LM>();
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) act_row_end[i] = eb;
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    const float r_max_sq = r_max * r_max;
    int out_cursor = eb;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        if (e < ee) {
            const float4 rv = p22_ld_rv<LM>(ref_vec_snd + e, l2pol);
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act = (r2 < r_max_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        if (act) {
            const int dst = out_cursor + __popc(mask & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_cursor += __popc(mask);
    }
    if (lane == 0) act_row_end[i] = out_cursor;
}

// Dual-cutoff single-pass SMEM-buffered partitioning:
// Inner edges (r < r_max2) stream directly to [eb, out_lo).
// Outer edges (r_max2 <= r < r_max) buffer in per-warp SoA SMEM (96 slots, 6.0 KB/block when PACK_VS=true!),
// overflowing to [out_hi, ee) only if an atom has >96 outer-shell neighbors.
template <bool PACK_VS, int LM>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_dual_l2_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    const unsigned long long l2pol = p22_policy<LM>();
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) {
            act_row_end[i] = eb;
            if (act_row_end2) act_row_end2[i] = eb;
        }
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    const float r_max_sq = r_max * r_max;
    constexpr int kSmemOuter = 96;
    __shared__ int   s_out_s[PACK_VS ? 1 : 4][PACK_VS ? 1 : kSmemOuter];
    __shared__ float s_out_x[4][kSmemOuter];
    __shared__ float s_out_y[4][kSmemOuter];
    __shared__ float s_out_z[4][kSmemOuter];
    __shared__ float s_out_r[4][kSmemOuter];
    const int wid = threadIdx.x >> 5;
    const float r_max2_sq = r_max2 * r_max2;
    int out_lo = eb;
    int out_hi = ee;
    int n_smem = 0;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act_in = false, act_out = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        if (e < ee) {
            const float4 rv = p22_ld_rv<LM>(ref_vec_snd + e, l2pol);
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act_in = (r2 < r_max2_sq);
            act_out = (!act_in && r2 < r_max_sq);
        }
        const unsigned mask_in = __ballot_sync(0xffffffffu, act_in);
        if (act_in) {
            const int dst = out_lo + __popc(mask_in & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_lo += __popc(mask_in);

        const unsigned mask_out = __ballot_sync(0xffffffffu, act_out);
        const int cnt_out = __popc(mask_out);
        if (cnt_out > 0) {
            const int rnk = __popc(mask_out & ((1u << lane) - 1u));
            if (n_smem + cnt_out <= kSmemOuter) {
                if (act_out) {
                    const int idx = n_smem + rnk;
                    s_out_x[wid][idx] = fx;
                    s_out_y[wid][idx] = fy;
                    s_out_z[wid][idx] = fz;
                    if constexpr (PACK_VS) {
                        s_out_r[wid][idx] = __int_as_float(s);
                    } else {
                        s_out_s[wid][idx] = s;
                        s_out_r[wid][idx] = sqrtf(r2);
                    }
                }
                n_smem += cnt_out;
            } else {
                out_hi -= cnt_out;
                if (act_out) {
                    const int dst = out_hi + rnk;
                    if constexpr (PACK_VS) {
                        act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
                    } else {
                        act_senders[dst] = s;
                        act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
                    }
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < n_smem; k += 32) {
        const int dst = out_lo + k;
        if constexpr (!PACK_VS) act_senders[dst] = s_out_s[wid][k];
        act_vec_len[dst] = make_float4(s_out_x[wid][k], s_out_y[wid][k], s_out_z[wid][k], s_out_r[wid][k]);
    }
    const int n_ovf = ee - out_hi;
    if (n_ovf > 0) {
        const int ovf_dst = out_lo + n_smem;
        if (ovf_dst < out_hi) {
            for (int k = 0; k < n_ovf; k += 32) {
                int s_tmp = 0;
                float4 vl_tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) s_tmp = act_senders[out_hi + k + lane];
                    vl_tmp = act_vec_len[out_hi + k + lane];
                }
                __syncwarp();
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) act_senders[ovf_dst + k + lane] = s_tmp;
                    act_vec_len[ovf_dst + k + lane] = vl_tmp;
                }
                __syncwarp();
            }
        }
    }
    if (lane == 0) {
        act_row_end2[i] = out_lo;
        act_row_end[i] = out_lo + n_smem + n_ovf;
    }
}


// mode 1 or 2: the p22 kernels above; any other mode runs the current kernels.
void launch_compact_active_ilmlip_f32_l2(
    cudaStream_t st, int l2_mode, int warpGridN, bool dual, bool pack_vs,
    int N, float r_max, float r_max2,
    const int* row_ptr, const float4* ref_vec_snd, const float4* delta_f32,
    int* act_senders, float4* act_vec_len, int* act_row_end, int* act_row_end2,
    const int* skip_if_nz
) {
    auto go = [&](auto lm_tag) {
        constexpr int LM = decltype(lm_tag)::value;
        if (dual) {
            if (pack_vs) {
                compact_active_ilmlip_f32_dual_l2_kernel<true, LM><<<warpGridN, 128, 0, st>>>(
                    N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                    nullptr, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
            } else {
                compact_active_ilmlip_f32_dual_l2_kernel<false, LM><<<warpGridN, 128, 0, st>>>(
                    N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                    act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
            }
        } else {
            if (pack_vs) {
                compact_active_ilmlip_f32_l2_kernel<true, LM><<<warpGridN, 128, 0, st>>>(
                    N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                    nullptr, act_vec_len, act_row_end, nullptr, skip_if_nz);
            } else {
                compact_active_ilmlip_f32_l2_kernel<false, LM><<<warpGridN, 128, 0, st>>>(
                    N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                    act_senders, act_vec_len, act_row_end, nullptr, skip_if_nz);
            }
        }
    };
    if (l2_mode == 1) {
        go(std::integral_constant<int, 1>{});
    } else if (l2_mode == 2) {
        go(std::integral_constant<int, 2>{});
    } else {
        launch_compact_active_ilmlip_f32(st, warpGridN, dual, pack_vs, N, r_max, r_max2, row_ptr, ref_vec_snd,
                                         delta_f32, act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
    }
}

// p13 (LOUP_COMPACT_PF=1|2): the f32 compactions above with the next chunk's reference vectors in flight while the
// current chunk is tested. Same arithmetic, same output order: the active lists are bit-identical. CS: streaming
// (evict-first) loads of ref_vec_snd as above (mode 1), else cached loads (mode 2).
template <bool CS>
__device__ __forceinline__ float4 p13_ld_rv(const float4* __restrict__ p) {
    if constexpr (CS) return __ldcs(p);
    else return __ldg(p);
}

template <bool PACK_VS, bool CS>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_pf_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    (void)r_max2;
    (void)act_row_end2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) act_row_end[i] = eb;
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    const float r_max_sq = r_max * r_max;
    int out_cursor = eb;
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (eb + lane < ee) rv = p13_ld_rv<CS>(ref_vec_snd + eb + lane);
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        float4 rv_next = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (e + 32 < ee) rv_next = p13_ld_rv<CS>(ref_vec_snd + e + 32);
        bool act = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        if (e < ee) {
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act = (r2 < r_max_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        if (act) {
            const int dst = out_cursor + __popc(mask & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_cursor += __popc(mask);
        rv = rv_next;
    }
    if (lane == 0) act_row_end[i] = out_cursor;
}

template <bool PACK_VS, bool CS>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_dual_pf_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) {
            act_row_end[i] = eb;
            if (act_row_end2) act_row_end2[i] = eb;
        }
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    const float r_max_sq = r_max * r_max;
    constexpr int kSmemOuter = 96;
    __shared__ int   s_out_s[PACK_VS ? 1 : 4][PACK_VS ? 1 : kSmemOuter];
    __shared__ float s_out_x[4][kSmemOuter];
    __shared__ float s_out_y[4][kSmemOuter];
    __shared__ float s_out_z[4][kSmemOuter];
    __shared__ float s_out_r[4][kSmemOuter];
    const int wid = threadIdx.x >> 5;
    const float r_max2_sq = r_max2 * r_max2;
    int out_lo = eb;
    int out_hi = ee;
    int n_smem = 0;
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (eb + lane < ee) rv = p13_ld_rv<CS>(ref_vec_snd + eb + lane);
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        float4 rv_next = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (e + 32 < ee) rv_next = p13_ld_rv<CS>(ref_vec_snd + e + 32);
        bool act_in = false, act_out = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        if (e < ee) {
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act_in = (r2 < r_max2_sq);
            act_out = (!act_in && r2 < r_max_sq);
        }
        const unsigned mask_in = __ballot_sync(0xffffffffu, act_in);
        if (act_in) {
            const int dst = out_lo + __popc(mask_in & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_lo += __popc(mask_in);

        const unsigned mask_out = __ballot_sync(0xffffffffu, act_out);
        const int cnt_out = __popc(mask_out);
        if (cnt_out > 0) {
            const int rnk = __popc(mask_out & ((1u << lane) - 1u));
            if (n_smem + cnt_out <= kSmemOuter) {
                if (act_out) {
                    const int idx = n_smem + rnk;
                    s_out_x[wid][idx] = fx;
                    s_out_y[wid][idx] = fy;
                    s_out_z[wid][idx] = fz;
                    if constexpr (PACK_VS) {
                        s_out_r[wid][idx] = __int_as_float(s);
                    } else {
                        s_out_s[wid][idx] = s;
                        s_out_r[wid][idx] = sqrtf(r2);
                    }
                }
                n_smem += cnt_out;
            } else {
                out_hi -= cnt_out;
                if (act_out) {
                    const int dst = out_hi + rnk;
                    if constexpr (PACK_VS) {
                        act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
                    } else {
                        act_senders[dst] = s;
                        act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
                    }
                }
            }
        }
        rv = rv_next;
    }
    __syncwarp();
    for (int k = lane; k < n_smem; k += 32) {
        const int dst = out_lo + k;
        if constexpr (!PACK_VS) act_senders[dst] = s_out_s[wid][k];
        act_vec_len[dst] = make_float4(s_out_x[wid][k], s_out_y[wid][k], s_out_z[wid][k], s_out_r[wid][k]);
    }
    const int n_ovf = ee - out_hi;
    if (n_ovf > 0) {
        const int ovf_dst = out_lo + n_smem;
        if (ovf_dst < out_hi) {
            for (int k = 0; k < n_ovf; k += 32) {
                int s_tmp = 0;
                float4 vl_tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) s_tmp = act_senders[out_hi + k + lane];
                    vl_tmp = act_vec_len[out_hi + k + lane];
                }
                __syncwarp();
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) act_senders[ovf_dst + k + lane] = s_tmp;
                    act_vec_len[ovf_dst + k + lane] = vl_tmp;
                }
                __syncwarp();
            }
        }
    }
    if (lane == 0) {
        act_row_end2[i] = out_lo;
        act_row_end[i] = out_lo + n_smem + n_ovf;
    }
}

// p33 (LOUP_COMPACT_PF=3): the f32 compactions above with the next 32-edge chunk's reference vectors copied into
// shared memory by cp.async (16 B per lane, L1 bypassed, L2 normal) while the current chunk's displacement gathers and
// cutoff tests run. p13's register prefetch cost the dual packed kernel 8 registers and 8 B of stack on sm_80; here
// the chunk in flight holds no registers: one 512-byte slot per warp, refilled by each lane after its own read of
// the slot has returned (the gather's address depends on it). Same arithmetic, same output order: bit-identical.
__device__ __forceinline__ void p33_cp16(float4* dst, const float4* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(src) : "memory");
#else
    *dst = *src;
#endif
}
__device__ __forceinline__ void p33_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void p33_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <bool PACK_VS>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_cpa_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    (void)r_max2;
    (void)act_row_end2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) act_row_end[i] = eb;
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    __shared__ __align__(16) float4 s_rv[4][32];
    float4* const slot = &s_rv[threadIdx.x >> 5][lane];
    if (eb + lane < ee) p33_cp16(slot, ref_vec_snd + eb + lane);
    p33_commit();
    const float r_max_sq = r_max * r_max;
    int out_cursor = eb;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        p33_wait_all();
        if (e < ee) {
            const float4 rv = *slot;
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            if (e + 32 < ee) p33_cp16(slot, ref_vec_snd + e + 32);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act = (r2 < r_max_sq);
        }
        p33_commit();
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        if (act) {
            const int dst = out_cursor + __popc(mask & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_cursor += __popc(mask);
    }
    if (lane == 0) act_row_end[i] = out_cursor;
}

template <bool PACK_VS>
__global__ __launch_bounds__(128) void compact_active_ilmlip_f32_dual_cpa_kernel(
    int N, float r_max, float r_max2,
    const int* __restrict__ row_ptr,
    const float4* __restrict__ ref_vec_snd,
    const float4* __restrict__ delta_f32,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2,
    const int* __restrict__ skip_if_nz
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    if (skip_if_nz && *skip_if_nz) {
        if (lane == 0) {
            act_row_end[i] = eb;
            if (act_row_end2) act_row_end2[i] = eb;
        }
        return;
    }
    const int ee = row_ptr[i + 1];
    const float4 di = __ldg(delta_f32 + i);
    __shared__ __align__(16) float4 s_rv[4][32];
    float4* const slot = &s_rv[threadIdx.x >> 5][lane];
    if (eb + lane < ee) p33_cp16(slot, ref_vec_snd + eb + lane);
    p33_commit();
    const float r_max_sq = r_max * r_max;
    constexpr int kSmemOuter = 96;
    __shared__ int   s_out_s[PACK_VS ? 1 : 4][PACK_VS ? 1 : kSmemOuter];
    __shared__ float s_out_x[4][kSmemOuter];
    __shared__ float s_out_y[4][kSmemOuter];
    __shared__ float s_out_z[4][kSmemOuter];
    __shared__ float s_out_r[4][kSmemOuter];
    const int wid = threadIdx.x >> 5;
    const float r_max2_sq = r_max2 * r_max2;
    int out_lo = eb;
    int out_hi = ee;
    int n_smem = 0;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act_in = false, act_out = false;
        int s = 0;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, r2 = 0.0f;
        p33_wait_all();
        if (e < ee) {
            const float4 rv = *slot;
            s = __float_as_int(rv.w);
            const float4 ds = __ldg(delta_f32 + s);
            if (e + 32 < ee) p33_cp16(slot, ref_vec_snd + e + 32);
            fx = rv.x + (di.x - ds.x);
            fy = rv.y + (di.y - ds.y);
            fz = rv.z + (di.z - ds.z);
            r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            act_in = (r2 < r_max2_sq);
            act_out = (!act_in && r2 < r_max_sq);
        }
        p33_commit();
        const unsigned mask_in = __ballot_sync(0xffffffffu, act_in);
        if (act_in) {
            const int dst = out_lo + __popc(mask_in & ((1u << lane) - 1u));
            if constexpr (PACK_VS) {
                act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
            } else {
                act_senders[dst] = s;
                act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
            }
        }
        out_lo += __popc(mask_in);

        const unsigned mask_out = __ballot_sync(0xffffffffu, act_out);
        const int cnt_out = __popc(mask_out);
        if (cnt_out > 0) {
            const int rnk = __popc(mask_out & ((1u << lane) - 1u));
            if (n_smem + cnt_out <= kSmemOuter) {
                if (act_out) {
                    const int idx = n_smem + rnk;
                    s_out_x[wid][idx] = fx;
                    s_out_y[wid][idx] = fy;
                    s_out_z[wid][idx] = fz;
                    if constexpr (PACK_VS) {
                        s_out_r[wid][idx] = __int_as_float(s);
                    } else {
                        s_out_s[wid][idx] = s;
                        s_out_r[wid][idx] = sqrtf(r2);
                    }
                }
                n_smem += cnt_out;
            } else {
                out_hi -= cnt_out;
                if (act_out) {
                    const int dst = out_hi + rnk;
                    if constexpr (PACK_VS) {
                        act_vec_len[dst] = make_float4(fx, fy, fz, __int_as_float(s));
                    } else {
                        act_senders[dst] = s;
                        act_vec_len[dst] = make_float4(fx, fy, fz, sqrtf(r2));
                    }
                }
            }
        }
    }
    __syncwarp();
    for (int k = lane; k < n_smem; k += 32) {
        const int dst = out_lo + k;
        if constexpr (!PACK_VS) act_senders[dst] = s_out_s[wid][k];
        act_vec_len[dst] = make_float4(s_out_x[wid][k], s_out_y[wid][k], s_out_z[wid][k], s_out_r[wid][k]);
    }
    const int n_ovf = ee - out_hi;
    if (n_ovf > 0) {
        const int ovf_dst = out_lo + n_smem;
        if (ovf_dst < out_hi) {
            for (int k = 0; k < n_ovf; k += 32) {
                int s_tmp = 0;
                float4 vl_tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) s_tmp = act_senders[out_hi + k + lane];
                    vl_tmp = act_vec_len[out_hi + k + lane];
                }
                __syncwarp();
                if (k + lane < n_ovf) {
                    if constexpr (!PACK_VS) act_senders[ovf_dst + k + lane] = s_tmp;
                    act_vec_len[ovf_dst + k + lane] = vl_tmp;
                }
                __syncwarp();
            }
        }
    }
    if (lane == 0) {
        act_row_end2[i] = out_lo;
        act_row_end[i] = out_lo + n_smem + n_ovf;
    }
}

static void p33_launch(
    cudaStream_t st, int warpGridN, bool dual, bool pack_vs,
    int N, float r_max, float r_max2,
    const int* row_ptr, const float4* ref_vec_snd, const float4* delta_f32,
    int* act_senders, float4* act_vec_len, int* act_row_end, int* act_row_end2,
    const int* skip_if_nz
) {
    if (dual) {
        if (pack_vs) {
            compact_active_ilmlip_f32_dual_cpa_kernel<true><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                nullptr, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
        } else {
            compact_active_ilmlip_f32_dual_cpa_kernel<false><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
        }
    } else {
        if (pack_vs) {
            compact_active_ilmlip_f32_cpa_kernel<true><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                nullptr, act_vec_len, act_row_end, nullptr, skip_if_nz);
        } else {
            compact_active_ilmlip_f32_cpa_kernel<false><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                act_senders, act_vec_len, act_row_end, nullptr, skip_if_nz);
        }
    }
}

template <bool CS>
static void p13_launch(
    cudaStream_t st, int warpGridN, bool dual, bool pack_vs,
    int N, float r_max, float r_max2,
    const int* row_ptr, const float4* ref_vec_snd, const float4* delta_f32,
    int* act_senders, float4* act_vec_len, int* act_row_end, int* act_row_end2,
    const int* skip_if_nz
) {
    if (dual) {
        if (pack_vs) {
            compact_active_ilmlip_f32_dual_pf_kernel<true, CS><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                nullptr, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
        } else {
            compact_active_ilmlip_f32_dual_pf_kernel<false, CS><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
        }
    } else {
        if (pack_vs) {
            compact_active_ilmlip_f32_pf_kernel<true, CS><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                nullptr, act_vec_len, act_row_end, nullptr, skip_if_nz);
        } else {
            compact_active_ilmlip_f32_pf_kernel<false, CS><<<warpGridN, 128, 0, st>>>(
                N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                act_senders, act_vec_len, act_row_end, nullptr, skip_if_nz);
        }
    }
}

// mode 1: streaming loads of ref_vec_snd, mode 2: cached loads, mode 3: p33's cp.async prefetch into shared
// memory; any other mode runs the current kernels.
void launch_compact_active_ilmlip_f32_pf(
    cudaStream_t st, int mode, int warpGridN, bool dual, bool pack_vs,
    int N, float r_max, float r_max2,
    const int* row_ptr, const float4* ref_vec_snd, const float4* delta_f32,
    int* act_senders, float4* act_vec_len, int* act_row_end, int* act_row_end2,
    const int* skip_if_nz
) {
    if (mode == 1) {
        p13_launch<true>(st, warpGridN, dual, pack_vs, N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                         act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
    } else if (mode == 2) {
        p13_launch<false>(st, warpGridN, dual, pack_vs, N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                          act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
    } else if (mode == 3) {
        p33_launch(st, warpGridN, dual, pack_vs, N, r_max, r_max2, row_ptr, ref_vec_snd, delta_f32,
                   act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
    } else {
        launch_compact_active_ilmlip_f32(st, warpGridN, dual, pack_vs, N, r_max, r_max2, row_ptr, ref_vec_snd,
                                         delta_f32, act_senders, act_vec_len, act_row_end, act_row_end2, skip_if_nz);
    }
}

// Single-kernel in-place active-edge compaction for arch=ilmlip:
// - Reads 4 B/edge char4 cell_codes (6x less DRAM than 24 B/edge FP64 shift_cart), with bit-exact FP64 shift
//   computation (skipping shift math completely when code == (0,0,0) and falling back to shift_cart on |shift|>127).
// - Ballot-compacts active edges (r < r_max) of receiver row i directly into [row_ptr[i], row_ptr[i] + count) of
//   act_senders & act_vec_len, storing act_row_end[i] = row_ptr[i] + count.
// - Eliminates tmp_vec_len, cub::DeviceScan (2 launches), scatter_active_edges, and act_receivers/act_slab/act_t_sx.
__global__ void compact_active_ilmlip_kernel(
    int N, float r_max, float r_max2, CellMat64 cell, const CellDev* __restrict__ celldev,
    const double* __restrict__ pos64,
    const int* __restrict__ row_ptr,
    const int* __restrict__ senders,
    const char4* __restrict__ cell_codes,
    const double* __restrict__ shift_cart,
    int* __restrict__ act_senders,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_row_end,
    int* __restrict__ act_row_end2
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const double* cc = celldev ? celldev->h : cell.c;
    const double c0 = cc[0], c1 = cc[1], c2 = cc[2];
    const double c3 = cc[3], c4 = cc[4], c5 = cc[5];
    const double c6 = cc[6], c7 = cc[7], c8 = cc[8];
    const bool ortho = (c1 == 0.0 && c2 == 0.0 && c3 == 0.0 && c5 == 0.0 && c6 == 0.0 && c7 == 0.0);
    const int eb = row_ptr[i];
    const int ee = row_ptr[i + 1];
    const double rx = pos64[i * 3 + 0];
    const double ry = pos64[i * 3 + 1];
    const double rz = pos64[i * 3 + 2];
    const bool dual = (act_row_end2 != nullptr && r_max2 < r_max);
    int out_lo = eb;
    int out_hi = ee;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act_in = false, act_out = false;
        int s = 0;
        float4 vl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (e < ee) {
            s = __ldg(senders + e);
            double vx = rx - pos64[s * 3 + 0];
            double vy = ry - pos64[s * 3 + 1];
            double vz = rz - pos64[s * 3 + 2];
            const uint32_t code_u32 = __ldg(reinterpret_cast<const uint32_t*>(cell_codes + e));
            if (code_u32 != 0u) {
                const char4 cd = *reinterpret_cast<const char4*>(&code_u32);
                if (__builtin_expect(cd.w == 0, 1)) {
                    const double sx = (double)cd.x;
                    const double sy = (double)cd.y;
                    const double sz = (double)cd.z;
                    if (ortho) {
                        vx += sx * c0;
                        vy += sy * c4;
                        vz += sz * c8;
                    } else {
                        vx += sx * c0 + sy * c3 + sz * c6;
                        vy += sx * c1 + sy * c4 + sz * c7;
                        vz += sx * c2 + sy * c5 + sz * c8;
                    }
                } else {
                    vx += shift_cart[e * 3 + 0];
                    vy += shift_cart[e * 3 + 1];
                    vz += shift_cart[e * 3 + 2];
                }
            }
            const float fx = (float)vx, fy = (float)vy, fz = (float)vz;
            const float r2 = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
            if (act_senders) {
                const float len = sqrtf(r2);
                vl = make_float4(fx, fy, fz, len);
                if (!dual) {
                    act_in = (len < r_max);
                } else {
                    act_in = (len < r_max2);
                    act_out = (!act_in && len < r_max);
                }
            } else {
                vl = make_float4(fx, fy, fz, __int_as_float(s));
                if (!dual) {
                    act_in = (r2 < r_max * r_max);
                } else {
                    act_in = (r2 < r_max2 * r_max2);
                    act_out = (!act_in && r2 < r_max * r_max);
                }
            }
        }
        const unsigned mask_in = __ballot_sync(0xffffffffu, act_in);
        if (act_in) {
            const int dst = out_lo + __popc(mask_in & ((1u << lane) - 1u));
            if (act_senders) act_senders[dst] = s;
            act_vec_len[dst] = vl;
        }
        out_lo += __popc(mask_in);
        if (dual) {
            const unsigned mask_out = __ballot_sync(0xffffffffu, act_out);
            const int cnt_out = __popc(mask_out);
            out_hi -= cnt_out;
            if (act_out) {
                const int dst = out_hi + __popc(mask_out & ((1u << lane) - 1u));
                if (act_senders) act_senders[dst] = s;
                act_vec_len[dst] = vl;
            }
        }
    }
    if (!dual) {
        if (lane == 0) act_row_end[i] = out_lo;
        return;
    }
    const int n_outer = ee - out_hi;
    if (out_lo < out_hi && n_outer > 0) {
        for (int k = 0; k < n_outer; k += 32) {
            int s_tmp = 0;
            float4 vl_tmp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k + lane < n_outer) {
                if (act_senders) s_tmp = act_senders[out_hi + k + lane];
                vl_tmp = act_vec_len[out_hi + k + lane];
            }
            __syncwarp();
            if (k + lane < n_outer) {
                if (act_senders) act_senders[out_lo + k + lane] = s_tmp;
                act_vec_len[out_lo + k + lane] = vl_tmp;
            }
            __syncwarp();
        }
    }
    if (lane == 0) {
        act_row_end2[i] = out_lo;
        act_row_end[i] = out_lo + n_outer;
    }
}

__global__ void compute_and_count_active_kernel(
    int N, float r_max,
    const double* __restrict__ pos64,
    const int* __restrict__ row_ptr,
    const int* __restrict__ senders,
    const double* __restrict__ shift_cart,
    float4* __restrict__ tmp_vec_len,
    int* __restrict__ act_deg
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    if (i == 0 && lane == 0) act_deg[N] = 0;
    const int eb = row_ptr[i];
    const int ee = row_ptr[i + 1];
    const double rx = pos64[i * 3 + 0];
    const double ry = pos64[i * 3 + 1];
    const double rz = pos64[i * 3 + 2];
    int count = 0;
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act = false;
        if (e < ee) {
            const int s = senders[e];
            const double vx = (rx - pos64[s * 3 + 0]) + shift_cart[e * 3 + 0];
            const double vy = (ry - pos64[s * 3 + 1]) + shift_cart[e * 3 + 1];
            const double vz = (rz - pos64[s * 3 + 2]) + shift_cart[e * 3 + 2];
            const float fx = (float)vx, fy = (float)vy, fz = (float)vz;
            const float len = sqrtf(fx * fx + fy * fy + fz * fz);
            tmp_vec_len[e] = make_float4(fx, fy, fz, len);
            act = (len < r_max);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        count += __popc(mask);
    }
    if (lane == 0) act_deg[i] = count;
}

// Compacts the active edges (r < r_max) of each receiver row, in row order, with their spline locator. Row i holds the
// edges whose receiver is i, so neither the receiver nor the pair index is stored per candidate edge. The SH of an
// edge are not stored: its consumers compute them from act_vec_len where they stage the edge (edge_sh16).
__global__ void scatter_active_edges_kernel(
    int N, float r_max, SplineGrid grid, int S, int pair_sym,
    const int* __restrict__ species,
    const int* __restrict__ row_ptr,
    const int* __restrict__ act_row_ptr,
    const int* __restrict__ senders,
    const float4* __restrict__ tmp_vec_len,
    int* __restrict__ act_senders,
    int* __restrict__ act_receivers,
    float4* __restrict__ act_vec_len,
    int* __restrict__ act_slab,
    float2* __restrict__ act_t_sx
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid >> 5;
    const int lane = tid & 31;
    if (i >= N) return;
    const int eb = row_ptr[i];
    const int ee = row_ptr[i + 1];
    int out_cursor = act_row_ptr[i];
    const int sp_i = species[i];
    for (int base = eb; base < ee; base += 32) {
        const int e = base + lane;
        bool act = false;
        float4 vl = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (e < ee) {
            vl = __ldg(tmp_vec_len + e);
            act = (vl.w < r_max);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, act);
        if (act) {
            const int dst = out_cursor + __popc(mask & ((1u << lane) - 1u));
            const int snd = senders[e];
            const int p_slab = table_pair(pair_sym, species[snd], sp_i, S);
            act_senders[dst] = snd;
            act_receivers[dst] = i;
            act_vec_len[dst] = vl;
            // Fused spline locator (the PRELOC conv kernels' table slab and t)
            int iv;
            float t, sx_inv;
            locate_spline(grid, vl.w, iv, t, sx_inv);
            act_slab[dst] = p_slab * grid.total_intervals + iv;
            act_t_sx[dst] = make_float2(t, (vl.w >= grid.starts[0]) ? sx_inv : -sx_inv);
        }
        out_cursor += __popc(mask);
    }
}

// The list built at ref_pos64 holds every pair within r_max + skin then, so it stays complete while every atom has
// moved at most skin/2. Sets *need_rebuild when some atom has moved further (always at skin 0); every force pass of
// the MD loop follows its own check, and a rebuild clears the flag.
__global__ void check_skin_kernel(
    int N, double half_skin,
    const double* __restrict__ pos64,
    const double* __restrict__ ref_pos64,
    int* __restrict__ need_rebuild
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double dx = pos64[i * 3 + 0] - ref_pos64[i * 3 + 0];
    double dy = pos64[i * 3 + 1] - ref_pos64[i * 3 + 1];
    double dz = pos64[i * 3 + 2] - ref_pos64[i * 3 + 2];
    const double d2 = dx * dx + dy * dy + dz * dz;
    if (half_skin <= 0.0 || d2 > half_skin * half_skin) *need_rebuild = 1;
}

__global__ void check_skin_max_kernel(
    int N, double half_skin,
    const double* __restrict__ pos64,
    const double* __restrict__ ref_pos64,
    int* __restrict__ need_rebuild,
    unsigned int* __restrict__ max_ref_disp2,
    float4* __restrict__ delta_f32
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double d2 = 0.0;
    if (i < N) {
        double dx = pos64[i * 3 + 0] - ref_pos64[i * 3 + 0];
        double dy = pos64[i * 3 + 1] - ref_pos64[i * 3 + 1];
        double dz = pos64[i * 3 + 2] - ref_pos64[i * 3 + 2];
        if (delta_f32) delta_f32[i] = make_float4((float)dx, (float)dy, (float)dz, 0.0f);
        d2 = dx * dx + dy * dy + dz * dz;
        if (half_skin <= 0.0 || d2 > half_skin * half_skin) *need_rebuild = 1;
    }
    const unsigned int rbits = __float_as_uint((float)d2);
    const unsigned int rm = __reduce_max_sync(0xffffffffu, rbits);
    if ((threadIdx.x & 31) == 0 && rm != 0u) atomicMax(max_ref_disp2, rm);
}

void compute_cell_mat(const double* cell_row_major, CellMat64& out, double& out_vol, double heights[3]) {
    for (int i = 0; i < 9; ++i) out.c[i] = cell_row_major[i];
    const double* a = out.c;
    // Cofactors for transpose inverse
    double c00 = a[4] * a[8] - a[5] * a[7];
    double c01 = a[5] * a[6] - a[3] * a[8];
    double c02 = a[3] * a[7] - a[4] * a[6];
    double c10 = a[7] * a[2] - a[8] * a[1];
    double c11 = a[8] * a[0] - a[6] * a[2];
    double c12 = a[6] * a[1] - a[7] * a[0];
    double c20 = a[1] * a[5] - a[2] * a[4];
    double c21 = a[2] * a[3] - a[0] * a[5];
    double c22 = a[0] * a[4] - a[1] * a[3];
    double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
    out_vol = fabs(det);
    double inv_det = 1.0 / det;
    // out.inv = a^{-1} = cof^T / det
    out.inv[0] = c00 * inv_det; out.inv[1] = c10 * inv_det; out.inv[2] = c20 * inv_det;
    out.inv[3] = c01 * inv_det; out.inv[4] = c11 * inv_det; out.inv[5] = c21 * inv_det;
    out.inv[6] = c02 * inv_det; out.inv[7] = c12 * inv_det; out.inv[8] = c22 * inv_det;

    double area0 = sqrt(c00 * c00 + c01 * c01 + c02 * c02);
    double area1 = sqrt(c10 * c10 + c11 * c11 + c12 * c12);
    double area2 = sqrt(c20 * c20 + c21 * c21 + c22 * c22);
    heights[0] = out_vol / area0;
    heights[1] = out_vol / area1;
    heights[2] = out_vol / area2;
}

}  // namespace loup
