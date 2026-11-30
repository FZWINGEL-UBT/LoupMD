// p45: the ZBL forward / backward of one row as cold calls at the end of the FastLR-SK L1 node kernels (cc 8.0).
// Included inside a translation unit's anonymous namespace after warp_sum_d / half_warp_sum_d and
// ilmlip_zbl_math.cuh. SW lanes per row (16: the half warp in smask). The sums are those of ilmlip_zbl_fwd_kernel /
// ilmlip_zbl_bwd_kernel for that row; the backward's rows count on flag[1] and the last one clears the flag, as the
// backward kernel's last CTA does.

template <int SW>
__device__ __noinline__ void zbl_node_fwd_row(ZblFold z, int i, int lane, unsigned smask) {
    const int z_i = z.species[i];
    const int eb = z.row_ptr[i];
    const int ee = z.row_end[i];
    double acc = 0.0;
    for (int e = eb + lane; e < ee; e += SW) {
        const float4 vl = __ldg(z.vec_len + e);
        const int j = z.senders ? __ldg(z.senders + e) : __float_as_int(vl.w);
        const float r = z.senders ? fmaxf(vl.w, 1e-8f)
                                  : sqrtf(fmaxf(fmaf(vl.x, vl.x, fmaf(vl.y, vl.y, vl.z * vl.z)), 1e-16f));
        const int pair = z_i * z.S + __ldg(z.species + j);
        const double rs = __ldg(z.rs_pair + pair);
        if ((double)r < rs + 1e-3) {
            double rx, ry, rz, rd;
            zbl_exact_vec(i, j, vl, z.pos64, rx, ry, rz, rd);
            if (rd < rs) acc += eval_zbl_pair_val_d(rd, rs, __ldg(z.zz_pair + pair), __ldg(z.au_pair + pair));
        }
    }
    double tot;
    if constexpr (SW == 32) tot = warp_sum_d(acc);
    else tot = half_warp_sum_d(acc, smask);
    if (lane == 0) z.e_zbl[i] = tot;
}

template <int SW>
__device__ __noinline__ void zbl_node_bwd_row(ZblFold z, int i, int lane, unsigned smask) {
    const int z_i = z.species[i];
    const float wz_i = z.w_zbl[i];
    const int eb = z.row_ptr[i];
    const int ee = z.row_end[i];
    const bool stress = (z.virial != nullptr);
    double rfx = 0.0, rfy = 0.0, rfz = 0.0;
    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
    for (int e = eb + lane; e < ee; e += SW) {
        const float4 vl = __ldg(z.vec_len + e);
        const int j = z.senders ? __ldg(z.senders + e) : __float_as_int(vl.w);
        const float r = z.senders ? fmaxf(vl.w, 1e-8f)
                                  : sqrtf(fmaxf(fmaf(vl.x, vl.x, fmaf(vl.y, vl.y, vl.z * vl.z)), 1e-16f));
        const int pair = z_i * z.S + __ldg(z.species + j);
        const double rs = __ldg(z.rs_pair + pair);
        if ((double)r < rs + 1e-3) {
            double rx, ry, rz, rd;
            zbl_exact_vec(i, j, vl, z.pos64, rx, ry, rz, rd);
            if (rd < rs) {
                const double zbl_er =
                    (double)wz_i * eval_zbl_pair_deriv_d(rd, rs, __ldg(z.zz_pair + pair), __ldg(z.au_pair + pair));
                const double inv_rd = 1.0 / rd;
                const double fx = (rx * inv_rd) * zbl_er;
                const double fy = (ry * inv_rd) * zbl_er;
                const double fz = (rz * inv_rd) * zbl_er;
                rfx -= fx; rfy -= fy; rfz -= fz;
                atomicAdd(z.forces + (int64_t)j * 3 + 0, fx);
                atomicAdd(z.forces + (int64_t)j * 3 + 1, fy);
                atomicAdd(z.forces + (int64_t)j * 3 + 2, fz);
                if (stress) {
                    v0 += rx * fx;
                    v1 += 0.5 * (rx * fy + ry * fx);
                    v2 += 0.5 * (rx * fz + rz * fx);
                    v3 += ry * fy;
                    v4 += 0.5 * (ry * fz + rz * fy);
                    v5 += rz * fz;
                }
            }
        }
    }
    auto rsum = [&](double v) -> double {
        if constexpr (SW == 32) return warp_sum_d(v);
        else return half_warp_sum_d(v, smask);
    };
    rfx = rsum(rfx); rfy = rsum(rfy); rfz = rsum(rfz);
    if (stress) {
        v0 = rsum(v0); v1 = rsum(v1); v2 = rsum(v2);
        v3 = rsum(v3); v4 = rsum(v4); v5 = rsum(v5);
    }
    if (lane == 0) {
        if (rfx != 0.0 || rfy != 0.0 || rfz != 0.0) {
            atomicAdd(z.forces + (int64_t)i * 3 + 0, rfx);
            atomicAdd(z.forces + (int64_t)i * 3 + 1, rfy);
            atomicAdd(z.forces + (int64_t)i * 3 + 2, rfz);
        }
        if (stress) {
            if (v0 != 0.0) atomicAdd(z.virial + 0, v0);
            if (v1 != 0.0) atomicAdd(z.virial + 1, v1);
            if (v2 != 0.0) atomicAdd(z.virial + 2, v2);
            if (v3 != 0.0) atomicAdd(z.virial + 3, v3);
            if (v4 != 0.0) atomicAdd(z.virial + 4, v4);
            if (v5 != 0.0) atomicAdd(z.virial + 5, v5);
        }
        if (atomicAdd(z.flag + 1, 1) == z.n_rows - 1) {
            z.flag[1] = 0;
            __threadfence();
            z.flag[0] = 0;
        }
    }
}
