// The ZBL pair energy, its radial derivative and the exact (FP64 position) pair vector. Included inside a
// translation unit's anonymous namespace (ilmlip.cu; ilmlip_lrsk_fast.cu since p45).

__device__ __forceinline__ double eval_zbl_pair_val_d(double r, double rs, double zz, double au) {
    if (r >= rs) return 0.0;
    const double u = r / rs;
    const double u2 = u * u;
    const double u6 = u2 * u2 * u2;
    const double tau = 1.0 - 28.0 * u6 + 48.0 * u6 * u - 21.0 * u6 * u2;
    const double x = r / au;
    const double phi = 0.18175 * exp(-3.19980 * x) + 0.50986 * exp(-0.94229 * x) +
                       0.28022 * exp(-0.40290 * x) + 0.02817 * exp(-0.20162 * x);
    return 0.5 * (14.39964547842567 * zz / r) * phi * tau;
}

__device__ __forceinline__ double eval_zbl_pair_deriv_d(double r, double rs, double zz, double au) {
    if (r >= rs) return 0.0;
    const double inv_rs = 1.0 / rs;
    const double u = r * inv_rs;
    const double u2 = u * u;
    const double u5 = u2 * u2 * u;
    const double u6 = u5 * u;
    const double omu = 1.0 - u;
    const double tau = 1.0 - 28.0 * u6 + 48.0 * u6 * u - 21.0 * u6 * u2;
    const double dtau_dr = (-168.0 * u5 * omu * omu) * inv_rs;
    const double inv_au = 1.0 / au;
    const double x = r * inv_au;
    const double e0 = 0.18175 * exp(-3.19980 * x);
    const double e1 = 0.50986 * exp(-0.94229 * x);
    const double e2 = 0.28022 * exp(-0.40290 * x);
    const double e3 = 0.02817 * exp(-0.20162 * x);
    const double phi = e0 + e1 + e2 + e3;
    const double dphi_dr = -(3.19980 * e0 + 0.94229 * e1 + 0.40290 * e2 + 0.20162 * e3) * inv_au;
    const double inv_r = 1.0 / r;
    return 0.5 * (14.39964547842567 * zz * inv_r) * ((-phi * inv_r + dphi_dr) * tau + phi * dtau_dr);
}

__device__ __forceinline__ void zbl_exact_vec(
    int i, int j, float4 vl, const double* pos64,
    double& rx, double& ry, double& rz, double& rd) {
    rx = (double)vl.x; ry = (double)vl.y; rz = (double)vl.z;
    rd = fmax(sqrt(rx * rx + ry * ry + rz * rz), 1e-8);
    if (pos64) {
        const double px = pos64[(int64_t)i * 3 + 0] - pos64[(int64_t)j * 3 + 0];
        const double py = pos64[(int64_t)i * 3 + 1] - pos64[(int64_t)j * 3 + 1];
        const double pz = pos64[(int64_t)i * 3 + 2] - pos64[(int64_t)j * 3 + 2];
        if (fabs(px - rx) < 1e-3 && fabs(py - ry) < 1e-3 && fabs(pz - rz) < 1e-3) {
            rx = px; ry = py; rz = pz;
            rd = sqrt(rx * rx + ry * ry + rz * rz);
        }
    }
}
