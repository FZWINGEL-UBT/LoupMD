// p45: the arguments of the ZBL forward / backward that the FastLR-SK students' L1 node kernels run at their end on
// the A100 (cc 8.0), so the step launches neither ilmlip_zbl_fwd_kernel nor ilmlip_zbl_bwd_kernel. A null flag
// turns the fold off; the kernels then do exactly what they did before.
#pragma once
#include <cuda_runtime.h>

// The device code with the fold: sm_80, or every architecture in a test build with -DLOUP_ZF_DEV=1. In the host
// pass this is 0 unless the build sets it, and the host then also checks which binary the device loads.
#ifndef LOUP_ZF_DEV
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
#define LOUP_ZF_DEV 1
#else
#define LOUP_ZF_DEV 0
#endif
#endif

namespace loup {

struct ZblFold {
    int* flag = nullptr;                  // [2]: d_zbl_flag_ (set by the sum-swap edge forward; [1] counts rows)
    const int* row_ptr = nullptr;
    const int* row_end = nullptr;
    const int* senders = nullptr;         // nullptr: the sender rides in vec_len.w
    const float4* vec_len = nullptr;
    const int* species = nullptr;
    const double* pos64 = nullptr;
    const double* rs_pair = nullptr;
    const double* zz_pair = nullptr;
    const double* au_pair = nullptr;
    double* e_zbl = nullptr;              // forward: the row's ZBL energy
    const float* w_zbl = nullptr;         // backward: the switch weight per atom
    double* forces = nullptr;             // backward
    double* virial = nullptr;             // backward, nullptr without stress
    int S = 0;
    int n_rows = 0;                       // backward: the rows that count before the last one clears the flag
};

}  // namespace loup
