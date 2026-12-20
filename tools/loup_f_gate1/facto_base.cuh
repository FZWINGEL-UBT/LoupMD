#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace loup_f::facto {
// FACTO-S reconstruction (Liu et al., arXiv:2611.03276, §2.1, Table A1).
// Contiguous row-major matrices, separate directional derivative plane so
// the same strictly FP32/64 GEMMs apply in MD and mixed force training.
template<class R> struct View {
    R *v=nullptr, *d=nullptr;
    __host__ __device__ View operator+(size_t at) const {
        return {v+at,d ? d+at : nullptr};
    }
};
}
