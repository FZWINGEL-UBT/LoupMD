#pragma once
// cuSOLVER for the SOAP eigh refresh (mace_ft_soap.cuh), opened with dlopen on first use, like cuFFT in
// src/dispersion/d3_mesh.cuh: libloupmd_ft.so links only cuBLAS and the CUDA runtime, so it loads, and every path but
// SOAP with soap_eig='eigh' runs, without cuSOLVER. LOUP_CUSOLVER_LIB names the library file to open instead of the
// sonames (and nothing else is tried then). The first call settles it for the process: after a failed load, cuSOLVER is
// not looked for again until the process restarts.
#include <cusolverDn.h>
#include <dlfcn.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace loup_ft {

// cuSOLVER could not be loaded: mace_ft_set_optimizer and mace_ft_soap_block_run return -3 for it.
struct CusolverMissing : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CusolverApi {
    decltype(&cusolverDnCreate) create = nullptr;
    decltype(&cusolverDnDestroy) destroy = nullptr;
    decltype(&cusolverDnSetStream) set_stream = nullptr;
    decltype(&cusolverDnCreateParams) create_params = nullptr;
    decltype(&cusolverDnDestroyParams) destroy_params = nullptr;
    decltype(&cusolverDnXsyevd_bufferSize) syevd_buffer = nullptr;
    decltype(&cusolverDnXsyevd) syevd = nullptr;
    std::string error;  // why cuSOLVER cannot be used; empty once it is loaded
};

// The loaded API (opened once per process); throws CusolverMissing with the install hint when it is missing.
inline const CusolverApi& cusolver_api() {
    static const CusolverApi api = [] {
        static const char* hint = "cuSOLVER (libcusolver) was not found: SOAP with soap_eig='eigh' needs it; install it "
                                  "with pip install 'cuda-toolkit[cusolver]==13.2.2' and start a new process (this one "
                                  "does not look for it again), or use soap_eig='jacobi'";
        CusolverApi a;
        void* h = nullptr;
        const char* path = std::getenv("LOUP_CUSOLVER_LIB");
        if (path && *path) {
            h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (!h) {
                const char* why = dlerror();
                a.error = std::string(hint) + " (LOUP_CUSOLVER_LIB=" + path + ": " + (why ? why : "dlopen failed") + ")";
                return a;
            }
        } else {
            for (const char* name : {"libcusolver.so.12", "libcusolver.so.13", "libcusolver.so"})
                if ((h = dlopen(name, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
            if (!h) {
                a.error = hint;
                return a;
            }
        }
        auto sym = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h, name));
            if (!fn && a.error.empty())
                a.error = std::string("the cuSOLVER library found lacks ") + name + ": SOAP with soap_eig='eigh' needs "
                          "pip install 'cuda-toolkit[cusolver]==13.2.2' and a new process, or use soap_eig='jacobi'";
        };
        sym(a.create, "cusolverDnCreate");
        sym(a.destroy, "cusolverDnDestroy");
        sym(a.set_stream, "cusolverDnSetStream");
        sym(a.create_params, "cusolverDnCreateParams");
        sym(a.destroy_params, "cusolverDnDestroyParams");
        sym(a.syevd_buffer, "cusolverDnXsyevd_bufferSize");
        sym(a.syevd, "cusolverDnXsyevd");
        return a;
    }();
    if (!api.error.empty()) throw CusolverMissing(api.error);
    return api;
}

}  // namespace loup_ft
