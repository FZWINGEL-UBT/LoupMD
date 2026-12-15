#pragma once
// Include once per executable/library, in the engine or standalone native driver.
#include "model.hpp"
#include <dlfcn.h>
#include <map>
#include <mutex>

// The device's free and total memory, for every memory plan, budget and peak. CUDA's own figure is not enough under
// WSL2 (WDDM): it leaves out most of what other programs hold on the card. Measured on the RTX 5060 Ti (18 November
// 2026): cudaMemGetInfo gave 15.16 GiB free of 15.90 while Windows programs held 2.9 GiB (NVML: 13.1 GiB free), fell
// by what the process allocated up to 10.2 GiB held, and then by 1.2 GiB more at once. A plan made from it
// overcommits the card, and a peak read from it is 1.2 GiB too high above that step. NVML counts every program's
// memory and followed each allocation exactly: where libnvidia-ml.so.1 is there, the smaller of the two figures is
// the free memory. LOUP_NO_NVML=1 keeps CUDA's figure alone (tests).
struct NvmlMemory {
    unsigned long long total, free, used;
};
struct NvmlLib {
    void* lib = nullptr;
    int (*init)() = nullptr;
    int (*by_pci)(const char*, void**) = nullptr;
    int (*memory)(void*, NvmlMemory*) = nullptr;
    std::map<int, void*> devices;  // CUDA device index -> NVML handle (nullptr: not found)
    std::mutex lock;
    bool tried = false, ok = false;

    // Free bytes of CUDA device `dev` as NVML counts them; false where NVML is not available.
    bool free_bytes(int dev, size_t* out) {
#if defined(LOUP_HIP)
        (void)dev;
        (void)out;
        return false;  // HIP uses hipMemGetInfo directly (no NVML)
#else
        std::lock_guard<std::mutex> guard(lock);
        if (!tried) {
            tried = true;
            const char* off = std::getenv("LOUP_NO_NVML");
            if (!(off && off[0] == '1')) {
                lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (lib) {
                    init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
                    by_pci = reinterpret_cast<int (*)(const char*, void**)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
                    memory = reinterpret_cast<int (*)(void*, NvmlMemory*)>(dlsym(lib, "nvmlDeviceGetMemoryInfo"));
                    ok = init && by_pci && memory && init() == 0;
                }
            }
        }
        if (!ok) return false;
        auto it = devices.find(dev);
        if (it == devices.end()) {
            int domain = 0, bus = 0, device = 0;
            void* handle = nullptr;
            char id[32];
            if (cudaDeviceGetAttribute(&domain, cudaDevAttrPciDomainId, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&bus, cudaDevAttrPciBusId, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&device, cudaDevAttrPciDeviceId, dev) == cudaSuccess) {
                std::snprintf(id, sizeof(id), "%08x:%02x:%02x.0", domain, bus, device);
                if (by_pci(id, &handle) != 0) handle = nullptr;
            }
            it = devices.emplace(dev, handle).first;
        }
        NvmlMemory m{};
        if (!it->second || memory(it->second, &m) != 0) return false;
        *out = (size_t)m.free;
        return true;
#endif
    }
};
static NvmlLib g_nvml;

static cudaError_t device_memory(size_t* free_b, size_t* total_b) {
    const cudaError_t e = cudaMemGetInfo(free_b, total_b);
    if (e != cudaSuccess) return e;
    int dev = 0;
    size_t nvml_free = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && g_nvml.free_bytes(dev, &nvml_free)) *free_b = std::min(*free_b, nvml_free);
    return cudaSuccess;
}

// model.hpp. NVML's figure alone where it is there: CUDA's falls by 1.2 GiB more than allocated once a process holds
// about 10 GiB (above), which would refuse requests that fit; where NVML is missing CUDA's figure is all there is.
cudaError_t loup::device_malloc(void** p, size_t bytes) {
    *p = nullptr;
    const char* cap = std::getenv("LOUP_DEBUG_ALLOC_FREE");
    if (bytes >= ((size_t)4 << 20) || cap) {
        size_t free_b = 0, total_b = 0;
        int dev = 0;
        bool known = cudaGetDevice(&dev) == cudaSuccess && g_nvml.free_bytes(dev, &free_b);
        if (!known) known = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        if (cap) {
            const size_t c = (size_t)std::max(0LL, std::atoll(cap)) << 20;
            free_b = known ? std::min(free_b, c) : c;
            known = true;
        }
        if (known && bytes > free_b) {
            if (std::getenv("LOUP_DEBUG_PLAN"))
                std::fprintf(stderr, "plan debug: refused %.1f MB with %.1f MB free\n", bytes / 1048576.0,
                             free_b / 1048576.0);
            return cudaErrorMemoryAllocation;
        }
    }
    return cudaMalloc(p, bytes);
}
