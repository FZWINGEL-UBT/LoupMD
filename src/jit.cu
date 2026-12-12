// Run-time kernel compiler: see jit.hpp and JIT_DESIGN.md.
#include "jit.hpp"

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

#if !defined(LOUP_HIP)
#include <nvrtc.h>
#else
#include <hip/hiprtc.h>
#endif

namespace loup {
namespace jit {

namespace {

// Embedded kernel headers (Makefile: $(OBJDIR)/jit_src/<name>.inc, each one raw string literal of the header).
const char kGpuCompat[] =
#include "jit_src/gpu_compat.cuh.inc"
    ;
const char kKernelsCommon[] =
#include "jit_src/kernels_common.cuh.inc"
    ;
const char kSh16[] =
#include "jit_src/generated_sh16.cuh.inc"
    ;
const char kLayer0[] =
#include "jit_src/layer0_kernels.cuh.inc"
    ;
const char kConv[] =
#include "jit_src/generated_conv.cuh.inc"
    ;

// The cache file format; bump when the key or the file layout changes.
constexpr const char kMagic[8] = {'L', 'O', 'U', 'P', 'J', 'I', 'T', '1'};

#if !defined(LOUP_HIP)
struct Nvrtc {
    void* lib = nullptr;
    int major = 0, minor = 0;
    nvrtcResult (*version)(int*, int*) = nullptr;
    nvrtcResult (*create)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*destroy)(nvrtcProgram*) = nullptr;
    nvrtcResult (*compile)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*log_size)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*log)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*cubin_size)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*cubin)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*add_name)(nvrtcProgram, const char*) = nullptr;
    nvrtcResult (*lowered)(nvrtcProgram, const char*, const char**) = nullptr;
    std::string why;  // why loading failed

    template <typename F>
    bool sym(F& f, const char* name) {
        f = reinterpret_cast<F>(dlsym(lib, name));
        return f != nullptr;
    }
    bool load() {
        // LOUP_NVRTC, when set, is the only library tried (a path or a soname)
        const char* env = std::getenv("LOUP_NVRTC");
        const bool own = env && env[0];
        const char* names[] = {own ? env : "libnvrtc.so.13", own ? nullptr : "libnvrtc.so.12",
                               own ? nullptr : "libnvrtc.so"};
        for (const char* n : names) {
            if (!n) continue;
            lib = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) {
            why = own ? std::string("NVRTC not loaded from LOUP_NVRTC=") + env
                      : "NVRTC not found (libnvrtc.so.13 / .12; LOUP_NVRTC names the library)";
            return false;
        }
        if (!sym(version, "nvrtcVersion") || !sym(create, "nvrtcCreateProgram") ||
            !sym(destroy, "nvrtcDestroyProgram") || !sym(compile, "nvrtcCompileProgram") ||
            !sym(log_size, "nvrtcGetProgramLogSize") || !sym(log, "nvrtcGetProgramLog") ||
            !sym(cubin_size, "nvrtcGetCUBINSize") || !sym(cubin, "nvrtcGetCUBIN") ||
            !sym(add_name, "nvrtcAddNameExpression") || !sym(lowered, "nvrtcGetLoweredName")) {
            why = "NVRTC lacks a symbol this library needs";
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        version(&major, &minor);
        return true;
    }
};

Nvrtc& nvrtc() {
    static Nvrtc n;
    static const bool ok = n.load();
    (void)ok;
    return n;
}
#else
struct Hiprtc {
    void* lib = nullptr;
    int major = 0, minor = 0;
    hiprtcResult (*version)(int*, int*) = nullptr;
    hiprtcResult (*create)(hiprtcProgram*, const char*, const char*, int, const char* const*, const char* const*) =
        nullptr;
    hiprtcResult (*destroy)(hiprtcProgram*) = nullptr;
    hiprtcResult (*compile)(hiprtcProgram, int, const char* const*) = nullptr;
    hiprtcResult (*log_size)(hiprtcProgram, size_t*) = nullptr;
    hiprtcResult (*log)(hiprtcProgram, char*) = nullptr;
    hiprtcResult (*code_size)(hiprtcProgram, size_t*) = nullptr;
    hiprtcResult (*code)(hiprtcProgram, char*) = nullptr;
    hiprtcResult (*add_name)(hiprtcProgram, const char*) = nullptr;
    hiprtcResult (*lowered)(hiprtcProgram, const char*, const char**) = nullptr;
    std::string why;

    template <typename F>
    bool sym(F& f, const char* name) {
        f = reinterpret_cast<F>(dlsym(lib, name));
        return f != nullptr;
    }
    bool load() {
        // LOUP_HIPRTC (or LOUP_NVRTC), when set, is the only library tried (a path or a soname)
        const char* env_hip = std::getenv("LOUP_HIPRTC");
        const char* env_nv = std::getenv("LOUP_NVRTC");
        const char* env = (env_hip && env_hip[0]) ? env_hip : ((env_nv && env_nv[0]) ? env_nv : nullptr);
        const char* env_name = (env_hip && env_hip[0]) ? "LOUP_HIPRTC" : "LOUP_NVRTC";
        if (env) {
            lib = dlopen(env, RTLD_NOW | RTLD_LOCAL);
            if (!lib) {
                why = std::string("HIPRTC not loaded from ") + env_name + "=" + env;
                return false;
            }
        } else {
            std::vector<std::string> candidates = {"libhiprtc.so.7", "libhiprtc.so"};
            if (const char* rp = std::getenv("ROCM_PATH"); rp && rp[0]) {
                candidates.push_back(std::string(rp) + "/lib/libhiprtc.so.7");
                candidates.push_back(std::string(rp) + "/lib/libhiprtc.so");
            }
            candidates.push_back("/opt/rocm/lib/libhiprtc.so.7");
            candidates.push_back("/opt/rocm/lib/libhiprtc.so");
            for (const auto& n : candidates) {
                lib = dlopen(n.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (lib) break;
            }
            if (!lib) {
                why = "HIPRTC not found (libhiprtc.so.7 / .so; LOUP_HIPRTC names the library)";
                return false;
            }
        }
        if (!sym(version, "hiprtcVersion") || !sym(create, "hiprtcCreateProgram") ||
            !sym(destroy, "hiprtcDestroyProgram") || !sym(compile, "hiprtcCompileProgram") ||
            !sym(log_size, "hiprtcGetProgramLogSize") || !sym(log, "hiprtcGetProgramLog") ||
            !sym(code_size, "hiprtcGetCodeSize") || !sym(code, "hiprtcGetCode") ||
            !sym(add_name, "hiprtcAddNameExpression") || !sym(lowered, "hiprtcGetLoweredName")) {
            why = "HIPRTC lacks a symbol this library needs";
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        version(&major, &minor);
        return true;
    }
};

Hiprtc& hiprtc() {
    static Hiprtc h;
    static const bool ok = h.load();
    (void)ok;
    return h;
}

constexpr size_t kMaxJitHandles = 4096;
const void* g_jit_handles[kMaxJitHandles];
std::atomic<size_t> g_jit_handle_count{0};
std::vector<const void*> g_jit_overflow;

void register_jit_handle(const void* fn) {
    // Called under g_mu; publishes slot before incrementing count with release semantics.
    const size_t n = g_jit_handle_count.load(std::memory_order_relaxed);
    if (n < kMaxJitHandles) {
        g_jit_handles[n] = fn;
        g_jit_handle_count.store(n + 1, std::memory_order_release);
    } else {
        g_jit_overflow.push_back(fn);
    }
}
#endif

std::mutex g_mu;
std::map<uint64_t, std::vector<const void*>> g_mem;  // key -> kernels (modules are never unloaded)
Stats g_stats;

// FNV-1a 64 over length-prefixed parts (a cache key, not a security boundary: the cache folder is the user's own)
struct Hasher {
    uint64_t h = 1469598103934665603ull;
    void bytes(const void* p, size_t n) {
        const unsigned char* c = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= c[i];
            h *= 1099511628211ull;
        }
    }
    void str(const std::string& s) {
        const uint64_t n = s.size();
        bytes(&n, sizeof(n));
        bytes(s.data(), s.size());
    }
};

std::string cache_dir() {
    const char* c = std::getenv("LOUP_CACHE_DIR");
    if (c && c[0]) return std::string(c) + "/jit";
    if (const char* hm = std::getenv("HOME")) return std::string(hm) + "/.cache/loupmd/jit";
    return std::string();
}

void mkdirs(const std::string& path) {
    for (size_t pos = 1; (pos = path.find('/', pos)) != std::string::npos; ++pos) mkdir(path.substr(0, pos).c_str(), 0755);
    mkdir(path.c_str(), 0755);
}

// File: magic, u32 count, count x (u32 length, lowered name), u64 cubin size, cubin.
bool read_cache(const std::string& path, std::vector<std::string>& names, std::string& cubin, size_t want) {
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    bool ok = false;
    char magic[8];
    uint32_t cnt = 0;
    if (fread(magic, 1, 8, fp) == 8 && memcmp(magic, kMagic, 8) == 0 && fread(&cnt, 4, 1, fp) == 1 && cnt == want) {
        ok = true;
        for (uint32_t i = 0; i < cnt && ok; ++i) {
            uint32_t n = 0;
            if (fread(&n, 4, 1, fp) != 1 || n > 4096) { ok = false; break; }
            std::string s(n, '\0');
            if (n && fread(&s[0], 1, n, fp) != n) { ok = false; break; }
            names.push_back(s);
        }
        uint64_t sz = 0;
        if (ok && fread(&sz, 8, 1, fp) == 1 && sz > 0 && sz < (256ull << 20)) {
            cubin.resize(sz);
            ok = fread(&cubin[0], 1, sz, fp) == sz;
        } else {
            ok = false;
        }
    }
    fclose(fp);
    return ok;
}

void write_cache(const std::string& dir, const std::string& path, const std::vector<std::string>& names,
                 const std::string& cubin) {
    mkdirs(dir);
    const std::string tmp = path + ".tmp." + std::to_string((long long)getpid());
    FILE* fp = fopen(tmp.c_str(), "wb");
    if (!fp) return;
    bool ok = fwrite(kMagic, 1, 8, fp) == 8;
    const uint32_t cnt = (uint32_t)names.size();
    ok = ok && fwrite(&cnt, 4, 1, fp) == 1;
    for (const auto& s : names) {
        const uint32_t n = (uint32_t)s.size();
        ok = ok && fwrite(&n, 4, 1, fp) == 1 && fwrite(s.data(), 1, n, fp) == n;
    }
    const uint64_t sz = cubin.size();
    ok = ok && fwrite(&sz, 8, 1, fp) == 1 && fwrite(cubin.data(), 1, sz, fp) == sz;
    ok = (fclose(fp) == 0) && ok;
    if (ok) rename(tmp.c_str(), path.c_str());
    else unlink(tmp.c_str());
}

bool debug() {
    static const bool d = [] {
        const char* e = std::getenv("LOUP_DEBUG_JIT");
        return e && e[0] == '1';
    }();
    return d;
}

}  // namespace

const std::vector<Header>& embedded_headers() {
    static const std::vector<Header> h = {
        {"gpu_compat.cuh", kGpuCompat},
        {"kernels_common.cuh", kKernelsCommon},
        {"generated_sh16.cuh", kSh16},
        {"layer0_kernels.cuh", kLayer0},
        {"generated_conv.cuh", kConv},
    };
    return h;
}

int level() {
    static const int lv = [] {
        const char* e = std::getenv("LOUP_JIT");
        if (e && e[0] == '0') return 0;
        if (e && e[0] == '1') return 2;
        return 1;
    }();
    return lv;
}

Stats stats() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_stats;
}

#if !defined(LOUP_HIP)
bool is_handle(const void*) { return false; }

std::vector<const void*> build(const std::string& tag, const std::string& src, const std::vector<Header>& headers,
                               const std::vector<std::string>& name_exprs, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        if (debug()) fprintf(stderr, "[loupmd jit] %s: %s\n", tag.c_str(), why.c_str());
        ++g_stats.failures;
        return std::vector<const void*>();
    };
    std::lock_guard<std::mutex> lk(g_mu);
    Nvrtc& nv = nvrtc();
    if (!nv.lib) return fail(nv.why);

    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return fail("no CUDA device");
    const std::string arch = "-arch=sm_" + std::to_string(major * 10 + minor);
    const std::vector<std::string> opts = {arch, "-std=c++17", "-diag-suppress=1046"};

    Hasher hs;
    hs.bytes(kMagic, 8);
    hs.str(std::to_string(nv.major) + "." + std::to_string(nv.minor));
    for (const auto& o : opts) hs.str(o);
    for (const auto& h : headers) {
        hs.str(h.name);
        hs.str(h.text);
    }
    hs.str(src);
    for (const auto& n : name_exprs) hs.str(n);
    const uint64_t key = hs.h;

    auto it = g_mem.find(key);
    if (it != g_mem.end()) {
        ++g_stats.memory_hits;
        return it->second;
    }

    char kbuf[40];
    snprintf(kbuf, sizeof(kbuf), "%016llx", (unsigned long long)key);
    const std::string dir = cache_dir();
    const std::string path = dir.empty() ? std::string() : dir + "/" + tag + "_" + kbuf + ".bin";

    std::vector<std::string> lowered;
    std::string cubin;
    bool from_disk = !path.empty() && read_cache(path, lowered, cubin, name_exprs.size());
    if (!from_disk) {
        lowered.clear();
        nvrtcProgram prog = nullptr;
        std::vector<const char*> hn, ht;
        for (const auto& h : headers) {
            hn.push_back(h.name);
            ht.push_back(h.text);
        }
        if (nv.create(&prog, src.c_str(), (tag + ".cu").c_str(), (int)headers.size(), ht.data(), hn.data()) !=
            NVRTC_SUCCESS)
            return fail("nvrtcCreateProgram failed");
        for (const auto& n : name_exprs) nv.add_name(prog, n.c_str());
        std::vector<const char*> ov;
        for (const auto& o : opts) ov.push_back(o.c_str());
        const nvrtcResult r = nv.compile(prog, (int)ov.size(), ov.data());
        size_t ls = 0;
        nv.log_size(prog, &ls);
        std::string log(ls, '\0');
        if (ls) nv.log(prog, &log[0]);
        if (r != NVRTC_SUCCESS) {
            nv.destroy(&prog);
            return fail("compile failed:\n" + log);
        }
        for (const auto& n : name_exprs) {
            const char* ln = nullptr;
            if (nv.lowered(prog, n.c_str(), &ln) != NVRTC_SUCCESS || !ln) {
                nv.destroy(&prog);
                return fail("no lowered name for " + n);
            }
            lowered.push_back(ln);
        }
        size_t cs = 0;
        nv.cubin_size(prog, &cs);
        cubin.resize(cs);
        if (!cs || nv.cubin(prog, &cubin[0]) != NVRTC_SUCCESS) {
            nv.destroy(&prog);
            return fail("no cubin");
        }
        nv.destroy(&prog);
        if (!path.empty()) write_cache(dir, path, lowered, cubin);
    }

    cudaLibrary_t lib = nullptr;
    if (cudaLibraryLoadData(&lib, cubin.data(), nullptr, nullptr, 0, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGetLastError();
        return fail("cudaLibraryLoadData failed");
    }
    std::vector<const void*> ks;
    for (const auto& ln : lowered) {
        cudaKernel_t k = nullptr;
        if (cudaLibraryGetKernel(&k, lib, ln.c_str()) != cudaSuccess || !k) {
            cudaGetLastError();
            cudaLibraryUnload(lib);
            return fail("kernel " + ln + " not in the cubin");
        }
        ks.push_back(reinterpret_cast<const void*>(k));
    }
    if (from_disk) ++g_stats.disk_hits;
    else ++g_stats.compiled;
    if (debug())
        fprintf(stderr, "[loupmd jit] %s: %zu kernel(s) %s (%s, NVRTC %d.%d)\n", tag.c_str(), ks.size(),
                from_disk ? "from the disk cache" : "compiled", arch.c_str() + 6, nv.major, nv.minor);
    g_mem[key] = ks;
    return ks;
}
#else
bool is_handle(const void* fn) {
    if (!fn) return false;
    const size_t n = g_jit_handle_count.load(std::memory_order_acquire);
    if (n == 0) return false;
    const size_t lim = n < kMaxJitHandles ? n : kMaxJitHandles;
    for (size_t i = 0; i < lim; ++i)
        if (g_jit_handles[i] == fn) return true;
    if (n >= kMaxJitHandles) {
        std::lock_guard<std::mutex> lk(g_mu);
        for (const void* p : g_jit_overflow)
            if (p == fn) return true;
    }
    return false;
}

cudaError_t launch(const void* fn, dim3 grid, dim3 block, void** args, size_t smem, cudaStream_t stream) {
    if (is_handle(fn)) {
        return hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(const_cast<void*>(fn)), grid.x, grid.y, grid.z,
                                     block.x, block.y, block.z, static_cast<unsigned>(smem), stream, args, nullptr);
    }
    return hipLaunchKernel(fn, grid, block, args, smem, stream);
}

cudaError_t set_max_dynamic_smem(const void* fn, int smem) {
    if (is_handle(fn)) {
        // hipFuncSetAttribute expects a host stub pointer, not a module hipFunction_t; AMD LDS does not need opt-in.
        return hipSuccess;
    }
    return hipFuncSetAttribute(fn, hipFuncAttributeMaxDynamicSharedMemorySize, smem);
}

std::vector<const void*> build(const std::string& tag, const std::string& src, const std::vector<Header>& headers,
                               const std::vector<std::string>& name_exprs, std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        if (debug()) fprintf(stderr, "[loupmd jit] %s: %s\n", tag.c_str(), why.c_str());
        ++g_stats.failures;
        return std::vector<const void*>();
    };
    std::lock_guard<std::mutex> lk(g_mu);
    Hiprtc& hr = hiprtc();
    if (!hr.lib) return fail(hr.why);

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return fail("no HIP device");
    const std::string arch_name = loup::loup_device_arch_name(dev, /*strip_features=*/true);
    if (arch_name.empty()) return fail("no HIP device architecture");
    const std::string arch_flag = "--offload-arch=" + arch_name;
    const std::vector<std::string> opts = {"-DLOUP_HIP", arch_flag, "-std=c++17"};

    Hasher hs;
    hs.bytes(kMagic, 8);
    hs.str("HIP:" + std::to_string(hr.major) + "." + std::to_string(hr.minor));
    for (const auto& o : opts) hs.str(o);
    for (const auto& h : headers) {
        hs.str(h.name);
        hs.str(h.text);
    }
    hs.str(src);
    for (const auto& n : name_exprs) hs.str(n);
    const uint64_t key = hs.h;

    auto it = g_mem.find(key);
    if (it != g_mem.end()) {
        ++g_stats.memory_hits;
        return it->second;
    }

    char kbuf[40];
    snprintf(kbuf, sizeof(kbuf), "%016llx", (unsigned long long)key);
    const std::string dir = cache_dir();
    const std::string path = dir.empty() ? std::string() : dir + "/" + tag + "_" + kbuf + ".bin";

    std::vector<std::string> lowered;
    std::string hsaco;
    bool from_disk = !path.empty() && read_cache(path, lowered, hsaco, name_exprs.size());
    if (!from_disk) {
        lowered.clear();
        hiprtcProgram prog = nullptr;
        std::vector<const char*> hn, ht;
        for (const auto& h : headers) {
            hn.push_back(h.name);
            ht.push_back(h.text);
        }
        if (hr.create(&prog, src.c_str(), (tag + ".hip").c_str(), (int)headers.size(), ht.data(), hn.data()) !=
            HIPRTC_SUCCESS)
            return fail("hiprtcCreateProgram failed");
        for (const auto& n : name_exprs) hr.add_name(prog, n.c_str());
        std::vector<const char*> ov;
        for (const auto& o : opts) ov.push_back(o.c_str());
        const hiprtcResult r = hr.compile(prog, (int)ov.size(), ov.data());
        size_t ls = 0;
        hr.log_size(prog, &ls);
        std::string log(ls, '\0');
        if (ls) hr.log(prog, &log[0]);
        if (r != HIPRTC_SUCCESS) {
            hr.destroy(&prog);
            return fail("compile failed:\n" + log);
        }
        for (const auto& n : name_exprs) {
            const char* ln = nullptr;
            if (hr.lowered(prog, n.c_str(), &ln) != HIPRTC_SUCCESS || !ln) {
                hr.destroy(&prog);
                return fail("no lowered name for " + n);
            }
            lowered.push_back(ln);
        }
        size_t cs = 0;
        hr.code_size(prog, &cs);
        hsaco.resize(cs);
        if (!cs || hr.code(prog, &hsaco[0]) != HIPRTC_SUCCESS) {
            hr.destroy(&prog);
            return fail("no hsaco");
        }
        hr.destroy(&prog);
        if (!path.empty()) write_cache(dir, path, lowered, hsaco);
    }

    hipModule_t mod = nullptr;
    if (hipModuleLoadData(&mod, hsaco.data()) != hipSuccess) {
        (void)hipGetLastError();
        return fail("hipModuleLoadData failed");
    }
    std::vector<const void*> ks;
    ks.reserve(lowered.size());
    for (const auto& ln : lowered) {
        hipFunction_t fn = nullptr;
        if (hipModuleGetFunction(&fn, mod, ln.c_str()) != hipSuccess || !fn) {
            (void)hipGetLastError();
            (void)hipModuleUnload(mod);
            return fail("kernel " + ln + " not in the hsaco");
        }
        ks.push_back(reinterpret_cast<const void*>(fn));
    }
    for (const void* fn : ks) register_jit_handle(fn);
    if (from_disk) ++g_stats.disk_hits;
    else ++g_stats.compiled;
    if (debug())
        fprintf(stderr, "[loupmd jit] %s: %zu kernel(s) %s (%s, HIPRTC %d.%d)\n", tag.c_str(), ks.size(),
                from_disk ? "from the disk cache" : "compiled", arch_name.c_str(), hr.major, hr.minor);
    g_mem[key] = ks;
    return ks;
}
#endif

}  // namespace jit
}  // namespace loup
