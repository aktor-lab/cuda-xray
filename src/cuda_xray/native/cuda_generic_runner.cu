// Zero-external-dependency Generic CUDA Kernel Runner (`metal_runner.mm` parity).
//
// Loads arbitrary compiled `.cubin` or `.ptx` modules via the CUDA Driver API
// (`cuModuleLoadData` / `cuModuleGetFunction` / `cuLaunchKernel`, dynamically resolved
// from `libcuda.so.1` / `nvcuda.dll` so compilation works even on CPU-only build hosts
// without linking against a live GPU driver), allocates typed scalar and tensor buffers
// from a JSON `--spec spec.json`, applies dual-canary + interior-poison guards, scrubs L2
// cache between timed launches, and emits the exact JSON contract expected by
// `cuda_xray.diff_tester` and `cuda_xray.pick`.
//
// Build (CPU-only, no GPU required to compile):
//   nvcc -std=c++17 -O3 src/cuda_xray/native/cuda_generic_runner.cu -o cuda_generic_runner
//
// Modes:
//   --device-info                                    Enumerate all visible CUDA GPUs as JSON
//   --validate-spec --spec runner_spec.json [flags]  CPU-only dry-run spec & shape validation (no cuInit)
//   --mode diff     --spec runner_spec.json [flags]  Run guarded diff execution + canary/hash checks
//   --mode bench    --spec runner_spec.json [flags]  Run warm cold-L2 CUDA-event benchmark

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#define CUDA_RT_CHECK(expr)                                                               \
    do {                                                                                  \
        cudaError_t _err = (expr);                                                        \
        if (_err != cudaSuccess) {                                                        \
            std::fprintf(stderr, "{\"ok\":false,\"cuda_error\":\"%s\",\"expr\":\"%s\"}\n", \
                         cudaGetErrorString(_err), #expr);                                \
            std::exit(2);                                                                 \
        }                                                                                 \
    } while (0)

static constexpr uint32_t kLeadingCanary = 0xDEADBEEFu;
static constexpr uint32_t kTrailingCanary = 0xCAFEBABEu;
static constexpr uint32_t kInteriorPoison32 = 0x7FC0BEEFu;
static constexpr uint16_t kInteriorPoison16 = 0x7EBBu;
static constexpr uint8_t kInteriorPoison8 = 0xA5u;
static constexpr size_t kMinFlushBytes = static_cast<size_t>(129ULL) * 1024ULL * 1024ULL;

enum class L2EvictionMethod { DirtyWrite, CleanRead };

// Streaming global-memory scrub kernel to evict L2 cache lines between timed runs.
__global__ void cuda_xray_generic_l2_flush_kernel(uint32_t* __restrict__ buf, size_t n_words, uint32_t salt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_words; i += stride) {
        buf[i] = static_cast<uint32_t>(i) ^ salt;
    }
}

__device__ __forceinline__ unsigned long long xray_generic_clean_evict_mix_u4(uint4 v, uint32_t salt) {
    unsigned long long lo =
        static_cast<unsigned long long>(v.x ^ salt) |
        (static_cast<unsigned long long>(v.y ^ (salt * 2654435761u)) << 32);
    unsigned long long hi =
        static_cast<unsigned long long>(v.z ^ (salt + 0x9e3779b9u)) |
        (static_cast<unsigned long long>(v.w ^ (salt ^ 0xa5a55a5au)) << 32);
    return (lo * 0x9e3779b97f4a7c15ULL) ^ (hi + 0xbf58476d1ce4e5b9ULL);
}

// One-time write-through initialization of the clean read-only L2 eviction buffer.
__global__ void cuda_xray_generic_l2_clean_init_kernel(uint32_t* __restrict__ buf, size_t flush_bytes) {
    size_t n_words = flush_bytes / sizeof(uint32_t);
    bool aligned16 = (reinterpret_cast<uintptr_t>(buf) & 15u) == 0u;
    size_t n_vec = aligned16 ? (n_words / 4ULL) : 0ULL;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    uint4* vec_buf = reinterpret_cast<uint4*>(buf);
    for (size_t i = idx; i < n_vec; i += stride) {
        size_t base = i * 4ULL;
        uint4 v;
        v.x = (static_cast<uint32_t>(base + 0ULL) * 2654435761u) ^ 0x9e3779b9u;
        v.y = (static_cast<uint32_t>(base + 1ULL) * 2654435761u) ^ 0x9e3779b9u;
        v.z = (static_cast<uint32_t>(base + 2ULL) * 2654435761u) ^ 0x9e3779b9u;
        v.w = (static_cast<uint32_t>(base + 3ULL) * 2654435761u) ^ 0x9e3779b9u;
        __stwt(vec_buf + i, v);
    }
    for (size_t i = n_vec * 4ULL + idx; i < n_words; i += stride) {
        unsigned int w = (static_cast<uint32_t>(i) * 2654435761u) ^ 0x9e3779b9u;
        __stwt(reinterpret_cast<unsigned int*>(buf + i), w);
    }
    unsigned char* byte_buf = reinterpret_cast<unsigned char*>(buf);
    for (size_t b = n_words * sizeof(uint32_t) + idx; b < flush_bytes; b += stride) {
        unsigned char val = static_cast<unsigned char>(((b * 131u) ^ 0xA5u) & 0xFFu);
        __stwt(byte_buf + b, val);
    }
}

// Read-only L2 eviction kernel with retained loads and write-through warp-partial reduction.
__global__ void cuda_xray_generic_l2_clean_read_kernel(
    const uint32_t* __restrict__ buf,
    size_t flush_bytes,
    uint32_t salt,
    unsigned long long* __restrict__ warp_partials,
    int accumulate) {
    size_t n_words = flush_bytes / sizeof(uint32_t);
    bool aligned16 = (reinterpret_cast<uintptr_t>(buf) & 15u) == 0u;
    size_t n_vec = aligned16 ? (n_words / 4ULL) : 0ULL;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    unsigned long long acc = 0ULL;
    const uint4* vec_buf = reinterpret_cast<const uint4*>(buf);
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = __ldca(vec_buf + i);
        acc += xray_generic_clean_evict_mix_u4(v, salt);
    }
    for (size_t i = n_vec * 4ULL + idx; i < n_words; i += stride) {
        unsigned int w = __ldca(reinterpret_cast<const unsigned int*>(buf + i));
        unsigned long long x = static_cast<unsigned long long>(w ^ salt) + 0x9e3779b97f4a7c15ULL;
        acc += x * 0xbf58476d1ce4e5b9ULL;
    }
    const unsigned char* byte_buf = reinterpret_cast<const unsigned char*>(buf);
    for (size_t b = n_words * sizeof(uint32_t) + idx; b < flush_bytes; b += stride) {
        unsigned char v = __ldca(byte_buf + b);
        unsigned long long x = static_cast<unsigned long long>(v ^ (salt & 0xFFu)) + 0x517cc1b727220a95ULL;
        acc += x * 0x94d049bb133111ebULL;
    }

    for (unsigned int offset = 16u; offset > 0u; offset >>= 1u) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if ((threadIdx.x & 31u) == 0u) {
        size_t warp_idx = (static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5)) +
                          static_cast<size_t>(threadIdx.x >> 5);
        unsigned long long out_val = acc;
        if (accumulate != 0) {
            out_val += __ldcg(warp_partials + warp_idx);
        }
        __stwt(warp_partials + warp_idx, out_val);
    }
}

// --------------------------------------------------------------------------- Dynamic CUDA Driver API Loader

struct DriverApi {
    using CuInitFn = CUresult(CUDAAPI*)(unsigned int);
    using CuModuleLoadDataFn = CUresult(CUDAAPI*)(CUmodule*, const void*);
    using CuModuleUnloadFn = CUresult(CUDAAPI*)(CUmodule);
    using CuModuleGetFunctionFn = CUresult(CUDAAPI*)(CUfunction*, CUmodule, const char*);
    using CuLaunchKernelFn = CUresult(CUDAAPI*)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**);
    using CuGetErrorStringFn = CUresult(CUDAAPI*)(CUresult, const char**);

    void* handle = nullptr;
    CuInitFn cuInit = nullptr;
    CuModuleLoadDataFn cuModuleLoadData = nullptr;
    CuModuleUnloadFn cuModuleUnload = nullptr;
    CuModuleGetFunctionFn cuModuleGetFunction = nullptr;
    CuLaunchKernelFn cuLaunchKernel = nullptr;
    CuGetErrorStringFn cuGetErrorString = nullptr;

    bool load(std::string& err_out) {
#if defined(_WIN32)
        HMODULE mod = LoadLibraryA("nvcuda.dll");
        if (!mod) {
            err_out = "failed to load nvcuda.dll";
            return false;
        }
        handle = reinterpret_cast<void*>(mod);
        auto sym = [&](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(mod, name));
        };
#else
        handle = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!handle) {
            handle = dlopen("libcuda.so", RTLD_LAZY);
        }
        if (!handle) {
            err_out = std::string("failed to dlopen libcuda.so.1: ") + (dlerror() ? dlerror() : "unknown");
            return false;
        }
        auto sym = [&](const char* name) -> void* { return dlsym(handle, name); };
#endif
        cuInit = reinterpret_cast<CuInitFn>(sym("cuInit"));
        cuModuleLoadData = reinterpret_cast<CuModuleLoadDataFn>(sym("cuModuleLoadData"));
        cuModuleUnload = reinterpret_cast<CuModuleUnloadFn>(sym("cuModuleUnload"));
        cuModuleGetFunction = reinterpret_cast<CuModuleGetFunctionFn>(sym("cuModuleGetFunction"));
        cuLaunchKernel = reinterpret_cast<CuLaunchKernelFn>(sym("cuLaunchKernel"));
        cuGetErrorString = reinterpret_cast<CuGetErrorStringFn>(sym("cuGetErrorString"));

        if (!cuInit || !cuModuleLoadData || !cuModuleUnload || !cuModuleGetFunction || !cuLaunchKernel) {
            err_out = "missing required CUDA Driver API symbols in libcuda";
            return false;
        }
        return true;
    }

    std::string error_string(CUresult rc) const {
        if (cuGetErrorString) {
            const char* s = nullptr;
            if (cuGetErrorString(rc, &s) == CUDA_SUCCESS && s) {
                return std::string(s);
            }
        }
        return "CUresult=" + std::to_string(static_cast<int>(rc));
    }

    ~DriverApi() {
        if (handle) {
#if defined(_WIN32)
            FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
            dlclose(handle);
#endif
            handle = nullptr;
        }
    }
};

// --------------------------------------------------------------------------- Zero-Dep FIPS 180-4 SHA-256

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                compress(buf_.data());
                total_bits_ += 512ULL;
                buf_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        uint64_t final_bits = total_bits_ + static_cast<uint64_t>(buf_len_) * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            compress(buf_.data());
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((final_bits >> (i * 8)) & 0xFFu);
        }
        compress(buf_.data());
        char hex[65];
        for (size_t i = 0; i < 8; ++i) {
            std::snprintf(hex + i * 8, 9, "%08x", h_[i]);
        }
        hex[64] = '\0';
        return std::string(hex);
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_bits_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
};

static std::string sha256_bytes_hex(const uint8_t* ptr, size_t len) {
    Sha256 h;
    h.update(ptr, len);
    return h.final_hex();
}

static std::string sha256_file_hex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    Sha256 h;
    std::vector<uint8_t> buf(65536);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize n = ifs.gcount();
        if (n > 0) h.update(buf.data(), static_cast<size_t>(n));
    }
    return h.final_hex();
}

static std::string self_exe_sha256(const char* argv0) {
#if defined(__linux__)
    std::string s = sha256_file_hex("/proc/self/exe");
    if (!s.empty()) return s;
#endif
    return (argv0 && argv0[0]) ? sha256_file_hex(argv0) : "";
}

// --------------------------------------------------------------------------- Minimal Zero-Dep JSON Parser

struct JsonVal {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_int = false;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Number; }
    bool is_bool() const { return type == Type::Bool; }

    bool has(const std::string& k) const {
        return type == Type::Object && obj.find(k) != obj.end();
    }
    const JsonVal* get(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string get_string(const std::string& k, const std::string& def = "") const {
        const JsonVal* v = get(k);
        return (v && v->is_string()) ? v->sval : def;
    }
    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        const JsonVal* v = get(k);
        if (!v || !v->is_number()) return def;
        return v->is_int ? v->ival : static_cast<int64_t>(v->nval);
    }
    uint64_t get_u64(const std::string& k, uint64_t def = 0) const {
        const JsonVal* v = get(k);
        if (!v || !v->is_number()) return def;
        return v->is_int ? static_cast<uint64_t>(std::max<int64_t>(0, v->ival))
                         : static_cast<uint64_t>(std::max(0.0, v->nval));
    }
    double get_double(const std::string& k, double def = 0.0) const {
        const JsonVal* v = get(k);
        return (v && v->is_number()) ? v->nval : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JsonVal* v = get(k);
        return (v && v->type == Type::Bool) ? v->bval : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string src) : s_(std::move(src)) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters after JSON root";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected end of JSON"; return false; }
        char c = s_[pos_];
        if (c == '{') return parse_obj(out, err);
        if (c == '[') return parse_arr(out, err);
        if (c == '"') { out.type = JsonVal::Type::String; return parse_str(out.sval, err); }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; out.type = JsonVal::Type::Bool; out.bval = true; return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; out.type = JsonVal::Type::Bool; out.bval = false; return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; out.type = JsonVal::Type::Null; return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num(out, err);
        err = std::string("unexpected token in JSON: ") + c;
        return false;
    }

    bool parse_str(std::string& out, std::string& err) {
        if (s_[pos_] != '"') { err = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "unterminated escape"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_num(JsonVal& out, std::string& err) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        bool has_dot_or_exp = false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            has_dot_or_exp = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            has_dot_or_exp = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string tok = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        errno = 0;
        out.type = JsonVal::Type::Number;
        out.nval = std::strtod(tok.c_str(), &endp);
        if (errno != 0 || endp != tok.c_str() + tok.size()) {
            err = "invalid JSON number: " + tok;
            return false;
        }
        if (!has_dot_or_exp) {
            errno = 0;
            char* iend = nullptr;
            long long iv = std::strtoll(tok.c_str(), &iend, 10);
            if (errno == 0 && iend == tok.c_str() + tok.size()) {
                out.is_int = true;
                out.ival = static_cast<int64_t>(iv);
            }
        }
        return true;
    }

    bool parse_arr(JsonVal& out, std::string& err) {
        ++pos_;
        out.type = JsonVal::Type::Array;
        out.arr.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            JsonVal item;
            if (!parse_val(item, err)) return false;
            out.arr.push_back(std::move(item));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            err = "expected ',' or ']' in JSON array";
            return false;
        }
        err = "unterminated JSON array";
        return false;
    }

    bool parse_obj(JsonVal& out, std::string& err) {
        ++pos_;
        out.type = JsonVal::Type::Object;
        out.obj.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':' in JSON object"; return false; }
            ++pos_;
            JsonVal val;
            if (!parse_val(val, err)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            err = "expected ',' or '}' in JSON object";
            return false;
        }
        err = "unterminated JSON object";
        return false;
    }

    std::string s_;
    size_t pos_ = 0;
};

// --------------------------------------------------------------------------- Helpers

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c >= 0x20) {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return sz == 0 || static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

static bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    return data.empty() || static_cast<bool>(ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size())));
}

static std::string format_cuda_uuid(const cudaUUID_t& u) {
    char buf[64];
    const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
    std::snprintf(
        buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        static_cast<unsigned>(b[0]), static_cast<unsigned>(b[1]),
        static_cast<unsigned>(b[2]), static_cast<unsigned>(b[3]),
        static_cast<unsigned>(b[4]), static_cast<unsigned>(b[5]),
        static_cast<unsigned>(b[6]), static_cast<unsigned>(b[7]),
        static_cast<unsigned>(b[8]), static_cast<unsigned>(b[9]),
        static_cast<unsigned>(b[10]), static_cast<unsigned>(b[11]),
        static_cast<unsigned>(b[12]), static_cast<unsigned>(b[13]),
        static_cast<unsigned>(b[14]), static_cast<unsigned>(b[15]));
    return std::string(buf);
}

static size_t dtype_size_bytes(const std::string& dt) {
    if (dt == "f32" || dt == "float32" || dt == "i32" || dt == "int32" || dt == "u32" || dt == "uint32") return 4;
    if (dt == "f64" || dt == "float64" || dt == "i64" || dt == "int64" || dt == "u64" || dt == "uint64" || dt == "size_t") return 8;
    if (dt == "f16" || dt == "float16" || dt == "bf16" || dt == "bfloat16" || dt == "i16" || dt == "u16") return 2;
    if (dt == "i8" || dt == "int8" || dt == "u8" || dt == "uint8") return 1;
    return 0;
}

static void fill_canary_words(uint8_t* ptr, size_t nbytes, uint32_t word) {
    for (size_t off = 0; off + 4 <= nbytes; off += 4) {
        std::memcpy(ptr + off, &word, 4);
    }
}

static bool verify_canary_words(const uint8_t* ptr, size_t nbytes, uint32_t word) {
    for (size_t off = 0; off + 4 <= nbytes; off += 4) {
        uint32_t w = 0;
        std::memcpy(&w, ptr + off, 4);
        if (w != word) return false;
    }
    return true;
}

static void fill_poison_payload(uint8_t* ptr, size_t nbytes, const std::string& dt) {
    size_t es = dtype_size_bytes(dt);
    if (es == 4) {
        fill_canary_words(ptr, nbytes, kInteriorPoison32);
    } else if (es == 2) {
        for (size_t off = 0; off + 2 <= nbytes; off += 2) {
            std::memcpy(ptr + off, &kInteriorPoison16, 2);
        }
    } else {
        std::memset(ptr, kInteriorPoison8, nbytes);
    }
}

static size_t count_poison_remaining(const uint8_t* ptr, size_t nbytes, const std::string& dt) {
    size_t es = dtype_size_bytes(dt);
    size_t hits = 0;
    if (es == 4) {
        for (size_t off = 0; off + 4 <= nbytes; off += 4) {
            uint32_t w = 0;
            std::memcpy(&w, ptr + off, 4);
            if (w == kInteriorPoison32) ++hits;
        }
    } else if (es == 2) {
        for (size_t off = 0; off + 2 <= nbytes; off += 2) {
            uint16_t w = 0;
            std::memcpy(&w, ptr + off, 2);
            if (w == kInteriorPoison16) ++hits;
        }
    } else if (es == 1) {
        for (size_t off = 0; off < nbytes; ++off) {
            if (ptr[off] == kInteriorPoison8) ++hits;
        }
    }
    return hits;
}

static void fill_deterministic_prng(std::vector<uint8_t>& buf, const std::string& dt, uint64_t seed) {
    uint64_t st = seed ^ 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() -> uint64_t {
        st += 0x9e3779b97f4a7c15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    if (dt == "f32" || dt == "float32") {
        size_t n = buf.size() / 4;
        for (size_t i = 0; i < n; ++i) {
            double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
            float v = static_cast<float>(u * 2.0 - 1.0);
            std::memcpy(buf.data() + i * 4, &v, 4);
        }
    } else if (dt == "f64" || dt == "float64") {
        size_t n = buf.size() / 8;
        for (size_t i = 0; i < n; ++i) {
            double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
            double v = u * 2.0 - 1.0;
            std::memcpy(buf.data() + i * 8, &v, 8);
        }
    } else {
        for (size_t off = 0; off < buf.size(); off += 8) {
            uint64_t r = next_u64();
            size_t chunk = std::min<size_t>(8, buf.size() - off);
            std::memcpy(buf.data() + off, &r, chunk);
        }
    }
}

static size_t compute_flush_bytes(const cudaDeviceProp& prop, uint64_t requested_bytes) {
    uint64_t l2_bytes = prop.l2CacheSize > 0 ? static_cast<uint64_t>(prop.l2CacheSize) : (128ULL * 1024ULL * 1024ULL);
    uint64_t floor_bytes = std::max<uint64_t>(static_cast<uint64_t>(kMinFlushBytes), l2_bytes + (32ULL * 1024ULL * 1024ULL));
    return static_cast<size_t>(std::max<uint64_t>(requested_bytes, floor_bytes));
}

static bool parse_l2_eviction_method(L2EvictionMethod& out, std::string& raw_out) {
    const char* env = std::getenv("CUDA_XRAY_L2_EVICTION_METHOD");
    if (env == nullptr) {
        out = L2EvictionMethod::DirtyWrite;
        raw_out = "dirty_write";
        return true;
    }
    raw_out = env;
    if (raw_out == "dirty_write") {
        out = L2EvictionMethod::DirtyWrite;
        return true;
    }
    if (raw_out == "clean_read") {
        out = L2EvictionMethod::CleanRead;
        return true;
    }
    return false;
}

static const char* l2_eviction_method_name(L2EvictionMethod method) {
    return (method == L2EvictionMethod::CleanRead) ? "clean_read" : "dirty_write";
}

static unsigned int compute_clean_grid(const cudaDeviceProp& prop, size_t flush_bytes) {
    constexpr uint64_t kBlock = 256ULL;
    uint64_t n_words = static_cast<uint64_t>(flush_bytes / sizeof(uint32_t));
    uint64_t n_vec = n_words / 4ULL;
    uint64_t work_items = (n_vec > 0ULL) ? n_vec : std::max<uint64_t>(1ULL, static_cast<uint64_t>(flush_bytes));
    uint64_t needed_blocks = (work_items + kBlock - 1ULL) / kBlock;
    uint64_t sm_blocks = prop.multiProcessorCount > 0
                             ? static_cast<uint64_t>(prop.multiProcessorCount) * 4ULL
                             : 256ULL;
    uint64_t cap = std::max<uint64_t>(64ULL, std::min<uint64_t>(1024ULL, sm_blocks));
    uint64_t grid = std::max<uint64_t>(1ULL, std::min<uint64_t>(needed_blocks, cap));
    return static_cast<unsigned int>(grid);
}

static void init_clean_l2_buffer(uint32_t* d_flush, size_t flush_bytes, unsigned int grid, cudaStream_t stream) {
    cuda_xray_generic_l2_clean_init_kernel<<<grid, 256u, 0, stream>>>(d_flush, flush_bytes);
    CUDA_RT_CHECK(cudaGetLastError());
}

static void run_l2_clean_read(
    const uint32_t* d_flush,
    size_t flush_bytes,
    uint32_t salt,
    unsigned int grid,
    unsigned long long* d_warp_partials,
    int accumulate,
    cudaStream_t stream) {
    cuda_xray_generic_l2_clean_read_kernel<<<grid, 256u, 0, stream>>>(
        d_flush, flush_bytes, salt, d_warp_partials, accumulate);
    CUDA_RT_CHECK(cudaGetLastError());
}

static void run_l2_flush(uint32_t* d_flush, size_t flush_bytes, uint32_t salt, cudaStream_t stream) {
    size_t n_words = flush_bytes / sizeof(uint32_t);
    constexpr uint64_t kBlock = 256ULL;
    uint64_t blocks = (static_cast<uint64_t>(n_words) + kBlock - 1ULL) / kBlock;
    unsigned int grid = static_cast<unsigned int>(std::max<uint64_t>(1ULL, std::min<uint64_t>(blocks, 65535ULL)));
    cuda_xray_generic_l2_flush_kernel<<<grid, static_cast<unsigned int>(kBlock), 0, stream>>>(d_flush, n_words, salt);
    CUDA_RT_CHECK(cudaGetLastError());
}

static int cmd_device_info(int device_id, const std::string& exe_sha) {
    int count = 0;
    CUDA_RT_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"no matching CUDA device\"}\n");
        return 2;
    }
    int driver_ver = 0, runtime_ver = 0;
    CUDA_RT_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_RT_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    cudaDeviceProp p0{};
    CUDA_RT_CHECK(cudaGetDeviceProperties(&p0, device_id));
    std::string p0_name = json_escape(p0.name);
    std::string p0_uuid = format_cuda_uuid(p0.uuid);
    std::printf(
        "{\"ok\":true,\"device_count\":%d,\"selected_device\":%d,"
        "\"index\":%d,\"name\":\"%s\",\"uuid\":\"%s\",\"sm_arch\":\"sm_%d%d\","
        "\"compute_capability\":\"%d.%d\",\"sm_count\":%d,\"l2_cache_bytes\":%d,"
        "\"l2_cache_mib\":%.2f,\"total_global_mem_bytes\":%zu,"
        "\"driver_version\":%d,\"runtime_version\":%d",
        count, device_id, device_id, p0_name.c_str(), p0_uuid.c_str(),
        p0.major, p0.minor, p0.major, p0.minor, p0.multiProcessorCount,
        p0.l2CacheSize, static_cast<double>(p0.l2CacheSize) / (1024.0 * 1024.0),
        p0.totalGlobalMem, driver_ver, runtime_ver);
    if (!exe_sha.empty()) {
        std::printf(",\"binary_sha256\":\"%s\"", exe_sha.c_str());
    }
    std::printf(",\"devices\":[");
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop{};
        CUDA_RT_CHECK(cudaGetDeviceProperties(&prop, d));
        std::string nm = json_escape(prop.name);
        std::string uu = format_cuda_uuid(prop.uuid);
        std::printf(
            "%s{\"index\":%d,\"name\":\"%s\",\"uuid\":\"%s\",\"sm_arch\":\"sm_%d%d\","
            "\"compute_capability\":\"%d.%d\",\"sm_count\":%d,\"l2_cache_bytes\":%d,"
            "\"l2_cache_mib\":%.2f,\"total_global_mem_bytes\":%zu,"
            "\"regs_per_multiprocessor\":%d,\"max_threads_per_sm\":%d,"
            "\"shared_mem_per_block_bytes\":%zu,\"shared_mem_per_block_optin_bytes\":%zu,"
            "\"shared_mem_per_sm_bytes\":%zu,\"integrated_unified\":%s,"
            "\"driver_version\":%d,\"runtime_version\":%d}",
            (d == 0 ? "" : ","), d, nm.c_str(), uu.c_str(),
            prop.major, prop.minor, prop.major, prop.minor, prop.multiProcessorCount,
            prop.l2CacheSize, static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
            prop.totalGlobalMem, prop.regsPerMultiprocessor, prop.maxThreadsPerMultiProcessor,
            prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor,
            prop.integrated ? "true" : "false", driver_ver, runtime_ver);
    }
    std::printf("]}\n");
    return 0;
}

// --------------------------------------------------------------------------- Kernel Argument Descriptor

struct KernelArg {
    bool is_buffer = false;
    std::string name;
    std::string role;   // "input" | "output" | "inout"
    std::string dtype;
    std::string init;   // "prng" | "zeros" | "file" | "poison"
    std::string file_path;
    bool file_exists = false;
    size_t file_size_bytes = 0;
    uint64_t elements = 0;
    size_t payload_bytes = 0;
    size_t canary_bytes = 0;
    uint64_t seed = 1337;
    bool scaled_with_n = false;

    // Device & host backing storage
    uint8_t* d_alloc = nullptr;
    void* d_payload_ptr = nullptr;  // passed to cuLaunchKernel
    std::vector<uint8_t> h_initial;
    std::vector<uint8_t> h_after;

    // Scalar storage (8-byte aligned union) & display metadata
    alignas(8) uint8_t scalar_bytes[8]{};
    bool scalar_is_int = false;
    int64_t scalar_ival = 0;
    double scalar_nval = 0.0;
};

static bool parse_strict_i64(const std::string& raw, int64_t& out) {
    if (raw.empty()) return false;
    char* endp = nullptr;
    errno = 0;
    long long v = std::strtoll(raw.c_str(), &endp, 10);
    if (errno != 0 || endp != raw.c_str() + raw.size()) return false;
    out = static_cast<int64_t>(v);
    return true;
}

static bool parse_numeric_str(const std::string& raw, JsonVal& out) {
    if (raw.empty()) return false;
    int64_t iv = 0;
    if (parse_strict_i64(raw, iv)) {
        out.type = JsonVal::Type::Number;
        out.is_int = true;
        out.ival = iv;
        out.nval = static_cast<double>(iv);
        return true;
    }
    char* endp = nullptr;
    errno = 0;
    double dv = std::strtod(raw.c_str(), &endp);
    if (errno != 0 || endp != raw.c_str() + raw.size() || !std::isfinite(dv)) return false;
    out.type = JsonVal::Type::Number;
    out.is_int = false;
    out.nval = dv;
    return true;
}

static bool parse_dim3_str(const std::string& raw, unsigned int out[3]) {
    out[0] = 1; out[1] = 1; out[2] = 1;
    if (raw.empty()) return false;
    char sep = (raw.find(',') != std::string::npos) ? ',' : ((raw.find('x') != std::string::npos) ? 'x' : ',');
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= raw.size()) {
        size_t pos = raw.find(sep, start);
        if (pos == std::string::npos) {
            parts.push_back(raw.substr(start));
            break;
        }
        parts.push_back(raw.substr(start, pos - start));
        start = pos + 1;
    }
    if (parts.empty() || parts.size() > 3) return false;
    for (size_t i = 0; i < parts.size(); ++i) {
        int64_t v = 0;
        if (!parse_strict_i64(parts[i], v) || v <= 0 || v > static_cast<int64_t>(std::numeric_limits<unsigned int>::max())) {
            return false;
        }
        out[i] = static_cast<unsigned int>(v);
    }
    return true;
}

static bool parse_dim3(const JsonVal* arr, unsigned int out[3]) {
    out[0] = 1; out[1] = 1; out[2] = 1;
    if (!arr || !arr->is_array() || arr->arr.empty() || arr->arr.size() > 3) return false;
    for (size_t i = 0; i < arr->arr.size(); ++i) {
        if (!arr->arr[i].is_number()) return false;
        int64_t v = arr->arr[i].is_int ? arr->arr[i].ival : static_cast<int64_t>(arr->arr[i].nval);
        if (v <= 0 || v > static_cast<int64_t>(std::numeric_limits<unsigned int>::max())) return false;
        out[i] = static_cast<unsigned int>(v);
    }
    return true;
}

static bool pack_scalar(KernelArg& ka, const JsonVal& v, std::string& err) {
    if (!v.is_number()) { err = "scalar value must be numeric for arg " + ka.name; return false; }
    ka.scalar_is_int = v.is_int;
    ka.scalar_ival = v.is_int ? v.ival : static_cast<int64_t>(v.nval);
    ka.scalar_nval = v.nval;
    const std::string& dt = ka.dtype;
    if (dt == "i32" || dt == "int32") {
        int32_t x = static_cast<int32_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = x;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "u32" || dt == "uint32") {
        uint32_t x = static_cast<uint32_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = static_cast<int64_t>(x);
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "i64" || dt == "int64") {
        int64_t x = v.is_int ? v.ival : static_cast<int64_t>(v.nval);
        ka.scalar_is_int = true;
        ka.scalar_ival = x;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "u64" || dt == "uint64" || dt == "size_t") {
        uint64_t x = static_cast<uint64_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = static_cast<int64_t>(x);
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "f32" || dt == "float32") {
        float x = static_cast<float>(v.nval);
        ka.scalar_is_int = false;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "f64" || dt == "float64") {
        double x = v.nval;
        ka.scalar_is_int = false;
        ka.scalar_nval = x;
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "i16" || dt == "int16") {
        int16_t x = static_cast<int16_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = x;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "u16" || dt == "uint16") {
        uint16_t x = static_cast<uint16_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = x;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "i8" || dt == "int8") {
        int8_t x = static_cast<int8_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = x;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else if (dt == "u8" || dt == "uint8") {
        uint8_t x = static_cast<uint8_t>(v.is_int ? v.ival : static_cast<int64_t>(v.nval));
        ka.scalar_is_int = true;
        ka.scalar_ival = x;
        ka.scalar_nval = static_cast<double>(x);
        std::memcpy(ka.scalar_bytes, &x, sizeof(x));
    } else {
        err = "unsupported scalar dtype: " + dt;
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    std::string mode = "bench";
    bool validate_spec_only = false;
    std::string spec_path;
    std::string variant_override;
    std::string slot_id;
    std::string run_nonce;
    std::string output_file_override;
    std::string input_a_override;
    std::string input_b_override;
    std::map<std::string, std::string> input_overrides;
    std::map<std::string, JsonVal> scalar_overrides;
    int device_override = -1;
    int64_t warmup_override = -1;
    int64_t iters_override = -1;
    int64_t l2_flush_bytes_override = -1;
    int64_t canary_bytes_override = -1;
    bool has_n_override = false;
    uint64_t n_override = 0;
    bool has_grid_override = false;
    unsigned int grid_override[3] = {1, 1, 1};
    bool has_block_override = false;
    unsigned int block_override[3] = {1, 1, 1};
    bool has_smem_override = false;
    unsigned int smem_override = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"missing value for %s\"}\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--device-info") {
            mode = "device-info";
        } else if (arg == "--validate-spec") {
            validate_spec_only = true;
        } else if (arg == "--mode") {
            mode = next_val("--mode");
        } else if (arg == "--spec") {
            spec_path = next_val("--spec");
        } else if (arg == "--variant") {
            variant_override = next_val("--variant");
        } else if (arg == "--slot") {
            slot_id = next_val("--slot");
        } else if (arg == "--run-nonce") {
            run_nonce = next_val("--run-nonce");
        } else if (arg == "--device") {
            device_override = std::atoi(next_val("--device").c_str());
        } else if (arg == "--warmup") {
            warmup_override = std::atoll(next_val("--warmup").c_str());
        } else if (arg == "--iters") {
            iters_override = std::atoll(next_val("--iters").c_str());
        } else if (arg == "--l2-flush-mib") {
            l2_flush_bytes_override = std::atoll(next_val("--l2-flush-mib").c_str()) * 1024LL * 1024LL;
        } else if (arg == "--l2-flush-bytes") {
            l2_flush_bytes_override = std::atoll(next_val("--l2-flush-bytes").c_str());
        } else if (arg == "--canary-bytes") {
            canary_bytes_override = std::atoll(next_val("--canary-bytes").c_str());
        } else if (arg == "--n") {
            std::string raw_n = next_val("--n");
            int64_t nv = 0;
            if (!parse_strict_i64(raw_n, nv) || nv <= 0) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--n must be a positive integer, got: %s\"}\n", json_escape(raw_n).c_str());
                return 2;
            }
            has_n_override = true;
            n_override = static_cast<uint64_t>(nv);
        } else if (arg == "--grid") {
            std::string raw_g = next_val("--grid");
            if (!parse_dim3_str(raw_g, grid_override)) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--grid must be positive gx[,gy[,gz]], got: %s\"}\n", json_escape(raw_g).c_str());
                return 2;
            }
            has_grid_override = true;
        } else if (arg == "--block") {
            std::string raw_b = next_val("--block");
            if (!parse_dim3_str(raw_b, block_override)) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--block must be positive bx[,by[,bz]], got: %s\"}\n", json_escape(raw_b).c_str());
                return 2;
            }
            has_block_override = true;
        } else if (arg == "--smem") {
            std::string raw_s = next_val("--smem");
            int64_t sv = 0;
            if (!parse_strict_i64(raw_s, sv) || sv < 0 || sv > static_cast<int64_t>(std::numeric_limits<unsigned int>::max())) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--smem must be a non-negative integer, got: %s\"}\n", json_escape(raw_s).c_str());
                return 2;
            }
            has_smem_override = true;
            smem_override = static_cast<unsigned int>(sv);
        } else if (arg == "--set-arg") {
            std::string kv = next_val("--set-arg");
            size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= kv.size()) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--set-arg must be name=value\"}\n");
                return 2;
            }
            JsonVal parsed_num;
            if (!parse_numeric_str(kv.substr(eq + 1), parsed_num)) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--set-arg value must be numeric: %s\"}\n", json_escape(kv).c_str());
                return 2;
            }
            scalar_overrides[kv.substr(0, eq)] = parsed_num;
        } else if (arg == "--output-file" || arg == "--output" || arg == "--out") {
            output_file_override = next_val(arg.c_str());
        } else if (arg == "--input-a") {
            input_a_override = next_val("--input-a");
        } else if (arg == "--input-b") {
            input_b_override = next_val("--input-b");
        } else if (arg == "--input") {
            std::string kv = next_val("--input");
            size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"--input must be name=path\"}\n");
                return 2;
            }
            input_overrides[kv.substr(0, eq)] = kv.substr(eq + 1);
        } else {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"unknown argument: %s\"}\n", json_escape(arg).c_str());
            return 2;
        }
    }

    L2EvictionMethod eviction_method = L2EvictionMethod::DirtyWrite;
    std::string raw_eviction_method;
    if (!parse_l2_eviction_method(eviction_method, raw_eviction_method)) {
        std::fprintf(
            stderr,
            "{\"ok\":false,\"error\":\"invalid CUDA_XRAY_L2_EVICTION_METHOD '%s' (expected 'dirty_write' or 'clean_read')\"}\n",
            json_escape(raw_eviction_method).c_str());
        return 2;
    }

    std::string exe_sha = self_exe_sha256(argc > 0 ? argv[0] : nullptr);
    if (mode == "device-info") {
        return cmd_device_info(device_override >= 0 ? device_override : 0, exe_sha);
    }
    if (mode != "diff" && mode != "bench") {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"unsupported mode: %s\"}\n", json_escape(mode).c_str());
        return 2;
    }
    if (spec_path.empty()) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"--spec <runner_spec.json> is required\"}\n");
        return 2;
    }

    std::vector<uint8_t> spec_raw;
    if (!read_file_bytes(spec_path, spec_raw)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed to read spec file: %s\"}\n", json_escape(spec_path).c_str());
        return 2;
    }
    std::string spec_text(reinterpret_cast<const char*>(spec_raw.data()), spec_raw.size());
    JsonVal spec;
    std::string perr;
    JsonParser parser(spec_text);
    if (!parser.parse(spec, perr) || !spec.is_object()) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid spec JSON: %s\"}\n", json_escape(perr).c_str());
        return 2;
    }

    std::string module_path = spec.get_string("module_path");
    std::string kernel_name = spec.get_string("kernel");
    std::string variant_lbl = !variant_override.empty() ? variant_override : spec.get_string("variant", "default");
    if (module_path.empty() || kernel_name.empty()) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"spec requires non-empty 'module_path' and 'kernel'\"}\n");
        return 2;
    }

    unsigned int block[3] = {1, 1, 1};
    if (has_block_override) {
        block[0] = block_override[0]; block[1] = block_override[1]; block[2] = block_override[2];
    } else if (!parse_dim3(spec.get("block"), block)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"spec requires valid positive 'block' array (or --block override)\"}\n");
        return 2;
    }

    unsigned int shared_mem_bytes = has_smem_override
                                        ? smem_override
                                        : static_cast<unsigned int>(spec.get_u64("shared_mem_bytes", 0));
    int device_id = device_override >= 0 ? device_override : static_cast<int>(spec.get_i64("device", 0));
    uint64_t warmup_iters = warmup_override > 0 ? static_cast<uint64_t>(warmup_override)
                                                : std::max<uint64_t>(1, spec.get_u64("warmup_iters", 5));
    uint64_t iters = iters_override > 0 ? static_cast<uint64_t>(iters_override)
                                        : std::max<uint64_t>(1, spec.get_u64("iters", 20));
    uint64_t req_l2_bytes = l2_flush_bytes_override > 0
                                ? static_cast<uint64_t>(l2_flush_bytes_override)
                                : spec.get_u64("l2_flush_bytes", 160ULL * 1024ULL * 1024ULL);
    size_t default_canary = canary_bytes_override >= 0
                                ? static_cast<size_t>(canary_bytes_override)
                                : static_cast<size_t>(spec.get_u64("canary_bytes", 256));
    if (mode == "diff" && (default_canary < 32 || (default_canary % 16) != 0)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"canary_bytes must be >= 32 and 16-byte aligned\"}\n");
        return 2;
    }

    if (slot_id.empty()) {
        if (const char* es = std::getenv("CUDA_XRAY_SLOT")) slot_id = es;
    }
    if (run_nonce.empty()) {
        if (const char* en = std::getenv("CUDA_XRAY_RUN_NONCE")) run_nonce = en;
    }

    // Parse & resolve typed kernel args BEFORE touching CUDA so --validate-spec is 100% CPU-only
    const JsonVal* args_json = spec.get("args");
    if (!args_json || !args_json->is_array()) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"spec requires 'args' array\"}\n");
        return 2;
    }

    // Resolve convenience --input-a / --input-b mappings cleanly against input buffers
    std::vector<std::string> input_buf_names;
    for (size_t i = 0; i < args_json->arr.size(); ++i) {
        const JsonVal& aj = args_json->arr[i];
        if (!aj.is_object()) continue;
        std::string kind = aj.get_string("kind", "buffer");
        std::string role = aj.get_string("role", "input");
        if ((kind == "buffer" || kind == "tensor") && role != "output") {
            input_buf_names.push_back(aj.get_string("name", "arg_" + std::to_string(i)));
        }
    }
    auto bind_convenience_input = [&](const std::string& path, const char* pref_lower, const char* pref_upper, size_t fallback_idx, const char* flag_name) -> bool {
        if (path.empty()) return true;
        std::string target;
        for (const auto& nm : input_buf_names) {
            if (nm == pref_lower || nm == pref_upper) {
                target = nm;
                break;
            }
        }
        if (target.empty() && fallback_idx < input_buf_names.size()) {
            target = input_buf_names[fallback_idx];
        }
        if (target.empty()) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s provided but spec has no matching input buffer\"}\n", flag_name);
            return false;
        }
        if (!input_overrides.count(target)) {
            input_overrides[target] = path;
        }
        return true;
    };
    if (!bind_convenience_input(input_a_override, "a", "A", 0, "--input-a")) return 2;
    if (!bind_convenience_input(input_b_override, "b", "B", 1, "--input-b")) return 2;

    std::vector<KernelArg> kargs;
    kargs.reserve(args_json->arr.size());
    int primary_output_idx = -1;
    std::map<std::string, bool> matched_input_overrides;
    std::map<std::string, bool> matched_scalar_overrides;
    uint64_t inferred_n = has_n_override ? n_override : spec.get_u64("n", 0);

    for (size_t i = 0; i < args_json->arr.size(); ++i) {
        const JsonVal& aj = args_json->arr[i];
        if (!aj.is_object()) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"args[%zu] must be an object\"}\n", i);
            return 2;
        }
        KernelArg ka;
        ka.name = aj.get_string("name", "arg_" + std::to_string(i));
        std::string kind = aj.get_string("kind", "buffer");
        ka.dtype = aj.get_string("dtype", "f32");
        if (kind == "scalar") {
            ka.is_buffer = false;
            JsonVal eff_val;
            bool have_val = false;
            if (scalar_overrides.count(ka.name)) {
                eff_val = scalar_overrides[ka.name];
                matched_scalar_overrides[ka.name] = true;
                have_val = true;
            } else {
                const JsonVal* scale_field = aj.get("scale_with_n");
                bool scale_scalar = (scale_field && scale_field->type == JsonVal::Type::Bool)
                                        ? scale_field->bval
                                        : (ka.name == "n" || ka.name == "N");
                if (has_n_override && scale_scalar) {
                    eff_val.type = JsonVal::Type::Number;
                    eff_val.is_int = true;
                    eff_val.ival = static_cast<int64_t>(n_override);
                    eff_val.nval = static_cast<double>(n_override);
                    ka.scaled_with_n = true;
                    have_val = true;
                } else if (const JsonVal* vv = aj.get("value")) {
                    eff_val = *vv;
                    have_val = true;
                }
            }
            std::string serr;
            if (!have_val || !pack_scalar(ka, eff_val, serr)) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n",
                             json_escape(have_val ? serr : ("missing scalar value for arg " + ka.name)).c_str());
                return 2;
            }
        } else if (kind == "buffer" || kind == "tensor") {
            ka.is_buffer = true;
            ka.role = aj.get_string("role", "input");
            ka.init = aj.get_string("init", ka.role == "output" ? "poison" : "prng");
            ka.file_path = aj.get_string("path", aj.get_string("output_file", ""));
            ka.seed = aj.get_u64("seed", 1337ULL + static_cast<uint64_t>(i) * 17ULL);
            if (input_overrides.count(ka.name)) {
                ka.file_path = input_overrides[ka.name];
                ka.init = "file";
                matched_input_overrides[ka.name] = true;
            }
            if (ka.role == "output" && !output_file_override.empty() && primary_output_idx < 0) {
                ka.file_path = output_file_override;
            }
            size_t es = dtype_size_bytes(ka.dtype);
            if (es == 0) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"unsupported dtype '%s' on arg '%s'\"}\n",
                             json_escape(ka.dtype).c_str(), json_escape(ka.name).c_str());
                return 2;
            }
            const JsonVal* scale_field = aj.get("scale_with_n");
            bool has_explicit_bytes = (aj.get("bytes") != nullptr);
            bool has_elements_field = (aj.get("elements") != nullptr);
            bool scale_buf = (scale_field && scale_field->type == JsonVal::Type::Bool)
                                 ? scale_field->bval
                                 : (has_elements_field && !has_explicit_bytes);
            uint64_t mult = std::max<uint64_t>(1, aj.get_u64("scale_multiplier", 1));
            uint64_t elems = aj.get_u64("elements", 0);
            uint64_t nbytes = 0;
            if (has_n_override && scale_buf) {
                elems = n_override * mult;
                nbytes = elems * static_cast<uint64_t>(es);
                ka.scaled_with_n = true;
            } else {
                nbytes = aj.get_u64("bytes", elems * static_cast<uint64_t>(es));
                elems = elems > 0 ? elems : (nbytes / es);
            }
            if (nbytes == 0) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"buffer arg '%s' must have positive elements/bytes\"}\n",
                             json_escape(ka.name).c_str());
                return 2;
            }
            ka.payload_bytes = static_cast<size_t>(nbytes);
            ka.elements = elems;
            if (inferred_n == 0 && (ka.role == "output" || scale_buf)) {
                inferred_n = elems;
            }
            bool guarded = (ka.role == "output");
            ka.canary_bytes = guarded ? static_cast<size_t>(aj.get_u64("canary_bytes", default_canary)) : 0;
            size_t total_bytes = ka.payload_bytes + 2 * ka.canary_bytes;

            ka.h_initial.assign(total_bytes, 0);
            if (guarded) {
                bool loaded_guarded = false;
                if (!ka.file_path.empty()) {
                    std::vector<uint8_t> existing;
                    if (read_file_bytes(ka.file_path, existing)) {
                        ka.file_exists = true;
                        ka.file_size_bytes = existing.size();
                        if (mode == "diff" && existing.size() == total_bytes) {
                            ka.h_initial = std::move(existing);
                            loaded_guarded = true;
                        }
                    }
                }
                if (!loaded_guarded) {
                    fill_canary_words(ka.h_initial.data(), ka.canary_bytes, kLeadingCanary);
                    fill_canary_words(ka.h_initial.data() + ka.canary_bytes + ka.payload_bytes, ka.canary_bytes, kTrailingCanary);
                    if (ka.init == "zeros") {
                        std::memset(ka.h_initial.data() + ka.canary_bytes, 0, ka.payload_bytes);
                    } else {
                        fill_poison_payload(ka.h_initial.data() + ka.canary_bytes, ka.payload_bytes, ka.dtype);
                    }
                }
                if (primary_output_idx < 0) primary_output_idx = static_cast<int>(i);
            } else {
                if (ka.init == "file" && !ka.file_path.empty()) {
                    std::vector<uint8_t> fb;
                    if (!read_file_bytes(ka.file_path, fb)) {
                        std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed reading input file for '%s': %s\"}\n",
                                     json_escape(ka.name).c_str(), json_escape(ka.file_path).c_str());
                        return 2;
                    }
                    ka.file_exists = true;
                    ka.file_size_bytes = fb.size();
                    if (fb.size() != ka.payload_bytes) {
                        std::fprintf(stderr,
                                     "{\"ok\":false,\"error\":\"input file size mismatch for '%s': got %zu bytes, expected %zu bytes\"}\n",
                                     json_escape(ka.name).c_str(), fb.size(), ka.payload_bytes);
                        return 2;
                    }
                    ka.h_initial = std::move(fb);
                } else if (ka.init == "zeros") {
                    std::fill(ka.h_initial.begin(), ka.h_initial.end(), 0);
                } else {
                    fill_deterministic_prng(ka.h_initial, ka.dtype, ka.seed);
                }
            }
        } else {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"unknown arg kind '%s'\"}\n", json_escape(kind).c_str());
            return 2;
        }
        kargs.push_back(std::move(ka));
    }

    for (const auto& kv : input_overrides) {
        if (!matched_input_overrides.count(kv.first)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"--input target '%s' did not match any buffer arg in spec\"}\n",
                         json_escape(kv.first).c_str());
            return 2;
        }
    }
    for (const auto& kv : scalar_overrides) {
        if (!matched_scalar_overrides.count(kv.first)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"--set-arg target '%s' did not match any scalar arg in spec\"}\n",
                         json_escape(kv.first).c_str());
            return 2;
        }
    }

    // Resolve launch grid (supports explicit --grid, "grid_mode": "auto_1d", "grid": "auto", or fixed [gx, gy, gz])
    unsigned int grid[3] = {1, 1, 1};
    const JsonVal* grid_val = spec.get("grid");
    std::string grid_mode = spec.get_string("grid_mode", "");
    bool auto_1d = (grid_mode == "auto_1d") ||
                   (grid_val && grid_val->type == JsonVal::Type::String &&
                    (grid_val->sval == "auto" || grid_val->sval == "auto_1d"));
    if (has_grid_override) {
        grid[0] = grid_override[0]; grid[1] = grid_override[1]; grid[2] = grid_override[2];
    } else if (auto_1d) {
        uint64_t eff_n = inferred_n;
        if (eff_n == 0 && primary_output_idx >= 0) {
            eff_n = kargs[static_cast<size_t>(primary_output_idx)].elements;
        }
        if (eff_n == 0) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"auto_1d grid requires positive --n or buffer elements\"}\n");
            return 2;
        }
        uint64_t gx = (eff_n + static_cast<uint64_t>(block[0]) - 1ULL) / static_cast<uint64_t>(block[0]);
        if (gx == 0 || gx > static_cast<uint64_t>(std::numeric_limits<unsigned int>::max())) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"computed auto_1d grid.x out of range\"}\n");
            return 2;
        }
        grid[0] = static_cast<unsigned int>(gx);
        grid[1] = 1;
        grid[2] = 1;
    } else if (!parse_dim3(grid_val, grid)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"spec requires valid positive 'grid' array, 'grid': 'auto', or 'grid_mode': 'auto_1d'\"}\n");
        return 2;
    }

    // CPU-only --validate-spec dry-run exits cleanly BEFORE touching CUDA driver/runtime!
    if (validate_spec_only) {
        std::vector<uint8_t> probe_mod;
        bool mod_exists = read_file_bytes(module_path, probe_mod) && !probe_mod.empty();
        std::string mod_sha = mod_exists ? sha256_bytes_hex(probe_mod.data(), probe_mod.size()) : "";
        std::printf(
            "{\"ok\":true,\"mode\":\"validate-spec\",\"requested_mode\":\"%s\",\"spec_path\":\"%s\","
            "\"variant\":\"%s\",\"kernel\":\"%s\",\"module_path\":\"%s\",\"module_exists\":%s,"
            "\"module_sha256\":\"%s\",\"device\":%d,\"n\":%llu,"
            "\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"shared_mem_bytes\":%u,"
            "\"warmup_iters\":%llu,\"iters\":%llu,\"l2_flush_bytes\":%llu,\"l2_eviction_method\":\"%s\",\"canary_bytes\":%zu,\"args\":[",
            json_escape(mode).c_str(), json_escape(spec_path).c_str(),
            json_escape(variant_lbl).c_str(), json_escape(kernel_name).c_str(),
            json_escape(module_path).c_str(), mod_exists ? "true" : "false",
            mod_sha.c_str(), device_id, static_cast<unsigned long long>(inferred_n),
            grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_mem_bytes,
            static_cast<unsigned long long>(warmup_iters), static_cast<unsigned long long>(iters),
            static_cast<unsigned long long>(req_l2_bytes), l2_eviction_method_name(eviction_method), default_canary);
        for (size_t i = 0; i < kargs.size(); ++i) {
            const auto& ka = kargs[i];
            if (i > 0) std::printf(",");
            if (ka.is_buffer) {
                std::printf(
                    "{\"name\":\"%s\",\"kind\":\"buffer\",\"role\":\"%s\",\"dtype\":\"%s\","
                    "\"elements\":%llu,\"payload_bytes\":%zu,\"canary_bytes\":%zu,\"total_bytes\":%zu,"
                    "\"scaled_with_n\":%s,\"init\":\"%s\",\"file_path\":\"%s\",\"file_exists\":%s,\"file_size_bytes\":%zu}",
                    json_escape(ka.name).c_str(), json_escape(ka.role).c_str(), json_escape(ka.dtype).c_str(),
                    static_cast<unsigned long long>(ka.elements), ka.payload_bytes, ka.canary_bytes,
                    ka.payload_bytes + 2 * ka.canary_bytes, ka.scaled_with_n ? "true" : "false",
                    json_escape(ka.init).c_str(), json_escape(ka.file_path).c_str(),
                    ka.file_exists ? "true" : "false", ka.file_size_bytes);
            } else {
                std::printf(
                    "{\"name\":\"%s\",\"kind\":\"scalar\",\"dtype\":\"%s\",\"scaled_with_n\":%s,\"value\":",
                    json_escape(ka.name).c_str(), json_escape(ka.dtype).c_str(),
                    ka.scaled_with_n ? "true" : "false");
                if (ka.scalar_is_int) {
                    std::printf("%lld}", static_cast<long long>(ka.scalar_ival));
                } else {
                    std::printf("%.17g}", ka.scalar_nval);
                }
            }
        }
        std::printf("]}\n");
        return 0;
    }

    // Load module bytes (.cubin or .ptx) and compute binary_sha256
    std::vector<uint8_t> mod_bytes;
    if (!read_file_bytes(module_path, mod_bytes) || mod_bytes.empty()) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed to read module_path: %s\"}\n", json_escape(module_path).c_str());
        return 2;
    }
    std::string module_sha = sha256_bytes_hex(mod_bytes.data(), mod_bytes.size());
    std::string binary_sha = !module_sha.empty() ? module_sha : exe_sha;
    // Append null byte for PTX text modules (harmless for cubin binary images)
    if (module_path.size() >= 4 && module_path.substr(module_path.size() - 4) == ".ptx") {
        mod_bytes.push_back(0);
    }

    // Initialize runtime context & Driver API
    int dev_count = 0;
    CUDA_RT_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0 || device_id < 0 || device_id >= dev_count) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid CUDA device index %d\"}\n", device_id);
        return 2;
    }
    CUDA_RT_CHECK(cudaSetDevice(device_id));
    CUDA_RT_CHECK(cudaFree(nullptr));  // Establish primary CUDA context before Driver API calls
    cudaDeviceProp prop{};
    CUDA_RT_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::string dev_name = json_escape(prop.name);
    std::string dev_uuid = format_cuda_uuid(prop.uuid);

    DriverApi drv;
    std::string derr;
    if (!drv.load(derr)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"%s\"}\n", json_escape(derr).c_str());
        return 2;
    }
    CUresult cu_rc = drv.cuInit(0);
    if (cu_rc != CUDA_SUCCESS) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"cuInit failed: %s\"}\n", drv.error_string(cu_rc).c_str());
        return 2;
    }
    CUmodule cu_mod = nullptr;
    cu_rc = drv.cuModuleLoadData(&cu_mod, mod_bytes.data());
    if (cu_rc != CUDA_SUCCESS) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"cuModuleLoadData failed: %s\"}\n", drv.error_string(cu_rc).c_str());
        return 2;
    }
    CUfunction cu_fn = nullptr;
    cu_rc = drv.cuModuleGetFunction(&cu_fn, cu_mod, kernel_name.c_str());
    if (cu_rc != CUDA_SUCCESS) {
        drv.cuModuleUnload(cu_mod);
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"cuModuleGetFunction(%s) failed: %s\"}\n",
                     json_escape(kernel_name).c_str(), drv.error_string(cu_rc).c_str());
        return 2;
    }

    // Allocate & upload prepared host buffers to GPU device memory
    for (auto& ka : kargs) {
        if (!ka.is_buffer) continue;
        size_t total_bytes = ka.h_initial.size();
        CUDA_RT_CHECK(cudaMalloc(&ka.d_alloc, total_bytes));
        CUDA_RT_CHECK(cudaMemcpy(ka.d_alloc, ka.h_initial.data(), total_bytes, cudaMemcpyHostToDevice));
        ka.d_payload_ptr = static_cast<void*>(ka.d_alloc + ka.canary_bytes);
    }

    std::vector<void*> launch_params;
    launch_params.reserve(kargs.size());
    for (auto& ka : kargs) {
        if (ka.is_buffer) {
            launch_params.push_back(&ka.d_payload_ptr);
        } else {
            launch_params.push_back(ka.scalar_bytes);
        }
    }

    auto cleanup = [&]() {
        for (auto& ka : kargs) {
            if (ka.d_alloc) {
                cudaFree(ka.d_alloc);
                ka.d_alloc = nullptr;
            }
        }
        drv.cuModuleUnload(cu_mod);
    };

    if (mode == "diff") {
        cu_rc = drv.cuLaunchKernel(
            cu_fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            shared_mem_bytes, nullptr, launch_params.data(), nullptr);
        if (cu_rc != CUDA_SUCCESS) {
            std::string msg = drv.error_string(cu_rc);
            cleanup();
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"cuLaunchKernel failed: %s\"}\n", json_escape(msg).c_str());
            return 2;
        }
        CUDA_RT_CHECK(cudaDeviceSynchronize());

        bool lead_ok = true, trail_ok = true, inputs_immutable = true;
        size_t poison_left = 0;
        std::string out_sha;
        std::string out_dtype = "f32";
        uint64_t out_elems = 0;
        size_t out_bytes = 0;
        size_t out_canary = default_canary;

        for (size_t i = 0; i < kargs.size(); ++i) {
            auto& ka = kargs[i];
            if (!ka.is_buffer) continue;
            ka.h_after.resize(ka.h_initial.size());
            CUDA_RT_CHECK(cudaMemcpy(ka.h_after.data(), ka.d_alloc, ka.h_after.size(), cudaMemcpyDeviceToHost));
            if (ka.role == "input") {
                if (ka.h_after != ka.h_initial) inputs_immutable = false;
                if (!ka.file_path.empty() && ka.init == "file") {
                    write_file_bytes(ka.file_path, ka.h_after);
                }
            } else if (ka.role == "output") {
                bool l_ok = verify_canary_words(ka.h_after.data(), ka.canary_bytes, kLeadingCanary);
                bool t_ok = verify_canary_words(ka.h_after.data() + ka.canary_bytes + ka.payload_bytes, ka.canary_bytes, kTrailingCanary);
                size_t p_rem = count_poison_remaining(ka.h_after.data() + ka.canary_bytes, ka.payload_bytes, ka.dtype);
                lead_ok = lead_ok && l_ok;
                trail_ok = trail_ok && t_ok;
                poison_left += p_rem;
                if (static_cast<int>(i) == primary_output_idx) {
                    out_sha = sha256_bytes_hex(ka.h_after.data() + ka.canary_bytes, ka.payload_bytes);
                    out_dtype = ka.dtype;
                    out_elems = ka.elements;
                    out_bytes = ka.payload_bytes;
                    out_canary = ka.canary_bytes;
                }
                if (!ka.file_path.empty()) {
                    write_file_bytes(ka.file_path, ka.h_after);
                }
            }
        }
        cleanup();

        bool ok = lead_ok && trail_ok && poison_left == 0 && inputs_immutable;
        std::printf(
            "{\"ok\":%s,\"mode\":\"diff\",\"variant\":\"%s\",\"kernel\":\"%s\","
            "\"binary_sha256\":\"%s\",\"module_sha256\":\"%s\","
            "\"device\":\"%s\",\"device_index\":%d,\"device_uuid\":\"%s\",\"sm_arch\":\"sm_%d%d\","
            "\"dtype\":\"%s\",\"elements\":%llu,\"output_elements\":%llu,\"output_bytes\":%zu,"
            "\"canary_bytes\":%zu,\"leading_canary_ok\":%s,\"trailing_canary_ok\":%s,"
            "\"interior_poison_remaining\":%zu,\"inputs_immutable\":%s,\"output_sha256\":\"%s\"}\n",
            ok ? "true" : "false",
            json_escape(variant_lbl).c_str(), json_escape(kernel_name).c_str(),
            binary_sha.c_str(), module_sha.c_str(),
            dev_name.c_str(), device_id, dev_uuid.c_str(), prop.major, prop.minor,
            json_escape(out_dtype).c_str(),
            static_cast<unsigned long long>(out_elems), static_cast<unsigned long long>(out_elems),
            out_bytes, out_canary,
            lead_ok ? "true" : "false", trail_ok ? "true" : "false",
            poison_left, inputs_immutable ? "true" : "false", out_sha.c_str());
        return ok ? 0 : 2;
    }

    // Bench mode: cold-L2 flush + warm CUDA events
    size_t flush_bytes = compute_flush_bytes(prop, req_l2_bytes);
    uint32_t* d_flush = nullptr;
    CUDA_RT_CHECK(cudaMalloc(&d_flush, flush_bytes));

    cudaStream_t stream = nullptr;
    CUDA_RT_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_RT_CHECK(cudaEventCreate(&ev_start));
    CUDA_RT_CHECK(cudaEventCreate(&ev_stop));

    unsigned int clean_grid = 0;
    size_t clean_num_warps = 0;
    unsigned long long* d_evict_partials = nullptr;
    if (eviction_method == L2EvictionMethod::CleanRead) {
        clean_grid = compute_clean_grid(prop, flush_bytes);
        clean_num_warps = static_cast<size_t>(clean_grid) * 8ULL;
        CUDA_RT_CHECK(cudaMalloc(&d_evict_partials, clean_num_warps * sizeof(unsigned long long)));
        init_clean_l2_buffer(d_flush, flush_bytes, clean_grid, stream);
        run_l2_clean_read(d_flush, flush_bytes, 0x51a70001u, clean_grid, d_evict_partials, 0, stream);
        run_l2_clean_read(d_flush, flush_bytes, 0x51a70002u, clean_grid, d_evict_partials, 0, stream);
        CUDA_RT_CHECK(cudaStreamSynchronize(stream));
    }

    for (uint64_t w = 0; w < warmup_iters; ++w) {
        if (eviction_method == L2EvictionMethod::CleanRead) {
            run_l2_clean_read(
                d_flush, flush_bytes, static_cast<uint32_t>(w + 1ULL), clean_grid, d_evict_partials, 0, stream);
        } else {
            run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(w + 1ULL), stream);
        }
        cu_rc = drv.cuLaunchKernel(
            cu_fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            shared_mem_bytes, reinterpret_cast<CUstream>(stream), launch_params.data(), nullptr);
        if (cu_rc != CUDA_SUCCESS) {
            std::string msg = drv.error_string(cu_rc);
            if (d_evict_partials) cudaFree(d_evict_partials);
            cudaFree(d_flush);
            cleanup();
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"warmup cuLaunchKernel failed: %s\"}\n", json_escape(msg).c_str());
            return 2;
        }
    }
    CUDA_RT_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_ms;
    std::vector<double> samples_us;
    samples_ms.reserve(static_cast<size_t>(iters));
    samples_us.reserve(static_cast<size_t>(iters));

    double m_start = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    for (uint64_t it = 0; it < iters; ++it) {
        if (eviction_method == L2EvictionMethod::CleanRead) {
            run_l2_clean_read(
                d_flush, flush_bytes, static_cast<uint32_t>(0x1000ULL + it),
                clean_grid, d_evict_partials, (it == 0ULL) ? 0 : 1, stream);
        } else {
            run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(0x1000ULL + it), stream);
        }
        CUDA_RT_CHECK(cudaEventRecord(ev_start, stream));
        cu_rc = drv.cuLaunchKernel(
            cu_fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            shared_mem_bytes, reinterpret_cast<CUstream>(stream), launch_params.data(), nullptr);
        if (cu_rc != CUDA_SUCCESS) {
            std::string msg = drv.error_string(cu_rc);
            if (d_evict_partials) cudaFree(d_evict_partials);
            cudaFree(d_flush);
            cleanup();
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"bench cuLaunchKernel failed: %s\"}\n", json_escape(msg).c_str());
            return 2;
        }
        CUDA_RT_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_RT_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_RT_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples_ms.push_back(static_cast<double>(ms));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }
    double m_end = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();

    uint64_t l2_eviction_checksum = 0ULL;
    if (eviction_method == L2EvictionMethod::CleanRead) {
        std::vector<unsigned long long> h_partials(clean_num_warps, 0ULL);
        CUDA_RT_CHECK(cudaMemcpyAsync(
            h_partials.data(), d_evict_partials,
            clean_num_warps * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        CUDA_RT_CHECK(cudaStreamSynchronize(stream));
        for (unsigned long long v : h_partials) {
            l2_eviction_checksum += static_cast<uint64_t>(v);
        }
    }

    // Post-bench canary & output SHA-256 check on primary output buffer
    bool canary_ok = true;
    std::string out_sha;
    std::string out_dtype = "f32";
    uint64_t out_elems = 0;
    if (primary_output_idx >= 0) {
        auto& ka = kargs[static_cast<size_t>(primary_output_idx)];
        ka.h_after.resize(ka.h_initial.size());
        CUDA_RT_CHECK(cudaMemcpy(ka.h_after.data(), ka.d_alloc, ka.h_after.size(), cudaMemcpyDeviceToHost));
        bool l_ok = verify_canary_words(ka.h_after.data(), ka.canary_bytes, kLeadingCanary);
        bool t_ok = verify_canary_words(ka.h_after.data() + ka.canary_bytes + ka.payload_bytes, ka.canary_bytes, kTrailingCanary);
        canary_ok = l_ok && t_ok;
        out_sha = sha256_bytes_hex(ka.h_after.data() + ka.canary_bytes, ka.payload_bytes);
        out_dtype = ka.dtype;
        out_elems = ka.elements;
    }

    std::vector<double> sorted_us = samples_us;
    std::sort(sorted_us.begin(), sorted_us.end());
    double med_us = (sorted_us.size() % 2 == 1)
                        ? sorted_us[sorted_us.size() / 2]
                        : 0.5 * (sorted_us[sorted_us.size() / 2 - 1] + sorted_us[sorted_us.size() / 2]);

    CUDA_RT_CHECK(cudaEventDestroy(ev_start));
    CUDA_RT_CHECK(cudaEventDestroy(ev_stop));
    CUDA_RT_CHECK(cudaStreamDestroy(stream));
    if (d_evict_partials) {
        CUDA_RT_CHECK(cudaFree(d_evict_partials));
    }
    CUDA_RT_CHECK(cudaFree(d_flush));
    cleanup();

    std::printf(
        "{\"ok\":%s,\"mode\":\"bench\",\"variant\":\"%s\",\"kernel\":\"%s\","
        "\"binary_sha256\":\"%s\",\"module_sha256\":\"%s\","
        "\"sm_arch\":\"sm_%d%d\",\"device\":\"%s\",\"device_index\":%d,\"device_uuid\":\"%s\","
        "\"dtype\":\"%s\",\"output_elements\":%llu,\"warmup\":%llu,\"iters\":%llu,"
        "\"median_us\":%.4f,\"measurement_start_s\":%.6f,\"measurement_end_s\":%.6f,\"timestamp\":%.6f,"
        "\"l2_cache_bytes\":%d,\"l2_eviction_method\":\"%s\",\"l2_flushed_bytes\":%zu,\"canary_ok\":%s,\"output_sha256\":\"%s\"",
        canary_ok ? "true" : "false",
        json_escape(variant_lbl).c_str(), json_escape(kernel_name).c_str(),
        binary_sha.c_str(), module_sha.c_str(),
        prop.major, prop.minor, dev_name.c_str(), device_id, dev_uuid.c_str(),
        json_escape(out_dtype).c_str(), static_cast<unsigned long long>(out_elems),
        static_cast<unsigned long long>(warmup_iters), static_cast<unsigned long long>(iters),
        med_us, m_start, m_end, m_end, prop.l2CacheSize, l2_eviction_method_name(eviction_method), flush_bytes,
        canary_ok ? "true" : "false", out_sha.c_str());
    if (eviction_method == L2EvictionMethod::CleanRead) {
        std::printf(",\"l2_eviction_checksum\":%llu", static_cast<unsigned long long>(l2_eviction_checksum));
    }

    if (const JsonVal* shp = spec.get("shape"); shp && shp->is_object()) {
        std::printf(",\"shape\":{");
        bool first = true;
        for (const auto& kv : shp->obj) {
            if (kv.second.is_number() && kv.second.is_int) {
                std::printf("%s\"%s\":%lld", (first ? "" : ","), json_escape(kv.first).c_str(),
                            static_cast<long long>(kv.second.ival));
                first = false;
            }
        }
        std::printf("}");
    }
    if (!slot_id.empty()) {
        std::printf(",\"slot\":\"%s\"", json_escape(slot_id).c_str());
    }
    if (!run_nonce.empty()) {
        std::printf(",\"run_nonce\":\"%s\"", json_escape(run_nonce).c_str());
    }
    std::printf(",\"elapsed_ms_samples\":[");
    for (size_t i = 0; i < samples_ms.size(); ++i) {
        std::printf("%s%.6f", (i == 0 ? "" : ","), samples_ms[i]);
    }
    std::printf("],\"raw_samples_us\":[");
    for (size_t i = 0; i < samples_us.size(); ++i) {
        std::printf("%s%.4f", (i == 0 ? "" : ","), samples_us[i]);
    }
    std::printf("]}\n");
    return canary_ok ? 0 : 2;
}
