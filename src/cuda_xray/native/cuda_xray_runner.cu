// Executable CUDA X-Ray runner example with strict input/size validation, checked wide
// arithmetic, device-side read-only input integrity readback, actual L2 cache flush
// (>128 MiB and >device L2), dual-side output poison canaries, and warm CUDA event timing.
//
// Build (CPU-only, no GPU required to compile):
//   nvcc -O3 -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o cuda_xray_runner
//
// For LD_PRELOAD interposition of cudaLaunchKernel, link libcudart dynamically:
//   nvcc -O3 --cudart=shared -arch=sm_120a src/cuda_xray/native/cuda_xray_runner.cu -o cuda_xray_runner
//
// Modes:
//   --device-info                         Emit JSON live CUDA device properties
//   --mode diff  --variant base|vec4 ...  Run guarded output canary + input-readback diff
//   --mode bench --variant base|vec4 ...  Run warm CUDA-event benchmark with cold-L2 scrub
//
// Note: In `bench` mode, this native binary emits timing, L2 flush, warmup, and device identity
// JSON. Live clock/power/temperature telemetry required by `cuda-xray pick` must be attached by
// a per-slot telemetry wrapper (e.g., querying `nvidia-smi` around each slot).
//
// Concept adapted from Metal X-Ray (Copyright (c) 2026 Jason Titus), MIT License.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _err = (expr);                                                       \
        if (_err != cudaSuccess) {                                                       \
            std::fprintf(stderr, "{\"ok\":false,\"cuda_error\":\"%s\",\"expr\":\"%s\"}\n", \
                         cudaGetErrorString(_err), #expr);                               \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

static constexpr uint32_t kLeadingCanary = 0xDEADBEEFu;
static constexpr uint32_t kTrailingCanary = 0xCAFEBABEu;
static constexpr uint32_t kInteriorPoisonF32 = 0x7FC0BEEFu;
static constexpr size_t kMinFlushBytes = static_cast<size_t>(129ULL) * 1024ULL * 1024ULL;  // Strictly > 128 MiB
static constexpr uint64_t kMaxGridDimX = 2147483647ULL;

enum class L2EvictionMethod { DirtyWrite, CleanRead };

// Streaming global-memory scrub kernel to evict L2 cache lines between timed runs.
__global__ void cuda_xray_l2_flush_kernel(uint32_t* __restrict__ buf, size_t n_words, uint32_t salt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_words; i += stride) {
        buf[i] = static_cast<uint32_t>(i) ^ salt;
    }
}

__device__ __forceinline__ unsigned long long xray_clean_evict_mix_u4(uint4 v, uint32_t salt) {
    unsigned long long lo =
        static_cast<unsigned long long>(v.x ^ salt) |
        (static_cast<unsigned long long>(v.y ^ (salt * 2654435761u)) << 32);
    unsigned long long hi =
        static_cast<unsigned long long>(v.z ^ (salt + 0x9e3779b9u)) |
        (static_cast<unsigned long long>(v.w ^ (salt ^ 0xa5a55a5au)) << 32);
    return (lo * 0x9e3779b97f4a7c15ULL) ^ (hi + 0xbf58476d1ce4e5b9ULL);
}

// One-time write-through initialization of the clean read-only L2 eviction buffer.
__global__ void cuda_xray_l2_clean_init_kernel(uint32_t* __restrict__ buf, size_t flush_bytes) {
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
__global__ void cuda_xray_l2_clean_read_kernel(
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
        acc += xray_clean_evict_mix_u4(v, salt);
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

// Reference example kernel (scalar elementwise affine + residual add, 64-bit safe indexing)
extern "C" __global__ void example_axpy_base(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    if (i < n) {
        out[i] = fmaf(a[i], 1.25f, b[i]);
    }
}

// Vectorized float4 candidate with exact odd-tail handling (residues 1, 2, 3) and 64-bit safe indexing
extern "C" __global__ void example_axpy_vec4(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t n) {
    size_t vec_idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    size_t base = vec_idx * 4ULL;
    if (base < n && (n - base) >= 4ULL &&
        (reinterpret_cast<uintptr_t>(a + base) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(b + base) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out + base) & 15u) == 0u) {
        float4 va = reinterpret_cast<const float4*>(a)[vec_idx];
        float4 vb = reinterpret_cast<const float4*>(b)[vec_idx];
        float4 vc;
        vc.x = fmaf(va.x, 1.25f, vb.x);
        vc.y = fmaf(va.y, 1.25f, vb.y);
        vc.z = fmaf(va.z, 1.25f, vb.z);
        vc.w = fmaf(va.w, 1.25f, vb.w);
        reinterpret_cast<float4*>(out)[vec_idx] = vc;
    } else if (base < n) {
        for (size_t k = 0; k < 4ULL; ++k) {
            size_t i = base + k;
            if (i < n) {
                out[i] = fmaf(a[i], 1.25f, b[i]);
            }
        }
    }
}

static bool is_valid_variant(const std::string& variant) {
    return variant == "base" || variant == "vec4";
}

static bool parse_strict_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-' || s[0] == '+') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(val);
    return true;
}

static bool parse_strict_i64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long val = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<int64_t>(val);
    return true;
}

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

static bool verify_canary_region(const uint8_t* ptr, size_t nbytes, uint32_t expected_word) {
    for (size_t off = 0; off + 4 <= nbytes; off += 4) {
        uint32_t w = 0;
        std::memcpy(&w, ptr + off, 4);
        if (w != expected_word) return false;
    }
    return true;
}

static size_t count_interior_poison_f32(const uint8_t* ptr, size_t nbytes) {
    size_t hits = 0;
    for (size_t off = 0; off + 4 <= nbytes; off += 4) {
        uint32_t w = 0;
        std::memcpy(&w, ptr + off, 4);
        if (w == kInteriorPoisonF32) ++hits;
    }
    return hits;
}

static bool compute_required_flush_bytes(const cudaDeviceProp& prop, uint64_t requested_mib, size_t& out_bytes) {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    if (requested_mib > (std::numeric_limits<size_t>::max() / kMiB)) {
        return false;
    }
    uint64_t l2_bytes = prop.l2CacheSize > 0 ? static_cast<uint64_t>(prop.l2CacheSize) : (128ULL * kMiB);
    uint64_t req_bytes = requested_mib * kMiB;
    uint64_t floor_bytes = std::max<uint64_t>(static_cast<uint64_t>(kMinFlushBytes), l2_bytes + (32ULL * kMiB));
    uint64_t final_bytes = std::max<uint64_t>(req_bytes, floor_bytes);
    if (final_bytes > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out_bytes = static_cast<size_t>(final_bytes);
    return true;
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
    cuda_xray_l2_clean_init_kernel<<<grid, 256u, 0, stream>>>(d_flush, flush_bytes);
    CUDA_CHECK(cudaGetLastError());
}

static void run_l2_clean_read(
    const uint32_t* d_flush,
    size_t flush_bytes,
    uint32_t salt,
    unsigned int grid,
    unsigned long long* d_warp_partials,
    int accumulate,
    cudaStream_t stream) {
    cuda_xray_l2_clean_read_kernel<<<grid, 256u, 0, stream>>>(
        d_flush, flush_bytes, salt, d_warp_partials, accumulate);
    CUDA_CHECK(cudaGetLastError());
}

static void run_l2_flush(uint32_t* d_flush, size_t flush_bytes, uint32_t salt, cudaStream_t stream) {
    size_t n_words = flush_bytes / sizeof(uint32_t);
    constexpr uint64_t kBlock = 256ULL;
    uint64_t blocks = (static_cast<uint64_t>(n_words) / kBlock) + ((static_cast<uint64_t>(n_words) % kBlock) ? 1ULL : 0ULL);
    unsigned int grid = static_cast<unsigned int>(std::max<uint64_t>(1ULL, std::min<uint64_t>(blocks, 65535ULL)));
    cuda_xray_l2_flush_kernel<<<grid, static_cast<unsigned int>(kBlock), 0, stream>>>(d_flush, n_words, salt);
    CUDA_CHECK(cudaGetLastError());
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

// Pure zero-dependency FIPS 180-4 SHA-256 implementation for self-hashing binary_sha256.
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
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffa,  0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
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
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_bits_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
};

static std::string compute_file_sha256_hex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return "";
    Sha256 hasher;
    std::vector<uint8_t> chunk(65536);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            hasher.update(chunk.data(), static_cast<size_t>(got));
        }
    }
    return hasher.final_hex();
}

static std::string compute_self_binary_sha256(const char* argv0) {
#if defined(__linux__)
    std::string self_sha = compute_file_sha256_hex("/proc/self/exe");
    if (!self_sha.empty()) return self_sha;
#endif
    if (argv0 && argv0[0]) {
        return compute_file_sha256_hex(argv0);
    }
    return "";
}

// Deterministic varied float generator matching diff-style value distribution (avoids constant 1.0f/0.5f).
static void fill_deterministic_varied_f32(std::vector<float>& dst, uint64_t seed) {
    uint64_t state = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < dst.size(); ++i) {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);  // [0, 1)
        float val = static_cast<float>(u * 2.0 - 1.0);
        if ((i & 63u) == 0u) {
            val *= 0.0625f;
        } else if ((i & 63u) == 1u) {
            val *= 8.0f;
        }
        dst[i] = val;
    }
}

static int cmd_device_info(int device_id, const std::string& binary_sha256) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"no matching CUDA device\"}\n");
        return 2;
    }
    int driver_ver = 0, runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

    // Backward-compatible primary device fields (GPU 0 or requested --device) + full `devices` enumeration
    cudaDeviceProp primary_prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&primary_prop, device_id));
    std::string primary_name = json_escape(primary_prop.name);
    std::string primary_uuid = format_cuda_uuid(primary_prop.uuid);

    std::printf(
        "{\"ok\":true,\"device_count\":%d,\"selected_device\":%d,"
        "\"index\":%d,\"name\":\"%s\",\"uuid\":\"%s\",\"sm_arch\":\"sm_%d%d\","
        "\"compute_capability\":\"%d.%d\",\"sm_count\":%d,"
        "\"l2_cache_bytes\":%d,\"l2_cache_mib\":%.2f,\"total_global_mem_bytes\":%zu,"
        "\"driver_version\":%d,\"runtime_version\":%d",
        count, device_id,
        device_id, primary_name.c_str(), primary_uuid.c_str(),
        primary_prop.major, primary_prop.minor, primary_prop.major, primary_prop.minor,
        primary_prop.multiProcessorCount,
        primary_prop.l2CacheSize, static_cast<double>(primary_prop.l2CacheSize) / (1024.0 * 1024.0),
        primary_prop.totalGlobalMem, driver_ver, runtime_ver);
    if (!binary_sha256.empty()) {
        std::printf(",\"binary_sha256\":\"%s\"", binary_sha256.c_str());
    }
    std::printf(",\"devices\":[");
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
        std::string dev_name = json_escape(prop.name);
        std::string dev_uuid = format_cuda_uuid(prop.uuid);
        std::printf(
            "%s{\"index\":%d,\"name\":\"%s\",\"uuid\":\"%s\","
            "\"sm_arch\":\"sm_%d%d\",\"compute_capability\":\"%d.%d\",\"sm_count\":%d,"
            "\"l2_cache_bytes\":%d,\"l2_cache_mib\":%.2f,\"total_global_mem_bytes\":%zu,"
            "\"regs_per_multiprocessor\":%d,\"max_threads_per_sm\":%d,"
            "\"shared_mem_per_block_bytes\":%zu,\"shared_mem_per_block_optin_bytes\":%zu,"
            "\"shared_mem_per_sm_bytes\":%zu,\"integrated_unified\":%s,"
            "\"driver_version\":%d,\"runtime_version\":%d}",
            (d == 0 ? "" : ","),
            d, dev_name.c_str(), dev_uuid.c_str(),
            prop.major, prop.minor, prop.major, prop.minor, prop.multiProcessorCount,
            prop.l2CacheSize, static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
            prop.totalGlobalMem,
            prop.regsPerMultiprocessor, prop.maxThreadsPerMultiProcessor,
            prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin,
            prop.sharedMemPerMultiprocessor,
            prop.integrated ? "true" : "false",
            driver_ver, runtime_ver);
    }
    std::printf("]}\n");
    return 0;
}

static void launch_variant(const std::string& variant, const float* d_a, const float* d_b, float* d_out, size_t n, cudaStream_t stream) {
    constexpr uint64_t kBlock = 256ULL;
    if (n == 0) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"launch element count n must be > 0\"}\n");
        std::exit(2);
    }
    uint64_t n64 = static_cast<uint64_t>(n);
    if (variant == "vec4") {
        uint64_t n_vec = (n64 / 4ULL) + ((n64 % 4ULL) ? 1ULL : 0ULL);
        uint64_t grid64 = (n_vec / kBlock) + ((n_vec % kBlock) ? 1ULL : 0ULL);
        if (grid64 == 0 || grid64 > kMaxGridDimX) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"vec4 grid dimension exceeds CUDA gridDim.x limit\"}\n");
            std::exit(2);
        }
        example_axpy_vec4<<<static_cast<unsigned int>(grid64), static_cast<unsigned int>(kBlock), 0, stream>>>(d_a, d_b, d_out, n);
    } else if (variant == "base") {
        uint64_t grid64 = (n64 / kBlock) + ((n64 % kBlock) ? 1ULL : 0ULL);
        if (grid64 == 0 || grid64 > kMaxGridDimX) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"base grid dimension exceeds CUDA gridDim.x limit\"}\n");
            std::exit(2);
        }
        example_axpy_base<<<static_cast<unsigned int>(grid64), static_cast<unsigned int>(kBlock), 0, stream>>>(d_a, d_b, d_out, n);
    } else {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"unknown variant: %s\"}\n", variant.c_str());
        std::exit(2);
    }
    CUDA_CHECK(cudaGetLastError());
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

int main(int argc, char** argv) {
    std::string mode = "bench";
    std::string variant = "base";
    std::string slot_id;
    std::string run_nonce;
    std::string input_a_path, input_b_path, output_file_path;
    int64_t device_id_64 = 0;
    uint64_t n_elems = 0;
    bool n_provided = false;
    uint64_t warmup = 5;
    uint64_t iters = 20;
    uint64_t l2_flush_mib = 160;
    uint64_t canary_bytes_64 = 256;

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
        } else if (arg == "--mode") {
            mode = next_val("--mode");
        } else if (arg == "--variant") {
            variant = next_val("--variant");
        } else if (arg == "--slot") {
            slot_id = next_val("--slot");
        } else if (arg == "--run-nonce") {
            run_nonce = next_val("--run-nonce");
        } else if (arg == "--device") {
            if (!parse_strict_i64(next_val("--device"), device_id_64) || device_id_64 < 0 || device_id_64 > std::numeric_limits<int>::max()) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid --device value\"}\n");
                return 2;
            }
        } else if (arg == "--n") {
            if (!parse_strict_u64(next_val("--n"), n_elems) || n_elems == 0) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid --n value (must be positive integer)\"}\n");
                return 2;
            }
            n_provided = true;
        } else if (arg == "--warmup") {
            if (!parse_strict_u64(next_val("--warmup"), warmup) || warmup == 0 || warmup > 1000000ULL) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid --warmup value (must be >= 1)\"}\n");
                return 2;
            }
        } else if (arg == "--iters") {
            if (!parse_strict_u64(next_val("--iters"), iters) || iters == 0 || iters > 1000000ULL) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid --iters value (must be >= 1)\"}\n");
                return 2;
            }
        } else if (arg == "--l2-flush-mib") {
            if (!parse_strict_u64(next_val("--l2-flush-mib"), l2_flush_mib) || l2_flush_mib == 0) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid --l2-flush-mib value\"}\n");
                return 2;
            }
        } else if (arg == "--canary-bytes") {
            if (!parse_strict_u64(next_val("--canary-bytes"), canary_bytes_64)) {
                std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid --canary-bytes value\"}\n");
                return 2;
            }
        } else if (arg == "--input-a") {
            input_a_path = next_val("--input-a");
        } else if (arg == "--input-b") {
            input_b_path = next_val("--input-b");
        } else if (arg == "--output-file") {
            output_file_path = next_val("--output-file");
        } else {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"unknown argument: %s\"}\n", arg.c_str());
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

    int device_id = static_cast<int>(device_id_64);
    std::string binary_sha256 = compute_self_binary_sha256(argc > 0 ? argv[0] : nullptr);
    if (mode != "device-info" && mode != "diff" && mode != "bench") {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"unsupported mode: %s\"}\n", mode.c_str());
        return 2;
    }
    if (mode == "device-info") {
        return cmd_device_info(device_id, binary_sha256);
    }
    if (!is_valid_variant(variant)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"unknown variant: %s (expected base or vec4)\"}\n", variant.c_str());
        return 2;
    }
    if (!n_provided || n_elems == 0) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"explicit positive --n is required in both diff and bench modes\"}\n");
        return 2;
    }

    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid or missing CUDA device\"}\n");
        return 2;
    }
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::string dev_name = json_escape(prop.name);
    std::string dev_uuid = format_cuda_uuid(prop.uuid);
    if (slot_id.empty()) {
        if (const char* env_slot = std::getenv("CUDA_XRAY_SLOT")) {
            slot_id = env_slot;
        }
    }
    if (run_nonce.empty()) {
        if (const char* env_nonce = std::getenv("CUDA_XRAY_RUN_NONCE")) {
            run_nonce = env_nonce;
        }
    }

    if (mode == "diff") {
        if (canary_bytes_64 < 32ULL || (canary_bytes_64 % 16ULL) != 0ULL ||
            canary_bytes_64 > (std::numeric_limits<size_t>::max() / 2ULL)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"canary_bytes must be >= 32, 16-byte aligned, and fit in size_t\"}\n");
            return 2;
        }
        size_t canary_bytes = static_cast<size_t>(canary_bytes_64);
        size_t two_canaries = canary_bytes * 2ULL;

        std::vector<uint8_t> h_a_bytes, h_b_bytes, h_guarded;
        if (!read_file_bytes(input_a_path, h_a_bytes) ||
            !read_file_bytes(input_b_path, h_b_bytes) ||
            !read_file_bytes(output_file_path, h_guarded)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed to read diff input/output files\"}\n");
            return 2;
        }
        if (h_guarded.size() <= two_canaries) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"guarded output buffer smaller than or equal to 2*canary_bytes\"}\n");
            return 2;
        }
        size_t out_bytes = h_guarded.size() - two_canaries;
        if (out_bytes == 0 || (out_bytes % sizeof(float)) != 0) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"output payload bytes must be positive multiple of sizeof(float)\"}\n");
            return 2;
        }
        size_t eff_n_sz = out_bytes / sizeof(float);
        if (static_cast<uint64_t>(eff_n_sz) != n_elems) {
            std::fprintf(
                stderr,
                "{\"ok\":false,\"error\":\"requested --n %llu does not match output buffer element count %zu\"}\n",
                static_cast<unsigned long long>(n_elems), eff_n_sz);
            return 2;
        }
        if (h_a_bytes.size() != out_bytes || h_b_bytes.size() != out_bytes) {
            std::fprintf(
                stderr,
                "{\"ok\":false,\"error\":\"input buffer size mismatch: expected %zu B for both A and B, got A=%zu B, B=%zu B\"}\n",
                out_bytes, h_a_bytes.size(), h_b_bytes.size());
            return 2;
        }
        if (eff_n_sz > static_cast<size_t>(kMaxGridDimX * 256ULL)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"element count exceeds checked 1D grid launch bound\"}\n");
            return 2;
        }

        uint8_t *d_a = nullptr, *d_b = nullptr, *d_guarded = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, h_a_bytes.size()));
        CUDA_CHECK(cudaMalloc(&d_b, h_b_bytes.size()));
        CUDA_CHECK(cudaMalloc(&d_guarded, h_guarded.size()));

        CUDA_CHECK(cudaMemcpy(d_a, h_a_bytes.data(), h_a_bytes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b_bytes.data(), h_b_bytes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_guarded, h_guarded.data(), h_guarded.size(), cudaMemcpyHostToDevice));

        float* d_out_payload = reinterpret_cast<float*>(d_guarded + canary_bytes);
        launch_variant(variant, reinterpret_cast<const float*>(d_a), reinterpret_cast<const float*>(d_b), d_out_payload, eff_n_sz, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Copy back BOTH guarded output AND read-only device inputs to prove zero device input mutation!
        std::vector<uint8_t> h_a_after(h_a_bytes.size()), h_b_after(h_b_bytes.size());
        CUDA_CHECK(cudaMemcpy(h_guarded.data(), d_guarded, h_guarded.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_a_after.data(), d_a, h_a_after.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_b_after.data(), d_b, h_b_after.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_guarded));

        bool inputs_immutable = (h_a_after == h_a_bytes) && (h_b_after == h_b_bytes);
        if (!write_file_bytes(output_file_path, h_guarded) ||
            !write_file_bytes(input_a_path, h_a_after) ||
            !write_file_bytes(input_b_path, h_b_after)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed to write post-execution diff files\"}\n");
            return 2;
        }
        bool lead_ok = verify_canary_region(h_guarded.data(), canary_bytes, kLeadingCanary);
        bool trail_ok = verify_canary_region(h_guarded.data() + canary_bytes + out_bytes, canary_bytes, kTrailingCanary);
        size_t poison_left = count_interior_poison_f32(h_guarded.data() + canary_bytes, out_bytes);
        bool ok = lead_ok && trail_ok && poison_left == 0 && inputs_immutable;
        std::printf(
            "{\"ok\":%s,\"mode\":\"diff\",\"variant\":\"%s\",\"device\":\"%s\",\"device_index\":%d,\"device_uuid\":\"%s\",\"sm_arch\":\"sm_%d%d\","
            "\"dtype\":\"f32\",\"n\":%zu,\"elements\":%zu,\"output_elements\":%zu,\"output_bytes\":%zu,"
            "\"canary_bytes\":%zu,\"leading_canary_ok\":%s,\"trailing_canary_ok\":%s,"
            "\"interior_poison_remaining\":%zu,\"inputs_immutable\":%s",
            ok ? "true" : "false",
            variant.c_str(), dev_name.c_str(), device_id, dev_uuid.c_str(), prop.major, prop.minor,
            eff_n_sz, eff_n_sz, eff_n_sz, out_bytes, canary_bytes,
            lead_ok ? "true" : "false", trail_ok ? "true" : "false",
            poison_left, inputs_immutable ? "true" : "false");
        if (!binary_sha256.empty()) {
            std::printf(",\"binary_sha256\":\"%s\"", binary_sha256.c_str());
        }
        std::printf("}\n");
        return ok ? 0 : 2;
    }

    // Benchmark mode: checked wide size arithmetic + warm launches + real L2 cache scrub (>128 MiB and >L2)
    if (n_elems == 0 || n_elems > (std::numeric_limits<size_t>::max() / sizeof(float)) ||
        n_elems > (kMaxGridDimX * 256ULL)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"--n out of checked launch/allocation bounds\"}\n");
        return 2;
    }
    size_t n_sz = static_cast<size_t>(n_elems);
    size_t bytes = n_sz * sizeof(float);
    size_t flush_bytes = 0;
    if (!compute_required_flush_bytes(prop, l2_flush_mib, flush_bytes)) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"--l2-flush-mib overflows size_t\"}\n");
        return 2;
    }

    // Use deterministic varied inputs matching diff-style value distributions (never constant 1.0f/0.5f).
    std::vector<float> h_a(n_sz), h_b(n_sz);
    if (!input_a_path.empty() && !input_b_path.empty()) {
        std::vector<uint8_t> ba, bb;
        if (!read_file_bytes(input_a_path, ba) || !read_file_bytes(input_b_path, bb) ||
            ba.size() != bytes || bb.size() != bytes) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed to read bench --input-a/--input-b matching --n\"}\n");
            return 2;
        }
        std::memcpy(h_a.data(), ba.data(), bytes);
        std::memcpy(h_b.data(), bb.data(), bytes);
    } else {
        fill_deterministic_varied_f32(h_a, 1337ULL);
        fill_deterministic_varied_f32(h_b, 1350ULL);
    }
    float *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    unsigned int clean_grid = 0;
    size_t clean_num_warps = 0;
    unsigned long long* d_evict_partials = nullptr;
    if (eviction_method == L2EvictionMethod::CleanRead) {
        clean_grid = compute_clean_grid(prop, flush_bytes);
        clean_num_warps = static_cast<size_t>(clean_grid) * 8ULL;
        CUDA_CHECK(cudaMalloc(&d_evict_partials, clean_num_warps * sizeof(unsigned long long)));
        init_clean_l2_buffer(d_flush, flush_bytes, clean_grid, stream);
        run_l2_clean_read(d_flush, flush_bytes, 0x51a70001u, clean_grid, d_evict_partials, 0, stream);
        run_l2_clean_read(d_flush, flush_bytes, 0x51a70002u, clean_grid, d_evict_partials, 0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    for (uint64_t w = 0; w < warmup; ++w) {
        if (eviction_method == L2EvictionMethod::CleanRead) {
            run_l2_clean_read(
                d_flush, flush_bytes, static_cast<uint32_t>(w + 1ULL), clean_grid, d_evict_partials, 0, stream);
        } else {
            run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(w + 1ULL), stream);
        }
        launch_variant(variant, d_a, d_b, d_out, n_sz, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_us;
    samples_us.reserve(static_cast<size_t>(iters));
    double measure_start_s = std::chrono::duration<double>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
    for (uint64_t it = 0; it < iters; ++it) {
        if (eviction_method == L2EvictionMethod::CleanRead) {
            run_l2_clean_read(
                d_flush, flush_bytes, static_cast<uint32_t>(0x1000ULL + it),
                clean_grid, d_evict_partials, (it == 0ULL) ? 0 : 1, stream);
        } else {
            run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(0x1000ULL + it), stream);
        }
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        launch_variant(variant, d_a, d_b, d_out, n_sz, stream);
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }
    double measure_end_s = std::chrono::duration<double>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();

    uint64_t l2_eviction_checksum = 0ULL;
    if (eviction_method == L2EvictionMethod::CleanRead) {
        std::vector<unsigned long long> h_partials(clean_num_warps, 0ULL);
        CUDA_CHECK(cudaMemcpyAsync(
            h_partials.data(), d_evict_partials,
            clean_num_warps * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (unsigned long long v : h_partials) {
            l2_eviction_checksum += static_cast<uint64_t>(v);
        }
    }

    std::vector<double> sorted = samples_us;
    std::sort(sorted.begin(), sorted.end());
    double med_us = (sorted.size() % 2 == 1)
                        ? sorted[sorted.size() / 2]
                        : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (d_evict_partials) {
        CUDA_CHECK(cudaFree(d_evict_partials));
    }
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));

    std::printf(
        "{\"ok\":true,\"mode\":\"bench\",\"variant\":\"%s\",\"sm_arch\":\"sm_%d%d\","
        "\"device\":\"%s\",\"device_index\":%d,\"device_uuid\":\"%s\",\"dtype\":\"f32\",\"n\":%zu,\"output_elements\":%zu,"
        "\"warmup\":%llu,\"iters\":%llu,\"median_us\":%.4f,\"measurement_start_s\":%.6f,\"measurement_end_s\":%.6f,\"timestamp\":%.6f,"
        "\"l2_cache_bytes\":%d,\"l2_eviction_method\":\"%s\",\"l2_flushed_bytes\":%zu",
        variant.c_str(), prop.major, prop.minor, dev_name.c_str(), device_id, dev_uuid.c_str(),
        n_sz, n_sz,
        static_cast<unsigned long long>(warmup), static_cast<unsigned long long>(iters),
        med_us, measure_start_s, measure_end_s, measure_end_s, prop.l2CacheSize,
        l2_eviction_method_name(eviction_method), flush_bytes);
    if (eviction_method == L2EvictionMethod::CleanRead) {
        std::printf(",\"l2_eviction_checksum\":%llu", static_cast<unsigned long long>(l2_eviction_checksum));
    }
    if (!slot_id.empty()) {
        std::string esc_slot = json_escape(slot_id);
        std::printf(",\"slot\":\"%s\"", esc_slot.c_str());
    }
    if (!run_nonce.empty()) {
        std::string esc_nonce = json_escape(run_nonce);
        std::printf(",\"run_nonce\":\"%s\"", esc_nonce.c_str());
    }
    if (!binary_sha256.empty()) {
        std::printf(",\"binary_sha256\":\"%s\"", binary_sha256.c_str());
    }
    std::printf(",\"raw_samples_us\":[");
    for (size_t i = 0; i < samples_us.size(); ++i) {
        std::printf("%s%.4f", (i == 0 ? "" : ","), samples_us[i]);
    }
    std::printf("]}\n");
    return 0;
}
