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

// Streaming global-memory scrub kernel to evict L2 cache lines between timed runs.
__global__ void cuda_xray_l2_flush_kernel(uint32_t* __restrict__ buf, size_t n_words, uint32_t salt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_words; i += stride) {
        buf[i] = static_cast<uint32_t>(i) ^ salt;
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

static int cmd_device_info(int device_id) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"no matching CUDA device\"}\n");
        return 2;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    int driver_ver = 0, runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    std::string dev_name = json_escape(prop.name);
    std::string dev_uuid = format_cuda_uuid(prop.uuid);
    std::printf(
        "{\"ok\":true,\"device_count\":%d,\"devices\":[{\"index\":%d,\"name\":\"%s\",\"uuid\":\"%s\","
        "\"sm_arch\":\"sm_%d%d\",\"compute_capability\":\"%d.%d\",\"sm_count\":%d,"
        "\"l2_cache_bytes\":%d,\"l2_cache_mib\":%.2f,\"total_global_mem_bytes\":%zu,"
        "\"regs_per_multiprocessor\":%d,\"max_threads_per_sm\":%d,"
        "\"shared_mem_per_block_bytes\":%zu,\"shared_mem_per_block_optin_bytes\":%zu,"
        "\"shared_mem_per_sm_bytes\":%zu,\"integrated_unified\":%s,"
        "\"driver_version\":%d,\"runtime_version\":%d}]}\n",
        count, device_id, dev_name.c_str(), dev_uuid.c_str(),
        prop.major, prop.minor, prop.major, prop.minor, prop.multiProcessorCount,
        prop.l2CacheSize, static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
        prop.totalGlobalMem,
        prop.regsPerMultiprocessor, prop.maxThreadsPerMultiProcessor,
        prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin,
        prop.sharedMemPerMultiprocessor,
        prop.integrated ? "true" : "false",
        driver_ver, runtime_ver);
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

    int device_id = static_cast<int>(device_id_64);
    if (mode != "device-info" && mode != "diff" && mode != "bench") {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"unsupported mode: %s\"}\n", mode.c_str());
        return 2;
    }
    if (mode == "device-info") {
        return cmd_device_info(device_id);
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
            "\"interior_poison_remaining\":%zu,\"inputs_immutable\":%s}\n",
            ok ? "true" : "false",
            variant.c_str(), dev_name.c_str(), device_id, dev_uuid.c_str(), prop.major, prop.minor,
            eff_n_sz, eff_n_sz, eff_n_sz, out_bytes, canary_bytes,
            lead_ok ? "true" : "false", trail_ok ? "true" : "false",
            poison_left, inputs_immutable ? "true" : "false");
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

    std::vector<float> h_a(n_sz, 1.0f), h_b(n_sz, 0.5f);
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

    for (uint64_t w = 0; w < warmup; ++w) {
        run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(w + 1ULL), stream);
        launch_variant(variant, d_a, d_b, d_out, n_sz, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_us;
    samples_us.reserve(static_cast<size_t>(iters));
    double measure_start_s = std::chrono::duration<double>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
    for (uint64_t it = 0; it < iters; ++it) {
        run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(0x1000ULL + it), stream);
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

    std::vector<double> sorted = samples_us;
    std::sort(sorted.begin(), sorted.end());
    double med_us = (sorted.size() % 2 == 1)
                        ? sorted[sorted.size() / 2]
                        : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));

    std::printf(
        "{\"ok\":true,\"mode\":\"bench\",\"variant\":\"%s\",\"sm_arch\":\"sm_%d%d\","
        "\"device\":\"%s\",\"device_index\":%d,\"device_uuid\":\"%s\",\"dtype\":\"f32\",\"n\":%zu,\"output_elements\":%zu,"
        "\"warmup\":%llu,\"iters\":%llu,\"median_us\":%.4f,\"measurement_start_s\":%.6f,\"measurement_end_s\":%.6f,\"timestamp\":%.6f,"
        "\"l2_cache_bytes\":%d,\"l2_flushed_bytes\":%zu",
        variant.c_str(), prop.major, prop.minor, dev_name.c_str(), device_id, dev_uuid.c_str(),
        n_sz, n_sz,
        static_cast<unsigned long long>(warmup), static_cast<unsigned long long>(iters),
        med_us, measure_start_s, measure_end_s, measure_end_s, prop.l2CacheSize, flush_bytes);
    if (!slot_id.empty()) {
        std::string esc_slot = json_escape(slot_id);
        std::printf(",\"slot\":\"%s\"", esc_slot.c_str());
    }
    if (!run_nonce.empty()) {
        std::string esc_nonce = json_escape(run_nonce);
        std::printf(",\"run_nonce\":\"%s\"", esc_nonce.c_str());
    }
    std::printf(",\"raw_samples_us\":[");
    for (size_t i = 0; i < samples_us.size(); ++i) {
        std::printf("%s%.4f", (i == 0 ? "" : ","), samples_us[i]);
    }
    std::printf("]}\n");
    return 0;
}
