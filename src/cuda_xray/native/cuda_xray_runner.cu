// Executable CUDA X-Ray runner example with strict input/size validation, device-side
// read-only input integrity readback, actual L2 cache flush (>128 MiB and >device L2),
// dual-side output poison canaries, and warm CUDA event timing.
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
// Concept adapted from Metal X-Ray (Copyright (c) 2026 Jason Titus), MIT License.

#include <cuda_runtime.h>

#include <algorithm>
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

// Streaming global-memory scrub kernel to evict L2 cache lines between timed runs.
__global__ void cuda_xray_l2_flush_kernel(uint32_t* __restrict__ buf, size_t n_words, uint32_t salt) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_words; i += stride) {
        buf[i] = static_cast<uint32_t>(i) ^ salt;
    }
}

// Reference example kernel (scalar elementwise affine + residual add)
extern "C" __global__ void example_axpy_base(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = fmaf(a[i], 1.25f, b[i]);
    }
}

// Vectorized float4 candidate with exact odd-tail handling (residues 1, 2, 3)
extern "C" __global__ void example_axpy_vec4(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n) {
    int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int base = vec_idx * 4;
    if (base + 3 < n &&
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
    } else {
        for (int k = 0; k < 4; ++k) {
            int i = base + k;
            if (i < n) {
                out[i] = fmaf(a[i], 1.25f, b[i]);
            }
        }
    }
}

static bool is_valid_variant(const std::string& variant) {
    return variant == "base" || variant == "vec4";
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

static size_t compute_required_flush_bytes(const cudaDeviceProp& prop, size_t requested_mib) {
    size_t l2_bytes = prop.l2CacheSize > 0 ? static_cast<size_t>(prop.l2CacheSize) : static_cast<size_t>(128ULL * 1024ULL * 1024ULL);
    size_t req_bytes = requested_mib * static_cast<size_t>(1024ULL * 1024ULL);
    size_t floor_bytes = std::max<size_t>(kMinFlushBytes, l2_bytes + static_cast<size_t>(32ULL * 1024ULL * 1024ULL));
    return std::max<size_t>(req_bytes, floor_bytes);
}

static void run_l2_flush(uint32_t* d_flush, size_t flush_bytes, uint32_t salt, cudaStream_t stream) {
    size_t n_words = flush_bytes / sizeof(uint32_t);
    int block = 256;
    int grid = static_cast<int>(std::min<size_t>((n_words + block - 1) / block, 65535));
    cuda_xray_l2_flush_kernel<<<grid, block, 0, stream>>>(d_flush, n_words, salt);
    CUDA_CHECK(cudaGetLastError());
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
    std::printf(
        "{\"ok\":true,\"device_count\":%d,\"devices\":[{\"index\":%d,\"name\":\"%s\","
        "\"sm_arch\":\"sm_%d%d\",\"compute_capability\":\"%d.%d\",\"sm_count\":%d,"
        "\"l2_cache_bytes\":%d,\"l2_cache_mib\":%.2f,\"total_global_mem_bytes\":%zu,"
        "\"regs_per_multiprocessor\":%d,\"max_threads_per_sm\":%d,"
        "\"shared_mem_per_block_bytes\":%zu,\"shared_mem_per_block_optin_bytes\":%zu,"
        "\"shared_mem_per_sm_bytes\":%zu,\"integrated_unified\":%s,"
        "\"driver_version\":%d,\"runtime_version\":%d}]}\n",
        count, device_id, prop.name,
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

static void launch_variant(const std::string& variant, const float* d_a, const float* d_b, float* d_out, int n, cudaStream_t stream) {
    int block = 256;
    if (variant == "vec4") {
        int n_vec = (n + 3) / 4;
        int grid = std::max(1, (n_vec + block - 1) / block);
        example_axpy_vec4<<<grid, block, 0, stream>>>(d_a, d_b, d_out, n);
    } else if (variant == "base") {
        int grid = std::max(1, (n + block - 1) / block);
        example_axpy_base<<<grid, block, 0, stream>>>(d_a, d_b, d_out, n);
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
    std::string input_a_path, input_b_path, output_file_path;
    int device_id = 0;
    int n_elems = 1 << 20;
    int warmup = 5;
    int iters = 20;
    size_t l2_flush_mib = 160;
    size_t canary_bytes = 256;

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
        } else if (arg == "--device") {
            device_id = std::atoi(next_val("--device").c_str());
        } else if (arg == "--n") {
            n_elems = std::atoi(next_val("--n").c_str());
        } else if (arg == "--warmup") {
            warmup = std::atoi(next_val("--warmup").c_str());
        } else if (arg == "--iters") {
            iters = std::atoi(next_val("--iters").c_str());
        } else if (arg == "--l2-flush-mib") {
            l2_flush_mib = static_cast<size_t>(std::strtoull(next_val("--l2-flush-mib").c_str(), nullptr, 10));
        } else if (arg == "--canary-bytes") {
            canary_bytes = static_cast<size_t>(std::strtoull(next_val("--canary-bytes").c_str(), nullptr, 10));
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

    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"invalid or missing CUDA device\"}\n");
        return 2;
    }
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    if (mode == "diff") {
        if (canary_bytes < 32 || (canary_bytes % 16) != 0) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"canary_bytes must be >= 32 and 16-byte aligned\"}\n");
            return 2;
        }
        std::vector<uint8_t> h_a_bytes, h_b_bytes, h_guarded;
        if (!read_file_bytes(input_a_path, h_a_bytes) ||
            !read_file_bytes(input_b_path, h_b_bytes) ||
            !read_file_bytes(output_file_path, h_guarded)) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"failed to read diff input/output files\"}\n");
            return 2;
        }
        if (h_guarded.size() <= 2 * canary_bytes) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"guarded output buffer smaller than 2*canary_bytes\"}\n");
            return 2;
        }
        size_t out_bytes = h_guarded.size() - 2 * canary_bytes;
        if (out_bytes == 0 || (out_bytes % sizeof(float)) != 0) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"output payload bytes must be positive multiple of sizeof(float)\"}\n");
            return 2;
        }
        size_t eff_n_sz = out_bytes / sizeof(float);
        if (eff_n_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
            std::fprintf(stderr, "{\"ok\":false,\"error\":\"element count exceeds int32 launch bound\"}\n");
            return 2;
        }
        if (h_a_bytes.size() != out_bytes || h_b_bytes.size() != out_bytes) {
            std::fprintf(
                stderr,
                "{\"ok\":false,\"error\":\"input buffer size mismatch: expected %zu B for both A and B, got A=%zu B, B=%zu B\"}\n",
                out_bytes, h_a_bytes.size(), h_b_bytes.size());
            return 2;
        }
        int eff_n = static_cast<int>(eff_n_sz);

        uint8_t *d_a = nullptr, *d_b = nullptr, *d_guarded = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, h_a_bytes.size()));
        CUDA_CHECK(cudaMalloc(&d_b, h_b_bytes.size()));
        CUDA_CHECK(cudaMalloc(&d_guarded, h_guarded.size()));

        CUDA_CHECK(cudaMemcpy(d_a, h_a_bytes.data(), h_a_bytes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b_bytes.data(), h_b_bytes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_guarded, h_guarded.data(), h_guarded.size(), cudaMemcpyHostToDevice));

        float* d_out_payload = reinterpret_cast<float*>(d_guarded + canary_bytes);
        launch_variant(variant, reinterpret_cast<const float*>(d_a), reinterpret_cast<const float*>(d_b), d_out_payload, eff_n, 0);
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
            "{\"ok\":%s,\"mode\":\"diff\",\"variant\":\"%s\",\"sm_arch\":\"sm_%d%d\",\"elements\":%d,"
            "\"canary_bytes\":%zu,\"leading_canary_ok\":%s,\"trailing_canary_ok\":%s,"
            "\"interior_poison_remaining\":%zu,\"inputs_immutable\":%s}\n",
            ok ? "true" : "false",
            variant.c_str(), prop.major, prop.minor, eff_n, canary_bytes,
            lead_ok ? "true" : "false", trail_ok ? "true" : "false",
            poison_left, inputs_immutable ? "true" : "false");
        return ok ? 0 : 2;
    }

    // Benchmark mode: strict size checks + warm launches + real L2 cache scrub (>128 MiB and >L2)
    if (n_elems <= 0 || warmup < 1 || iters < 1) {
        std::fprintf(stderr, "{\"ok\":false,\"error\":\"n, warmup, and iters must all be >= 1\"}\n");
        return 2;
    }
    size_t bytes = static_cast<size_t>(n_elems) * sizeof(float);
    size_t flush_bytes = compute_required_flush_bytes(prop, l2_flush_mib);

    std::vector<float> h_a(static_cast<size_t>(n_elems), 1.0f), h_b(static_cast<size_t>(n_elems), 0.5f);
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

    for (int w = 0; w < warmup; ++w) {
        run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(w + 1), stream);
        launch_variant(variant, d_a, d_b, d_out, n_elems, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_us;
    samples_us.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        run_l2_flush(d_flush, flush_bytes, static_cast<uint32_t>(0x1000u + it), stream);
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        launch_variant(variant, d_a, d_b, d_out, n_elems, stream);
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }

    std::vector<double> sorted = samples_us;
    std::sort(sorted.begin(), sorted.end());
    double med_us = sorted[sorted.size() / 2];

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));

    std::printf(
        "{\"ok\":true,\"mode\":\"bench\",\"variant\":\"%s\",\"sm_arch\":\"sm_%d%d\","
        "\"device\":\"%s\",\"n\":%d,\"warmup\":%d,\"iters\":%d,\"median_us\":%.4f,"
        "\"l2_cache_bytes\":%d,\"l2_flushed_bytes\":%zu,\"raw_samples_us\":[",
        variant.c_str(), prop.major, prop.minor, prop.name,
        n_elems, warmup, iters, med_us, prop.l2CacheSize, flush_bytes);
    for (size_t i = 0; i < samples_us.size(); ++i) {
        std::printf("%s%.4f", (i == 0 ? "" : ","), samples_us[i]);
    }
    std::printf("]}\n");
    return 0;
}
