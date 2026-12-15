/* Header-only C++11/CUDA launch-shape capture & unprivileged CUDA-event timing hook.
 *
 * Scope:
 *   - Requires C++11 or newer (uses `namespace`, `<mutex>`, `std::lock_guard`). Not pure C.
 *   - Captures launch geometry (kernel name, grid/block dimensions, shared memory bytes,
 *     CUDA graph flag), optional per-launch `duration_us`, and caller-supplied JSON shape
 *     key/value pairs ONLY. Does NOT snapshot GPU device buffers or tensor contents.
 *   - Zero GPU performance counter permissions required: works inside locked-down WSL2 and
 *     containers where `ncu` hits `ERR_NVGPUCTRPERM` and/or `nsys` records 0 kernels.
 *   - When `CUDA_XRAY_CAPTURE_OUT` is unset or empty, returns immediately after checking the
 *     environment variable (minimal overhead, no file I/O, mutex acquisition, or CUDA events).
 *
 * Usage (shape capture):
 *   #include "cuda_xray_hook.h"
 *   CUDA_XRAY_RECORD_LAUNCH("my_gemm_kernel", grid, block, smem_bytes,
 *                           "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *   // Or for launches recorded inside a CUDA Graph capture:
 *   CUDA_XRAY_RECORD_GRAPH_LAUNCH("my_gemm_kernel", grid, block, smem_bytes,
 *                                 "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *
 * Usage (zero-counter-permission kernel timing fallback on WSL2/containers):
 *   // 1. Log caller-measured duration_us (works in C++11 without CUDA runtime headers):
 *   CUDA_XRAY_RECORD_TIMED_LAUNCH("my_gemm_kernel", grid, block, smem_bytes, dur_us,
 *                                 "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *
 *   // 2. Automatic CUDA-event timing (compiled with nvcc or -DCUDA_XRAY_ENABLE_CUDA_EVENTS):
 *   {
 *       CUDA_XRAY_TIME_LAUNCH(stream, "my_gemm_kernel", grid, block, smem_bytes,
 *                             "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *       my_gemm_kernel<<<grid, block, smem_bytes, stream>>>(...);
 *   }
 *
 *   // 3. Emit JSON compatible with `cuda-xray profile --fallback-cmd`:
 *   CUDA_XRAY_PRINT_FALLBACK_TIMING("my_gemm_kernel", median_us);
 *
 * Set environment variable `CUDA_XRAY_CAPTURE_OUT=/path/to/launches.jsonl` to enable.
 * Ingest with `cuda-xray capture --from-jsonl /path/to/launches.jsonl` (entries are ranked
 * automatically by total `duration_us` when timed).
 */
#ifndef CUDA_XRAY_HOOK_H
#define CUDA_XRAY_HOOK_H

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#if defined(__CUDACC__) || defined(CUDA_XRAY_ENABLE_CUDA_EVENTS)
#include <cuda_runtime_api.h>
#endif

namespace cuda_xray {

inline std::string escape_json_string(const char* raw) {
    if (!raw) {
        return "<unknown>";
    }
    std::string out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p; ++p) {
        if (*p == '"' || *p == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(*p));
        } else if (*p >= 0x20) {
            out.push_back(static_cast<char>(*p));
        }
    }
    return out.empty() ? "<unknown>" : out;
}

inline void write_launch_json_line(
    const char* out_path,
    const char* kernel_name,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    size_t smem_bytes,
    bool in_cuda_graph,
    double duration_us,
    const char* shapes_buf) {
    if (!out_path || !out_path[0]) {
        return;
    }
    std::string esc_name = escape_json_string(kernel_name);
    static std::mutex g_mu;
    std::lock_guard<std::mutex> lock(g_mu);
    std::FILE* fp = std::fopen(out_path, "a");
    if (!fp) {
        return;
    }
    if (std::isfinite(duration_us) && duration_us >= 0.0) {
        std::fprintf(
            fp,
            "{\"kernel\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
            "\"shared_mem_bytes\":%zu,\"in_cuda_graph\":%s,\"duration_us\":%.3f,\"shapes\":{%s}}\n",
            esc_name.c_str(),
            gx, gy, gz, bx, by, bz, smem_bytes,
            in_cuda_graph ? "true" : "false",
            duration_us,
            shapes_buf ? shapes_buf : "");
    } else {
        std::fprintf(
            fp,
            "{\"kernel\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
            "\"shared_mem_bytes\":%zu,\"in_cuda_graph\":%s,\"shapes\":{%s}}\n",
            esc_name.c_str(),
            gx, gy, gz, bx, by, bz, smem_bytes,
            in_cuda_graph ? "true" : "false",
            shapes_buf ? shapes_buf : "");
    }
    std::fclose(fp);
}

inline void record_launch_json_timed(
    const char* kernel_name,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    size_t smem_bytes,
    bool in_cuda_graph,
    double duration_us,
    const char* shapes_kv_fmt,
    ...) {
    const char* out_path = std::getenv("CUDA_XRAY_CAPTURE_OUT");
    if (!out_path || !out_path[0]) {
        return;
    }
    char shapes_buf[1024];
    shapes_buf[0] = '\0';
    if (shapes_kv_fmt && shapes_kv_fmt[0]) {
        va_list args;
        va_start(args, shapes_kv_fmt);
        std::vsnprintf(shapes_buf, sizeof(shapes_buf), shapes_kv_fmt, args);
        va_end(args);
    }
    write_launch_json_line(
        out_path, kernel_name, gx, gy, gz, bx, by, bz,
        smem_bytes, in_cuda_graph, duration_us, shapes_buf);
}

inline void record_launch_json(
    const char* kernel_name,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    size_t smem_bytes,
    bool in_cuda_graph,
    const char* shapes_kv_fmt,
    ...) {
    const char* out_path = std::getenv("CUDA_XRAY_CAPTURE_OUT");
    if (!out_path || !out_path[0]) {
        return;
    }
    char shapes_buf[1024];
    shapes_buf[0] = '\0';
    if (shapes_kv_fmt && shapes_kv_fmt[0]) {
        va_list args;
        va_start(args, shapes_kv_fmt);
        std::vsnprintf(shapes_buf, sizeof(shapes_buf), shapes_kv_fmt, args);
        va_end(args);
    }
    write_launch_json_line(
        out_path, kernel_name, gx, gy, gz, bx, by, bz,
        smem_bytes, in_cuda_graph, -1.0, shapes_buf);
}

inline void print_fallback_timing_json(
    const char* kernel_name,
    double duration_us,
    int calls = 1,
    double app_wall_ms = -1.0) {
    std::string esc_name = escape_json_string(kernel_name);
    if (!std::isfinite(duration_us) || duration_us <= 0.0) {
        std::printf(
            "{\"ok\":false,\"kernel\":\"%s\",\"error\":\"non-positive duration_us\"}\n",
            esc_name.c_str());
        return;
    }
    if (std::isfinite(app_wall_ms) && app_wall_ms > 0.0) {
        std::printf(
            "{\"ok\":true,\"kernel\":\"%s\",\"duration_us\":%.4f,\"calls\":%d,\"app_wall_ms\":%.4f,\"timing_source\":\"cuda_events\"}\n",
            esc_name.c_str(), duration_us, calls > 0 ? calls : 1, app_wall_ms);
    } else {
        std::printf(
            "{\"ok\":true,\"kernel\":\"%s\",\"duration_us\":%.4f,\"calls\":%d,\"timing_source\":\"cuda_events\"}\n",
            esc_name.c_str(), duration_us, calls > 0 ? calls : 1);
    }
}

#if defined(__CUDACC__) || defined(CUDA_XRAY_ENABLE_CUDA_EVENTS)
class ScopedCudaEventLaunchTimer {
public:
    ScopedCudaEventLaunchTimer(
        cudaStream_t stream,
        const char* kernel_name,
        unsigned int gx, unsigned int gy, unsigned int gz,
        unsigned int bx, unsigned int by, unsigned int bz,
        size_t smem_bytes,
        const char* shapes_kv_fmt,
        ...)
        : stream_(stream),
          kernel_name_(kernel_name),
          gx_(gx), gy_(gy), gz_(gz),
          bx_(bx), by_(by), bz_(bz),
          smem_bytes_(smem_bytes),
          active_(false),
          start_(nullptr),
          stop_(nullptr) {
        const char* out_path = std::getenv("CUDA_XRAY_CAPTURE_OUT");
        if (!out_path || !out_path[0]) {
            return;
        }
        out_path_ = out_path;
        shapes_buf_[0] = '\0';
        if (shapes_kv_fmt && shapes_kv_fmt[0]) {
            va_list args;
            va_start(args, shapes_kv_fmt);
            std::vsnprintf(shapes_buf_, sizeof(shapes_buf_), shapes_kv_fmt, args);
            va_end(args);
        }
        if (cudaEventCreate(&start_) == cudaSuccess && cudaEventCreate(&stop_) == cudaSuccess) {
            if (cudaEventRecord(start_, stream_) == cudaSuccess) {
                active_ = true;
            }
        }
        if (!active_) {
            if (start_) cudaEventDestroy(start_);
            if (stop_) cudaEventDestroy(stop_);
            start_ = nullptr;
            stop_ = nullptr;
        }
    }

    ~ScopedCudaEventLaunchTimer() {
        if (!active_) {
            return;
        }
        double dur_us = -1.0;
        if (cudaEventRecord(stop_, stream_) == cudaSuccess &&
            cudaEventSynchronize(stop_) == cudaSuccess) {
            float elapsed_ms = 0.0f;
            if (cudaEventElapsedTime(&elapsed_ms, start_, stop_) == cudaSuccess && elapsed_ms >= 0.0f) {
                dur_us = static_cast<double>(elapsed_ms) * 1000.0;
            }
        }
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
        write_launch_json_line(
            out_path_.c_str(), kernel_name_,
            gx_, gy_, gz_, bx_, by_, bz_,
            smem_bytes_, false, dur_us, shapes_buf_);
    }

    ScopedCudaEventLaunchTimer(const ScopedCudaEventLaunchTimer&) = delete;
    ScopedCudaEventLaunchTimer& operator=(const ScopedCudaEventLaunchTimer&) = delete;

private:
    cudaStream_t stream_;
    const char* kernel_name_;
    unsigned int gx_, gy_, gz_;
    unsigned int bx_, by_, bz_;
    size_t smem_bytes_;
    bool active_;
    cudaEvent_t start_;
    cudaEvent_t stop_;
    std::string out_path_;
    char shapes_buf_[1024];
};
#endif  // defined(__CUDACC__) || defined(CUDA_XRAY_ENABLE_CUDA_EVENTS)

}  // namespace cuda_xray

#define CUDA_XRAY_RECORD_LAUNCH(kernel_name, grid_dim, block_dim, smem_bytes, shapes_fmt, ...) \
    ::cuda_xray::record_launch_json(                                                           \
        (kernel_name),                                                                         \
        (grid_dim).x, (grid_dim).y, (grid_dim).z,                                              \
        (block_dim).x, (block_dim).y, (block_dim).z,                                           \
        static_cast<size_t>(smem_bytes),                                                       \
        false,                                                                                 \
        (shapes_fmt), ##__VA_ARGS__)

#define CUDA_XRAY_RECORD_TIMED_LAUNCH(kernel_name, grid_dim, block_dim, smem_bytes, duration_us, shapes_fmt, ...) \
    ::cuda_xray::record_launch_json_timed(                                                                        \
        (kernel_name),                                                                                            \
        (grid_dim).x, (grid_dim).y, (grid_dim).z,                                                                 \
        (block_dim).x, (block_dim).y, (block_dim).z,                                                              \
        static_cast<size_t>(smem_bytes),                                                                          \
        false,                                                                                                    \
        static_cast<double>(duration_us),                                                                         \
        (shapes_fmt), ##__VA_ARGS__)

#define CUDA_XRAY_RECORD_GRAPH_LAUNCH(kernel_name, grid_dim, block_dim, smem_bytes, shapes_fmt, ...) \
    ::cuda_xray::record_launch_json(                                                                 \
        (kernel_name),                                                                               \
        (grid_dim).x, (grid_dim).y, (grid_dim).z,                                                    \
        (block_dim).x, (block_dim).y, (block_dim).z,                                                 \
        static_cast<size_t>(smem_bytes),                                                             \
        true,                                                                                        \
        (shapes_fmt), ##__VA_ARGS__)

#define CUDA_XRAY_PRINT_FALLBACK_TIMING(kernel_name, duration_us) \
    ::cuda_xray::print_fallback_timing_json((kernel_name), static_cast<double>(duration_us))

#if defined(__CUDACC__) || defined(CUDA_XRAY_ENABLE_CUDA_EVENTS)
#define CUDA_XRAY_CONCAT_IMPL_(a, b) a##b
#define CUDA_XRAY_CONCAT_(a, b) CUDA_XRAY_CONCAT_IMPL_(a, b)
#define CUDA_XRAY_TIME_LAUNCH(stream, kernel_name, grid_dim, block_dim, smem_bytes, shapes_fmt, ...) \
    ::cuda_xray::ScopedCudaEventLaunchTimer CUDA_XRAY_CONCAT_(_cuda_xray_timer_, __LINE__)(          \
        (stream), (kernel_name),                                                                     \
        (grid_dim).x, (grid_dim).y, (grid_dim).z,                                                    \
        (block_dim).x, (block_dim).y, (block_dim).z,                                                 \
        static_cast<size_t>(smem_bytes),                                                             \
        (shapes_fmt), ##__VA_ARGS__)
#endif

#endif  // CUDA_XRAY_HOOK_H
