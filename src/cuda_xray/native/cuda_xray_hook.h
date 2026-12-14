/* Header-only C++11/CUDA launch-shape capture hook for arbitrary inference or compute engines.
 *
 * Scope:
 *   - Requires C++11 or newer (uses `namespace`, `<mutex>`, `std::lock_guard`). Not pure C.
 *   - Captures launch geometry (kernel name, grid/block dimensions, shared memory bytes,
 *     CUDA graph flag) and caller-supplied JSON shape key/value pairs ONLY. Does NOT snapshot
 *     GPU device buffers or tensor contents.
 *   - When `CUDA_XRAY_CAPTURE_OUT` is unset or empty, returns immediately after checking the
 *     environment variable (minimal overhead, no file I/O or mutex acquisition).
 *
 * Usage:
 *   #include "cuda_xray_hook.h"
 *   CUDA_XRAY_RECORD_LAUNCH("my_gemm_kernel", grid, block, smem_bytes,
 *                           "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *   // Or for launches recorded inside a CUDA Graph capture:
 *   CUDA_XRAY_RECORD_GRAPH_LAUNCH("my_gemm_kernel", grid, block, smem_bytes,
 *                                 "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *
 * Set environment variable `CUDA_XRAY_CAPTURE_OUT=/path/to/launches.jsonl` to enable.
 * Ingest with `cuda-xray capture --from-jsonl /path/to/launches.jsonl`.
 */
#ifndef CUDA_XRAY_HOOK_H
#define CUDA_XRAY_HOOK_H

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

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
    std::string esc_name = escape_json_string(kernel_name);
    static std::mutex g_mu;
    std::lock_guard<std::mutex> lock(g_mu);
    std::FILE* fp = std::fopen(out_path, "a");
    if (!fp) {
        return;
    }
    std::fprintf(
        fp,
        "{\"kernel\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
        "\"shared_mem_bytes\":%zu,\"in_cuda_graph\":%s,\"shapes\":{%s}}\n",
        esc_name.c_str(),
        gx, gy, gz, bx, by, bz, smem_bytes,
        in_cuda_graph ? "true" : "false",
        shapes_buf);
    std::fclose(fp);
}

}  // namespace cuda_xray

#define CUDA_XRAY_RECORD_LAUNCH(kernel_name, grid_dim, block_dim, smem_bytes, shapes_fmt, ...) \
    ::cuda_xray::record_launch_json(                                                           \
        (kernel_name),                                                                         \
        (grid_dim).x, (grid_dim).y, (grid_dim).z,                                              \
        (block_dim).x, (block_dim).y, (block_dim).z,                                           \
        static_cast<size_t>(smem_bytes),                                                       \
        false,                                                                                 \
        (shapes_fmt), ##__VA_ARGS__)

#define CUDA_XRAY_RECORD_GRAPH_LAUNCH(kernel_name, grid_dim, block_dim, smem_bytes, shapes_fmt, ...) \
    ::cuda_xray::record_launch_json(                                                                 \
        (kernel_name),                                                                               \
        (grid_dim).x, (grid_dim).y, (grid_dim).z,                                                    \
        (block_dim).x, (block_dim).y, (block_dim).z,                                                 \
        static_cast<size_t>(smem_bytes),                                                             \
        true,                                                                                        \
        (shapes_fmt), ##__VA_ARGS__)

#endif  // CUDA_XRAY_HOOK_H
