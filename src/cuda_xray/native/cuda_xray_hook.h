/* Header-only C/C++/CUDA shape capture hook for arbitrary inference or compute engines.
 *
 * Usage:
 *   #include "cuda_xray_hook.h"
 *   CUDA_XRAY_RECORD_LAUNCH("my_gemm_kernel", grid, block, smem_bytes,
 *                           "\"M\":%d,\"N\":%d,\"K\":%d", M, N, K);
 *
 * Set environment variable CUDA_XRAY_CAPTURE_OUT=/path/to/launches.jsonl to enable.
 * Zero runtime overhead when CUDA_XRAY_CAPTURE_OUT is unset.
 */
#ifndef CUDA_XRAY_HOOK_H
#define CUDA_XRAY_HOOK_H

#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <mutex>

namespace cuda_xray {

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
        kernel_name ? kernel_name : "<unknown>",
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

#endif  // CUDA_XRAY_HOOK_H
