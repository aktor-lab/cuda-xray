/* LD_PRELOAD CUDA kernel launch interceptor for arbitrary unmodified CUDA binaries.
 *
 * Build (CPU-only):
 *   cc -O2 -shared -fPIC cuda_xray_capture_hook.c -o libcuda_xray_capture.so -ldl -pthread
 *
 * Run:
 *   CUDA_XRAY_CAPTURE_OUT=/tmp/launches.jsonl LD_PRELOAD=./libcuda_xray_capture.so ./my_engine ...
 *
 * Intercepts both CUDA Runtime (`cudaLaunchKernel`) and CUDA Driver (`cuLaunchKernel`)
 * via dlsym(RTLD_NEXT, ...) and appends JSONL launch shape records.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    unsigned int x;
    unsigned int y;
    unsigned int z;
} xray_dim3;

typedef int (*cudaLaunchKernel_fn)(
    const void* func,
    xray_dim3 gridDim,
    xray_dim3 blockDim,
    void** args,
    size_t sharedMem,
    void* stream);

typedef int (*cuLaunchKernel_fn)(
    void* f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    void* hStream,
    void** kernelParams,
    void** extra);

static pthread_mutex_t g_capture_lock = PTHREAD_MUTEX_INITIALIZER;

static void log_launch(
    const char* api,
    const void* fn_ptr,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    size_t smem_bytes,
    void* stream) {
    const char* out_path = getenv("CUDA_XRAY_CAPTURE_OUT");
    if (!out_path || !out_path[0]) {
        return;
    }
    Dl_info info;
    memset(&info, 0, sizeof(info));
    const char* sym = NULL;
    if (fn_ptr && dladdr(fn_ptr, &info) != 0 && info.dli_sname) {
        sym = info.dli_sname;
    }
    char fallback_name[64];
    if (!sym) {
        snprintf(fallback_name, sizeof(fallback_name), "%s_%p", api, fn_ptr);
        sym = fallback_name;
    }
    const char* filt = getenv("CUDA_XRAY_CAPTURE_FILTER");
    if (filt && filt[0] && strstr(sym, filt) == NULL) {
        return;
    }
    pthread_mutex_lock(&g_capture_lock);
    FILE* fp = fopen(out_path, "a");
    if (fp) {
        fprintf(
            fp,
            "{\"api\":\"%s\",\"kernel\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
            "\"shared_mem_bytes\":%zu,\"stream\":\"%p\",\"shapes\":{}}\n",
            api, sym, gx, gy, gz, bx, by, bz, smem_bytes, stream);
        fclose(fp);
    }
    pthread_mutex_unlock(&g_capture_lock);
}

int cudaLaunchKernel(
    const void* func,
    xray_dim3 gridDim,
    xray_dim3 blockDim,
    void** args,
    size_t sharedMem,
    void* stream) {
    static cudaLaunchKernel_fn real_fn = NULL;
    if (!real_fn) {
        real_fn = (cudaLaunchKernel_fn)dlsym(RTLD_NEXT, "cudaLaunchKernel");
    }
    log_launch(
        "cudaLaunchKernel", func,
        gridDim.x, gridDim.y, gridDim.z,
        blockDim.x, blockDim.y, blockDim.z,
        sharedMem, stream);
    if (!real_fn) {
        return 1;
    }
    return real_fn(func, gridDim, blockDim, args, sharedMem, stream);
}

int cuLaunchKernel(
    void* f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    void* hStream,
    void** kernelParams,
    void** extra) {
    static cuLaunchKernel_fn real_fn = NULL;
    if (!real_fn) {
        real_fn = (cuLaunchKernel_fn)dlsym(RTLD_NEXT, "cuLaunchKernel");
    }
    log_launch(
        "cuLaunchKernel", f,
        gridDimX, gridDimY, gridDimZ,
        blockDimX, blockDimY, blockDimZ,
        (size_t)sharedMemBytes, hStream);
    if (!real_fn) {
        return 1;
    }
    return real_fn(
        f,
        gridDimX, gridDimY, gridDimZ,
        blockDimX, blockDimY, blockDimZ,
        sharedMemBytes, hStream, kernelParams, extra);
}
