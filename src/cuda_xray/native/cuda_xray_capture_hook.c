/* LD_PRELOAD CUDA kernel launch interceptor for dynamically linked CUDA binaries.
 *
 * Build (CPU-only):
 *   cc -O2 -shared -fPIC cuda_xray_capture_hook.c -o libcuda_xray_capture.so -ldl -pthread
 *
 * Run (target binary must link libcudart dynamically, e.g. nvcc --cudart=shared):
 *   CUDA_XRAY_CAPTURE_OUT=/tmp/launches.jsonl LD_PRELOAD=./libcuda_xray_capture.so ./my_engine ...
 *
 * Limitations (explicitly recorded per JSONL event):
 *   - CUDA 13.1+ shared-runtime `<<<...>>>` kernels (compiled with `nvcc --cudart=shared`) are
 *     UNSUPPORTED by LD_PRELOAD interposition: CUDA 13.1 lowers `<<<...>>>` to symbol-versioned
 *     internal `__cudaLaunchKernel@libcudart.so.13` / `__cudaLaunchKernel_ptsz@libcudart.so.13`
 *     taking an opaque `cudaKernel_t` handle (not host `const void*`), bypassing `cudaLaunchKernel`.
 *     Use Nsight Systems (`cuda-xray capture --from-nsys` / `cuda-xray profile --nsys-sqlite`)
 *     or compile-time `native/cuda_xray_hook.h` for CUDA 13.1+ binaries.
 *   - Static cudart_static binaries bind cudaLaunchKernel locally outside LD_PRELOAD.
 *   - Driver cuLaunchKernel receives an opaque CUfunction handle whose kernel name cannot be
 *     symbol-resolved via dladdr unless cuFuncGetName is available; semantic tensor shapes
 *     (M/N/K) are unavailable at the launch-API boundary (use cuda_xray_hook.h for those).
 *   - Regex kernel filtering is performed once in Python (capture.py), not via literal strstr here.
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

typedef int (*cuFuncGetName_fn)(const char** name, void* hfunc);

static pthread_mutex_t g_capture_lock = PTHREAD_MUTEX_INITIALIZER;

static void log_launch(
    const char* api,
    const void* fn_ptr,
    const char* explicit_name,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    size_t smem_bytes,
    void* stream) {
    const char* out_path = getenv("CUDA_XRAY_CAPTURE_OUT");
    if (!out_path || !out_path[0]) {
        return;
    }
    const char* sym = (explicit_name && explicit_name[0]) ? explicit_name : NULL;
    int resolved = (sym != NULL) ? 1 : 0;
    if (!sym && fn_ptr) {
        Dl_info info;
        memset(&info, 0, sizeof(info));
        if (dladdr(fn_ptr, &info) != 0 && info.dli_sname) {
            sym = info.dli_sname;
            resolved = 1;
        }
    }
    char fallback_name[64];
    if (!sym) {
        snprintf(fallback_name, sizeof(fallback_name), "%s_%p", api, fn_ptr);
        sym = fallback_name;
    }
    pthread_mutex_lock(&g_capture_lock);
    FILE* fp = fopen(out_path, "a");
    if (fp) {
        fprintf(
            fp,
            "{\"api\":\"%s\",\"kernel\":\"%s\",\"symbol_resolved\":%s,"
            "\"semantic_shapes_available\":false,"
            "\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
            "\"shared_mem_bytes\":%zu,\"stream\":\"%p\",\"shapes\":{}}\n",
            api, sym, resolved ? "true" : "false",
            gx, gy, gz, bx, by, bz, smem_bytes, stream);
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
        "cudaLaunchKernel", func, NULL,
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
    static cuFuncGetName_fn get_name_fn = NULL;
    static int looked_up_name = 0;
    if (!real_fn) {
        real_fn = (cuLaunchKernel_fn)dlsym(RTLD_NEXT, "cuLaunchKernel");
    }
    if (!looked_up_name) {
        get_name_fn = (cuFuncGetName_fn)dlsym(RTLD_NEXT, "cuFuncGetName");
        looked_up_name = 1;
    }
    const char* cu_name = NULL;
    if (get_name_fn && f) {
        if (get_name_fn(&cu_name, f) != 0) {
            cu_name = NULL;
        }
    }
    log_launch(
        "cuLaunchKernel", f, cu_name,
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
