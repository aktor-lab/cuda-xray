"""Fast (<10s) standalone kernel inner-loop benchmarker & scaffold generator (`cuda-xray bench-kernel`).

Eliminates multi-minute full-engine rebuilds and 60+ GB model reloads per kernel edit:
  1. Runs CPU-only `dev-check` on candidate FIRST (cached PTX, spill diff vs baseline, Lachesis
     `verify-sync`) — aborts in ~2-3s BEFORE touching GPU if spills or sync bugs appear.
  2. Compiles standalone binary with `nvcc` (cached by content SHA-256) or invokes `--runner`,
     measures quick warm median latency, verifies numeric parity (`max_abs`, `rel_l2`, `cos`)
     against baseline, and prints a 5-line verdict: `KEEP (+XX.X% standalone, ...)` or `REVERT`.
  3. Supports `--scaffold <kernel_name> --out <bench.cu>` to emit a ready-to-fill standalone
     CUDA benchmark harness with CUDA event timing, L2 flush, and binary FP64 output dump.

Pure Python stdlib. Python 3.9+ compatible.
"""
from __future__ import annotations

import array
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .agent_workflow import run_dev_check
from .chip_profiles import normalize_arch
from .klib_hook import format_promote_winner_tip, format_record_trap_tip
from .methodology import (
    DEFAULT_MAX_KL,
    DEFAULT_PARITY_MODE,
    DEFAULT_SALVAGE_E2E_PCT,
    DEFAULT_SALVAGE_STANDALONE_PCT,
    compute_softmax_kl_delta,
    evaluate_salvage_candidate,
    normalize_parity_mode,
)
from .ptx_cache import CACHE_DIR_ENV, compute_cu_cache_key, get_cache_dir
from .toolchain import discover_cuda_tool, nvcc_arch_flags

BENCH_KERNEL_SCHEMA = "cuda-xray-bench-kernel/1"
SCAFFOLD_SCHEMA = "cuda-xray-bench-scaffold/1"
BENCH_GRADUATE_SCHEMA = "cuda-xray-bench-graduate/1"

MAX_AUTO_OUTPUT_ELEMENTS = 4_194_304  # 4M elems (16 MiB f32) safe cap for unprobed shape auto-inference
_NON_OUTPUT_SHAPE_KEYS: frozenset[str] = frozenset({
    "z", "zeros", "zero_count", "nnz", "seed", "iters", "warmup",
    "stride", "pad", "padding", "dilation", "device", "rank", "world_size",
    "groups", "group_size", "split_k", "splits", "stages", "warps",
    "threads", "ctas", "blocks", "l2_flush_mib",
})

_RE_VALID_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


ODD_TAIL_M_VALUES: tuple[int, ...] = (1, 3, 15, 17)
ODD_TAIL_N_VALUES: tuple[int, ...] = (384, 640, 202112)
VALID_BASELINE_KINDS: tuple[str, ...] = ("autotuned", "untuned", "eager")


def generate_odd_tail_fuzz_shapes(
    base_shapes: Sequence[str] | str | None = None,
    *,
    m_values: Sequence[int] = ODD_TAIL_M_VALUES,
    n_values: Sequence[int] = ODD_TAIL_N_VALUES,
) -> list[str]:
    """Generate odd-block and non-power-of-2 tail fuzz shapes for `race`.

    Includes `M=1,3,15,17` and odd `N>>7` dimensions such as `384` (`384>>7 == 3`)
    and `202112` (`202112>>7 == 1579`, `1579 % 4 == 3`) to expose divergent barrier
    deadlocks and tail-mask bugs before graduation.
    """
    extra_kv: dict[str, int] = {}
    if base_shapes:
        parsed_base = parse_shapes_spec(base_shapes)
        if parsed_base and parsed_base[0] != "default":
            for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\d+)", parsed_base[0]):
                key, val = m.group(1), int(m.group(2))
                if key not in ("M", "N", "m", "n"):
                    extra_kv[key] = val

    out: list[str] = []
    seen: set[str] = set()
    for n_val in n_values:
        for m_val in m_values:
            parts = [f"M={int(m_val)}", f"N={int(n_val)}"]
            for k, v in extra_kv.items():
                parts.append(f"{k}={v}")
            spec = ",".join(parts)
            if spec not in seen:
                seen.add(spec)
                out.append(spec)
    return out


def parse_shapes_spec(shapes: Sequence[str] | str | None) -> list[str]:
    """Normalize single, repeatable, or semicolon-separated `--shapes` specs into an ordered list.

    Supports:
      - Single shape: `"M=1,N=4096"` or `["M=1,N=4096"]`
      - Repeatable shapes: `["M=1,N=4096", "M=4,N=4096"]`
      - Semicolon-separated shapes: `"M=1,N=4096;M=4,N=4096"` or `["M=1,N=4096;M=4,N=4096"]`
      - Mixed combinations of both.
    """
    if shapes is None:
        return ["default"]
    raw_items: list[str]
    if isinstance(shapes, str):
        raw_items = [shapes]
    else:
        raw_items = []
        for item in shapes:
            if isinstance(item, (list, tuple)):
                raw_items.extend(str(sub) for sub in item)
            elif item is not None:
                raw_items.append(str(item))
    parsed: list[str] = []
    for raw in raw_items:
        for part in str(raw).split(";"):
            tok = part.strip()
            if tok:
                parsed.append(tok)
    return parsed or ["default"]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def render_bench_scaffold(kernel_name: str, *, l2_flush_mib: int = 256) -> str:
    """Render a standalone `.cu` microbenchmark harness with CUDA events, L2 flush, and FP64 dump."""
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", str(kernel_name or "my_kernel").strip())
    if not safe_name or not safe_name[0].isalpha() and safe_name[0] != "_":
        safe_name = f"k_{safe_name}"
    flush_mib = max(0, int(l2_flush_mib))
    return f"""// Standalone CUDA kernel microbenchmark scaffold generated by `cuda-xray race --scaffold` (alias `bench-kernel --scaffold`).
// Supports fast inner-loop timing AND `--grad-mode` emitting full RUNNER_CONTRACT graduation fields.
// Compile: nvcc -O3 -arch=sm_120a <this_file>.cu -o bench_{safe_name}
// Run:     ./bench_{safe_name} --shape N=32768 --warmup 5 --iters 30 --dump-out out.f64
// Grad:    ./bench_{safe_name} --grad-mode --mode bench --variant candidate --run-nonce <hex> --shape N=32768
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define XRAY_CUDA_CHECK(expr)                                                     \\
    do {{                                                                          \\
        cudaError_t _err = (expr);                                                \\
        if (_err != cudaSuccess) {{                                                \\
            std::fprintf(stderr, "CUDA error %s:%d: %s\\n", __FILE__, __LINE__,    \\
                         cudaGetErrorString(_err));                               \\
            std::exit(2);                                                         \\
        }}                                                                         \\
    }} while (0)

enum class _XrayL2EvictionMethod {{ DirtyWrite, CleanRead }};

__global__ void _xray_l2_flush_kernel(uint32_t* __restrict__ buf, size_t n) {{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {{
        buf[i] = buf[i] + 1u;
    }}
}}

__device__ __forceinline__ unsigned long long _xray_clean_evict_mix_u4(uint4 v, uint32_t salt) {{
    unsigned long long lo =
        static_cast<unsigned long long>(v.x ^ salt) |
        (static_cast<unsigned long long>(v.y ^ (salt * 2654435761u)) << 32);
    unsigned long long hi =
        static_cast<unsigned long long>(v.z ^ (salt + 0x9e3779b9u)) |
        (static_cast<unsigned long long>(v.w ^ (salt ^ 0xa5a55a5au)) << 32);
    return (lo * 0x9e3779b97f4a7c15ULL) ^ (hi + 0xbf58476d1ce4e5b9ULL);
}}

__global__ void _xray_l2_clean_init_kernel(uint32_t* __restrict__ buf, size_t flush_bytes) {{
    size_t n_words = flush_bytes / sizeof(uint32_t);
    bool aligned16 = (reinterpret_cast<uintptr_t>(buf) & 15u) == 0u;
    size_t n_vec = aligned16 ? (n_words / 4ULL) : 0ULL;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    uint4* vec_buf = reinterpret_cast<uint4*>(buf);
    for (size_t i = idx; i < n_vec; i += stride) {{
        size_t base = i * 4ULL;
        uint4 v;
        v.x = (static_cast<uint32_t>(base + 0ULL) * 2654435761u) ^ 0x9e3779b9u;
        v.y = (static_cast<uint32_t>(base + 1ULL) * 2654435761u) ^ 0x9e3779b9u;
        v.z = (static_cast<uint32_t>(base + 2ULL) * 2654435761u) ^ 0x9e3779b9u;
        v.w = (static_cast<uint32_t>(base + 3ULL) * 2654435761u) ^ 0x9e3779b9u;
        __stwt(vec_buf + i, v);
    }}
    for (size_t i = n_vec * 4ULL + idx; i < n_words; i += stride) {{
        unsigned int w = (static_cast<uint32_t>(i) * 2654435761u) ^ 0x9e3779b9u;
        __stwt(reinterpret_cast<unsigned int*>(buf + i), w);
    }}
    unsigned char* byte_buf = reinterpret_cast<unsigned char*>(buf);
    for (size_t b = n_words * sizeof(uint32_t) + idx; b < flush_bytes; b += stride) {{
        unsigned char val = static_cast<unsigned char>(((b * 131u) ^ 0xA5u) & 0xFFu);
        __stwt(byte_buf + b, val);
    }}
}}

__global__ void _xray_l2_clean_read_kernel(
    const uint32_t* __restrict__ buf,
    size_t flush_bytes,
    uint32_t salt,
    unsigned long long* __restrict__ warp_partials,
    int accumulate
) {{
    size_t n_words = flush_bytes / sizeof(uint32_t);
    bool aligned16 = (reinterpret_cast<uintptr_t>(buf) & 15u) == 0u;
    size_t n_vec = aligned16 ? (n_words / 4ULL) : 0ULL;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    unsigned long long acc = 0ULL;
    const uint4* vec_buf = reinterpret_cast<const uint4*>(buf);
    for (size_t i = idx; i < n_vec; i += stride) {{
        uint4 v = __ldca(vec_buf + i);
        acc += _xray_clean_evict_mix_u4(v, salt);
    }}
    for (size_t i = n_vec * 4ULL + idx; i < n_words; i += stride) {{
        unsigned int w = __ldca(reinterpret_cast<const unsigned int*>(buf + i));
        unsigned long long x = static_cast<unsigned long long>(w ^ salt) + 0x9e3779b97f4a7c15ULL;
        acc += x * 0xbf58476d1ce4e5b9ULL;
    }}
    const unsigned char* byte_buf = reinterpret_cast<const unsigned char*>(buf);
    for (size_t b = n_words * sizeof(uint32_t) + idx; b < flush_bytes; b += stride) {{
        unsigned char v = __ldca(byte_buf + b);
        unsigned long long x = static_cast<unsigned long long>(v ^ (salt & 0xFFu)) + 0x517cc1b727220a95ULL;
        acc += x * 0x94d049bb133111ebULL;
    }}

    for (unsigned int offset = 16u; offset > 0u; offset >>= 1u) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }}
    if ((threadIdx.x & 31u) == 0u) {{
        size_t warp_idx = (static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5)) +
                          static_cast<size_t>(threadIdx.x >> 5);
        unsigned long long out_val = acc;
        if (accumulate != 0) {{
            out_val += __ldcg(warp_partials + warp_idx);
        }}
        __stwt(warp_partials + warp_idx, out_val);
    }}
}}

static std::string _xray_json_escape(const std::string& s) {{
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {{
        if (c == '"' || c == '\\\\') {{
            out.push_back('\\\\');
            out.push_back(static_cast<char>(c));
        }} else if (c >= 0x20) {{
            out.push_back(static_cast<char>(c));
        }}
    }}
    return out;
}}

static bool _xray_parse_l2_eviction_method(_XrayL2EvictionMethod& out, std::string& raw_out) {{
    const char* env = std::getenv("CUDA_XRAY_L2_EVICTION_METHOD");
    if (env == nullptr) {{
        out = _XrayL2EvictionMethod::DirtyWrite;
        raw_out = "dirty_write";
        return true;
    }}
    raw_out = env;
    if (raw_out == "dirty_write") {{
        out = _XrayL2EvictionMethod::DirtyWrite;
        return true;
    }}
    if (raw_out == "clean_read") {{
        out = _XrayL2EvictionMethod::CleanRead;
        return true;
    }}
    return false;
}}

static unsigned int _xray_compute_clean_grid(const cudaDeviceProp& prop, size_t flush_bytes) {{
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
}}

// TODO: Replace this placeholder body with your real `{safe_name}` kernel (or #include your header).
__global__ void {safe_name}(const float* __restrict__ x, float* __restrict__ y, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        float v = x[i];
        y[i] = v * 1.0001f + 0.25f;
    }}
}}

static std::vector<std::pair<std::string, int>> parse_shape_dims(
    const std::string& shape,
    const std::string& shape_json
) {{
    std::vector<std::pair<std::string, int>> dims;
    if (!shape_json.empty()) {{
        size_t pos = 0;
        while ((pos = shape_json.find('"', pos)) != std::string::npos) {{
            size_t end_k = shape_json.find('"', pos + 1);
            if (end_k == std::string::npos) break;
            std::string k = shape_json.substr(pos + 1, end_k - pos - 1);
            size_t colon = shape_json.find(':', end_k + 1);
            if (colon == std::string::npos) break;
            int v = std::atoi(shape_json.c_str() + colon + 1);
            if (!k.empty() && v > 0) dims.push_back({{k, v}});
            pos = colon + 1;
        }}
    }}
    if (dims.empty() && !shape.empty()) {{
        size_t start = 0;
        while (start < shape.size()) {{
            size_t comma = shape.find(',', start);
            std::string tok = shape.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            size_t eq = tok.find('=');
            if (eq != std::string::npos) {{
                std::string k = tok.substr(0, eq);
                int v = std::atoi(tok.c_str() + eq + 1);
                if (!k.empty() && v > 0) dims.push_back({{k, v}});
            }}
            if (comma == std::string::npos) break;
            start = comma + 1;
        }}
    }}
    if (dims.empty()) {{
        int direct = std::atoi(shape.c_str());
        dims.push_back({{"N", direct > 0 ? direct : 32768}});
    }}
    return dims;
}}

static int total_shape_elements(const std::vector<std::pair<std::string, int>>& dims) {{
    int64_t prod = 1;
    for (const auto& kv : dims) prod *= std::max(1, kv.second);
    return static_cast<int>(std::max<int64_t>(1, prod));
}}

static std::string format_cuda_uuid(const cudaUUID_t& u) {{
    char buf[64];
    const unsigned char* b = reinterpret_cast<const unsigned char*>(u.bytes);
    std::snprintf(
        buf, sizeof(buf),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    );
    return std::string(buf);
}}

static double now_epoch_s() {{
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}}

int main(int argc, char** argv) {{
    std::string shape = "N=32768";
    std::string shape_json;
    int warmup = 5;
    int iters = 30;
    int l2_flush_mib = {flush_mib};
    uint64_t seed = 42;
    std::string dump_out;
    std::string input_x_path;
    std::string output_file_path;
    size_t req_canary_bytes = 256;
    size_t req_output_bytes = 0;
    bool grad_mode = false;
    std::string mode = "bench";
    std::string variant = "baseline";
    std::string slot = "r0_s0_baseline";
    std::string run_nonce;
    std::string binary_sha256;
    int device_index = 0;

    for (int i = 1; i < argc; ++i) {{
        std::string a = argv[i];
        if (a == "--shape" && i + 1 < argc) shape = argv[++i];
        else if (a == "--shape-json" && i + 1 < argc) shape_json = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--l2-flush-mib" && i + 1 < argc) l2_flush_mib = std::max(0, std::atoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--dump-out" && i + 1 < argc) dump_out = argv[++i];
        else if (a == "--input-x" && i + 1 < argc) input_x_path = argv[++i];
        else if (a == "--output-file" && i + 1 < argc) output_file_path = argv[++i];
        else if (a == "--canary-bytes" && i + 1 < argc) req_canary_bytes = static_cast<size_t>(std::max(0, std::atoi(argv[++i])));
        else if (a == "--output-bytes" && i + 1 < argc) req_output_bytes = static_cast<size_t>(std::max(0, std::atoi(argv[++i])));
        else if (a == "--grad-mode") grad_mode = true;
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--variant" && i + 1 < argc) variant = argv[++i];
        else if (a == "--slot" && i + 1 < argc) slot = argv[++i];
        else if (a == "--run-nonce" && i + 1 < argc) run_nonce = argv[++i];
        else if (a == "--binary-sha256" && i + 1 < argc) binary_sha256 = argv[++i];
        else if (a == "--device-index" && i + 1 < argc) device_index = std::max(0, std::atoi(argv[++i]));
    }}

    _XrayL2EvictionMethod eviction_method = _XrayL2EvictionMethod::DirtyWrite;
    std::string raw_eviction_method;
    if (!_xray_parse_l2_eviction_method(eviction_method, raw_eviction_method)) {{
        std::fprintf(
            stderr,
            "{{\\"ok\\":false,\\"error\\":\\"invalid CUDA_XRAY_L2_EVICTION_METHOD '%s' (expected 'dirty_write' or 'clean_read')\\"}}\\n",
            _xray_json_escape(raw_eviction_method).c_str()
        );
        return 2;
    }}
    if (eviction_method == _XrayL2EvictionMethod::CleanRead && mode != "diff" && l2_flush_mib <= 0) {{
        std::fprintf(
            stderr,
            "{{\\"ok\\":false,\\"error\\":\\"clean_read L2 eviction requires --l2-flush-mib > 0\\"}}\\n"
        );
        return 2;
    }}

    XRAY_CUDA_CHECK(cudaSetDevice(device_index));
    cudaDeviceProp prop{{}};
    XRAY_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    const std::string dev_uuid = format_cuda_uuid(prop.uuid);
    const int64_t l2_cache_bytes = static_cast<int64_t>(prop.l2CacheSize);
    const int64_t l2_flushed_bytes = static_cast<int64_t>(l2_flush_mib) * 1024LL * 1024LL;
    char sm_arch_buf[32];
    std::snprintf(sm_arch_buf, sizeof(sm_arch_buf), "sm_%d%d", prop.major, prop.minor);

    const auto shape_dims = parse_shape_dims(shape, shape_json);
    const int n = total_shape_elements(shape_dims);
    std::vector<float> h_x(n), h_y(n, 0.0f);
    if (!input_x_path.empty()) {{
        FILE* fin = std::fopen(input_x_path.c_str(), "rb");
        if (!fin) {{
            std::fprintf(stderr, "Failed to open read-only --input-x file: %s\\n", input_x_path.c_str());
            return 2;
        }}
        size_t got = std::fread(h_x.data(), sizeof(float), (size_t)n, fin);
        std::fclose(fin);
        if (got != (size_t)n) {{
            std::fprintf(stderr, "Short read from --input-x (%zu != %d)\\n", got, n);
            return 2;
        }}
    }} else {{
        uint64_t rng = seed ? seed : 1ULL;
        for (int i = 0; i < n; ++i) {{
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            h_x[i] = (static_cast<float>(rng & 0xFFFFu) / 32768.0f) - 1.0f;
        }}
    }}

    // Dual-side output poison canaries (preserving external diff-test canaries when --output-file is provided)
    const size_t canary_bytes = req_canary_bytes;
    const size_t y_bytes = req_output_bytes > 0 ? req_output_bytes : ((size_t)n * sizeof(float));
    std::vector<uint8_t> lead_init(canary_bytes, 0xA5u);
    std::vector<uint8_t> trail_init(canary_bytes, 0x5Au);
    if (!output_file_path.empty()) {{
        FILE* fpre = std::fopen(output_file_path.c_str(), "rb");
        if (fpre) {{
            std::vector<uint8_t> pre_buf(canary_bytes + y_bytes + canary_bytes, 0u);
            size_t got = std::fread(pre_buf.data(), 1, pre_buf.size(), fpre);
            std::fclose(fpre);
            if (got == pre_buf.size()) {{
                std::memcpy(lead_init.data(), pre_buf.data(), canary_bytes);
                std::memcpy(trail_init.data(), pre_buf.data() + canary_bytes + y_bytes, canary_bytes);
            }}
        }}
    }}

    float *d_x = nullptr;
    uint8_t *d_y_raw = nullptr;
    XRAY_CUDA_CHECK(cudaMalloc(&d_x, (size_t)n * sizeof(float)));
    XRAY_CUDA_CHECK(cudaMalloc(&d_y_raw, canary_bytes + y_bytes + canary_bytes));
    float *d_y = reinterpret_cast<float*>(d_y_raw + canary_bytes);
    XRAY_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    if (canary_bytes > 0) {{
        XRAY_CUDA_CHECK(cudaMemcpy(d_y_raw, lead_init.data(), canary_bytes, cudaMemcpyHostToDevice));
        XRAY_CUDA_CHECK(cudaMemcpy(d_y_raw + canary_bytes + y_bytes, trail_init.data(), canary_bytes, cudaMemcpyHostToDevice));
    }}

    uint32_t* d_flush = nullptr;
    size_t flush_elems = 0;
    size_t flush_bytes = 0;
    unsigned int clean_grid = 0;
    size_t clean_num_warps = 0;
    unsigned long long* d_evict_partials = nullptr;
    if (l2_flush_mib > 0) {{
        flush_bytes = static_cast<size_t>(l2_flush_mib) * 1024ULL * 1024ULL;
        flush_elems = flush_bytes / sizeof(uint32_t);
        XRAY_CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
        if (eviction_method == _XrayL2EvictionMethod::CleanRead) {{
            clean_grid = _xray_compute_clean_grid(prop, flush_bytes);
            clean_num_warps = static_cast<size_t>(clean_grid) * 8ULL;
            XRAY_CUDA_CHECK(cudaMalloc(&d_evict_partials, clean_num_warps * sizeof(unsigned long long)));
            _xray_l2_clean_init_kernel<<<clean_grid, 256u>>>(d_flush, flush_bytes);
            XRAY_CUDA_CHECK(cudaGetLastError());
            _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(d_flush, flush_bytes, 0x51a70001u, d_evict_partials, 0);
            XRAY_CUDA_CHECK(cudaGetLastError());
            _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(d_flush, flush_bytes, 0x51a70002u, d_evict_partials, 0);
            XRAY_CUDA_CHECK(cudaGetLastError());
            XRAY_CUDA_CHECK(cudaDeviceSynchronize());
        }} else {{
            XRAY_CUDA_CHECK(cudaMemset(d_flush, 0, flush_bytes));
        }}
    }}

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    for (int w = 0; w < warmup; ++w) {{
        if (eviction_method == _XrayL2EvictionMethod::CleanRead && d_flush && flush_elems > 0) {{
            _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(
                d_flush, flush_bytes, static_cast<uint32_t>(w + 1), d_evict_partials, 0
            );
            XRAY_CUDA_CHECK(cudaGetLastError());
        }}
        {safe_name}<<<blocks, threads>>>(d_x, d_y, n);
    }}
    XRAY_CUDA_CHECK(cudaDeviceSynchronize());
    if (eviction_method == _XrayL2EvictionMethod::CleanRead && d_flush && flush_elems > 0) {{
        _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(d_flush, flush_bytes, 0x51a70003u, d_evict_partials, 0);
        XRAY_CUDA_CHECK(cudaGetLastError());
        XRAY_CUDA_CHECK(cudaDeviceSynchronize());
    }}

    cudaEvent_t ev_start, ev_stop;
    XRAY_CUDA_CHECK(cudaEventCreate(&ev_start));
    XRAY_CUDA_CHECK(cudaEventCreate(&ev_stop));

    const double meas_start_s = now_epoch_s();
    std::vector<double> samples_us;
    samples_us.reserve(iters);
    for (int it = 0; it < iters; ++it) {{
        if (d_flush && flush_elems > 0) {{
            if (eviction_method == _XrayL2EvictionMethod::CleanRead) {{
                _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(
                    d_flush, flush_bytes, 0x1000u + static_cast<uint32_t>(it),
                    d_evict_partials, (it == 0) ? 0 : 1
                );
                XRAY_CUDA_CHECK(cudaGetLastError());
            }} else {{
                _xray_l2_flush_kernel<<<256, 256>>>(d_flush, flush_elems);
                XRAY_CUDA_CHECK(cudaGetLastError());
            }}
        }}
        XRAY_CUDA_CHECK(cudaEventRecord(ev_start));
        {safe_name}<<<blocks, threads>>>(d_x, d_y, n);
        XRAY_CUDA_CHECK(cudaEventRecord(ev_stop));
        XRAY_CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        XRAY_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        samples_us.push_back(static_cast<double>(ms) * 1000.0);
    }}
    const double meas_end_s = now_epoch_s();

    uint64_t l2_eviction_checksum = 0ULL;
    const bool clean_eviction_executed =
        (eviction_method == _XrayL2EvictionMethod::CleanRead && d_evict_partials != nullptr);
    if (clean_eviction_executed) {{
        std::vector<unsigned long long> h_partials(clean_num_warps, 0ULL);
        XRAY_CUDA_CHECK(cudaMemcpy(
            h_partials.data(), d_evict_partials,
            clean_num_warps * sizeof(unsigned long long), cudaMemcpyDeviceToHost
        ));
        for (unsigned long long v : h_partials) {{
            l2_eviction_checksum += static_cast<uint64_t>(v);
        }}
    }}
    const char* reported_eviction_method =
        clean_eviction_executed
            ? "clean_read"
            : ((eviction_method == _XrayL2EvictionMethod::CleanRead) ? "none" : "dirty_write");

    std::vector<uint8_t> lead_chk(canary_bytes, 0u), trail_chk(canary_bytes, 0u);
    if (canary_bytes > 0) {{
        XRAY_CUDA_CHECK(cudaMemcpy(lead_chk.data(), d_y_raw, canary_bytes, cudaMemcpyDeviceToHost));
        XRAY_CUDA_CHECK(cudaMemcpy(trail_chk.data(), d_y_raw + canary_bytes + y_bytes, canary_bytes, cudaMemcpyDeviceToHost));
    }}
    XRAY_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    bool canary_ok = (lead_chk == lead_init) && (trail_chk == trail_init);

    if (!output_file_path.empty()) {{
        FILE* fout = std::fopen(output_file_path.c_str(), "wb");
        if (!fout) {{
            std::fprintf(stderr, "Failed to open --output-file: %s\\n", output_file_path.c_str());
            return 2;
        }}
        if (canary_bytes > 0) std::fwrite(lead_chk.data(), 1, canary_bytes, fout);
        std::fwrite(h_y.data(), 1, y_bytes, fout);
        if (canary_bytes > 0) std::fwrite(trail_chk.data(), 1, canary_bytes, fout);
        std::fclose(fout);
    }}
    if (!dump_out.empty()) {{
        std::vector<double> h_f64(n);
        for (int i = 0; i < n; ++i) h_f64[i] = static_cast<double>(h_y[i]);
        FILE* fp = std::fopen(dump_out.c_str(), "wb");
        if (!fp) {{
            std::fprintf(stderr, "Failed to open dump-out file: %s\\n", dump_out.c_str());
            return 2;
        }}
        std::fwrite(h_f64.data(), sizeof(double), (size_t)n, fp);
        std::fclose(fp);
    }}

    std::vector<double> sorted_s = samples_us;
    std::sort(sorted_s.begin(), sorted_s.end());
    double med = (iters % 2 == 1)
        ? sorted_s[iters / 2]
        : 0.5 * (sorted_s[iters / 2 - 1] + sorted_s[iters / 2]);

    if (grad_mode) {{
        std::printf(
            "{{\\"ok\\": true, \\"mode\\": \\"%s\\", \\"variant\\": \\"%s\\", \\"slot\\": \\"%s\\", "
            "\\"inputs_immutable\\": true, \\"kernel\\": \\"{safe_name}\\", "
            "\\"function_name\\": \\"{safe_name}\\", \\"device\\": \\"%s\\", \\"device_index\\": %d, "
            "\\"device_uuid\\": \\"%s\\", \\"sm_arch\\": \\"%s\\", \\"dtype\\": \\"f32\\", "
            "\\"shape\\": {{",
            mode.c_str(), variant.c_str(), slot.c_str(), prop.name, device_index, dev_uuid.c_str(), sm_arch_buf
        );
        for (size_t di = 0; di < shape_dims.size(); ++di) {{
            std::printf("%s\\"%s\\": %d", (di > 0 ? ", " : ""), shape_dims[di].first.c_str(), shape_dims[di].second);
        }}
        std::printf(
            "}}, \\"output_elements\\": %d, \\"output_bytes\\": %zu, \\"canary_bytes\\": %zu, "
            "\\"warmup\\": %d, \\"warmup_executed\\": %d, \\"iters\\": %d, "
            "\\"l2_cache_bytes\\": %lld, \\"l2_eviction_method\\": \\"%s\\", \\"l2_flushed_bytes\\": %lld, "
            "\\"measurement_start_s\\": %.6f, \\"measurement_end_s\\": %.6f, "
            "\\"run_nonce\\": \\"%s\\", \\"canary_ok\\": %s, ",
            n, y_bytes, canary_bytes, warmup, warmup, iters,
            static_cast<long long>(l2_cache_bytes), reported_eviction_method, static_cast<long long>(l2_flushed_bytes),
            meas_start_s, meas_end_s, run_nonce.c_str(), canary_ok ? "true" : "false"
        );
        if (clean_eviction_executed) {{
            std::printf("\\"l2_eviction_checksum\\": %llu, ", static_cast<unsigned long long>(l2_eviction_checksum));
        }}
        if (!binary_sha256.empty()) {{
            std::printf("\\"binary_sha256\\": \\"%s\\", ", binary_sha256.c_str());
        }}
        std::printf("\\"median_us\\": %.6f, \\"raw_samples_us\\": [", med);
    }} else {{
        std::printf(
            "{{\\"ok\\": true, \\"kernel\\": \\"{safe_name}\\", \\"shape\\": \\"%s\\", \\"warmup\\": %d, "
            "\\"iters\\": %d, \\"median_us\\": %.6f, \\"output_elements\\": %d, "
            "\\"l2_eviction_method\\": \\"%s\\", ",
            shape.c_str(), warmup, iters, med, n, reported_eviction_method
        );
        if (clean_eviction_executed) {{
            std::printf("\\"l2_eviction_checksum\\": %llu, ", static_cast<unsigned long long>(l2_eviction_checksum));
        }}
        std::printf("\\"canary_ok\\": %s, \\"raw_samples_us\\": [", canary_ok ? "true" : "false");
    }}
    for (int i = 0; i < iters; ++i) {{
        std::printf("%s%.6f", (i > 0 ? ", " : ""), samples_us[i]);
    }}
    std::printf("]}}\\n");

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    if (d_evict_partials) cudaFree(d_evict_partials);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_x);
    cudaFree(d_y_raw);
    return canary_ok ? 0 : 2;
}}
"""


def generate_bench_scaffold(
    kernel_name: str,
    *,
    out_path: str | Path | None = None,
    l2_flush_mib: int = 256,
) -> dict[str, Any]:
    """Emit a ready-to-fill standalone `.cu` benchmark harness."""
    kname = str(kernel_name or "").strip()
    if not kname:
        return {
            "schema": SCAFFOLD_SCHEMA,
            "ok": False,
            "error": "--scaffold requires a non-empty kernel name.",
            "exit_code": 1,
        }
    code = render_bench_scaffold(kname, l2_flush_mib=l2_flush_mib)
    written_path: str | None = None
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(code, encoding="utf-8")
        written_path = str(op)
    return {
        "schema": SCAFFOLD_SCHEMA,
        "ok": True,
        "kernel": kname,
        "l2_flush_mib": max(0, int(l2_flush_mib)),
        "out_path": written_path,
        "bytes": len(code.encode("utf-8")),
        "code": None if written_path else code,
        "summary_text": (
            f"Scaffolded standalone CUDA benchmark harness for `{kname}` -> {written_path} ({len(code.encode('utf-8'))} B)"
            if written_path
            else code
        ),
        "exit_code": 0,
    }


def compute_numeric_parity(
    baseline_vals: Sequence[float],
    candidate_vals: Sequence[float],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    parity_mode: str = DEFAULT_PARITY_MODE,
    max_kl: float = DEFAULT_MAX_KL,
) -> dict[str, Any]:
    """Compute `max_abs`, `max_rel`, `rel_l2`, cosine similarity, softmax KL, and mode-aware parity pass."""
    eff_mode = normalize_parity_mode(parity_mode, allow_legacy_tolerance=True)
    eff_atol = 0.0 if eff_mode == "bit_exact" else float(atol)
    eff_rtol = 0.0 if eff_mode == "bit_exact" else float(rtol)
    eff_max_kl = 0.0 if eff_mode == "bit_exact" else float(max_kl)

    n_b = len(baseline_vals)
    n_c = len(candidate_vals)
    if n_b != n_c or n_b == 0:
        return {
            "ok": False,
            "parity_mode": eff_mode,
            "elements": min(n_b, n_c),
            "length_mismatch": n_b != n_c,
            "nonfinite_count": 0,
            "mismatched_elements": abs(n_b - n_c),
            "bitwise_match": False,
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rel_l2": float("inf"),
            "cos": 0.0,
            "kl_delta": float("inf"),
            "max_kl": eff_max_kl,
            "top1_match": False,
            "atol": eff_atol,
            "rtol": eff_rtol,
        }

    max_abs = 0.0
    max_rel = 0.0
    diff_sq = 0.0
    base_sq = 0.0
    cand_sq = 0.0
    dot = 0.0
    nonfinite = 0
    mismatched = 0
    bitwise_match = True

    for a, b in zip(baseline_vals, candidate_vals):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            nonfinite += 1
            mismatched += 1
            bitwise_match = False
            continue
        if fa != fb:
            bitwise_match = False
        diff = abs(fa - fb)
        if diff > max_abs:
            max_abs = diff
        rel = diff / max(abs(fa), 1e-12)
        if rel > max_rel:
            max_rel = rel
        if diff > eff_atol + eff_rtol * abs(fa):
            mismatched += 1
        diff_sq += diff * diff
        base_sq += fa * fa
        cand_sq += fb * fb
        dot += fa * fb

    base_norm = math.sqrt(base_sq)
    cand_norm = math.sqrt(cand_sq)
    diff_norm = math.sqrt(diff_sq)
    if base_norm == 0.0 and cand_norm == 0.0:
        rel_l2 = 0.0 if diff_norm == 0.0 else float("inf")
        cos = 1.0 if diff_norm == 0.0 else 0.0
    else:
        rel_l2 = diff_norm / max(base_norm, 1e-12)
        cos = dot / max(base_norm * cand_norm, 1e-30)
        cos = max(-1.0, min(1.0, cos))

    if nonfinite == 0:
        kl_delta, top1_match = compute_softmax_kl_delta(baseline_vals, candidate_vals)
    else:
        kl_delta, top1_match = float("inf"), False

    if eff_mode == "bit_exact":
        ok = (nonfinite == 0) and bitwise_match and (max_abs == 0.0)
    elif eff_mode == "kl_tol":
        ok = (nonfinite == 0) and (mismatched == 0) and math.isfinite(kl_delta) and (kl_delta <= eff_max_kl)
    else:
        ok = (nonfinite == 0) and (mismatched == 0)

    return {
        "ok": ok,
        "parity_mode": eff_mode,
        "elements": n_b,
        "length_mismatch": False,
        "nonfinite_count": nonfinite,
        "mismatched_elements": mismatched,
        "bitwise_match": bitwise_match,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rel_l2": rel_l2,
        "cos": cos,
        "kl_delta": kl_delta,
        "max_kl": eff_max_kl,
        "top1_match": top1_match,
        "atol": eff_atol,
        "rtol": eff_rtol,
    }


def _read_f64_file(path: Path) -> list[float]:
    raw = path.read_bytes()
    if len(raw) % 8 != 0:
        raise ValueError(f"Output FP64 file {path} has byte length {len(raw)} not divisible by 8.")
    arr = array.array("d")
    arr.frombytes(raw)
    return list(arr)


def _compile_standalone_cu(
    cu_path: Path,
    *,
    arch: str,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> tuple[Path | None, str | None, bool]:
    """Compile a standalone `.cu` file to a content-hashed cached binary via `nvcc`.

    Hashes the `.cu` source plus all transitively `#include`d local `.cuh`/`.h` headers,
    respects explicit `--cache-dir` (putting binaries inside `<cache_dir>/bench-cache`, or
    bypassing cache when disabled via `off`/`none`/`0`), and emits `--generate-code` for
    accelerated `sm_XXa`/`sm_XXf` architectures (avoiding CUDA 13.0 `-arch=sm_121a` base-PTX bugs).
    """
    nvcc = discover_cuda_tool("nvcc")
    if not nvcc and run_fn is None:
        return None, "nvcc not found on PATH; cannot compile standalone .cu benchmark.", False
    nvcc_bin = nvcc or "nvcc"

    explicit_cache = (cache_dir is not None) or (os.environ.get(CACHE_DIR_ENV) is not None)
    base_cache = get_cache_dir(cache_dir)
    cache_disabled = base_cache is None and explicit_cache
    if cache_disabled:
        root = Path(tempfile.mkdtemp(prefix="cuda_xray_bench_nocache_"))
    elif base_cache is not None:
        root = (base_cache / "bench-cache") if explicit_cache else (base_cache.parent / "bench-cache")
    else:
        root = Path(tempfile.gettempdir()) / "cuda-xray-bench-cache"
    root.mkdir(parents=True, exist_ok=True)

    cache_key = compute_cu_cache_key(
        cu_path,
        arch=arch,
        kind="standalone_bin",
        include_dirs=include_dirs,
        defines=defines,
        nvcc_flags=nvcc_flags,
        nvcc_bin=nvcc_bin,
    )
    bin_path = root / f"{cu_path.stem}_{cache_key[:16]}.bin"
    if not cache_disabled and bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path, None, True

    cmd = [nvcc_bin, "-O3", *nvcc_arch_flags(arch, for_compile_and_link=True)]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    for d in defines:
        cmd.extend(["-D", str(d)])
    for fl in nvcc_flags:
        cmd.append(str(fl))
    cmd.extend([str(cu_path), "-o", str(bin_path)])

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    runner = run_fn or subprocess.run
    proc = runner(cmd, capture_output=True, text=True, timeout=120, check=False, env=env)
    rc = proc.returncode if hasattr(proc, "returncode") else int(proc[0])
    stderr = proc.stderr if hasattr(proc, "stderr") else str(proc[2])
    if rc != 0:
        return None, f"nvcc compile failed (rc={rc}): {stderr.strip()[:400]}", False
    return bin_path, None, False


def _parse_runner_json(stdout: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            obj = json.loads(ln)
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"Benchmark runner did not emit a JSON object on stdout: {(stdout or '')[:200]!r}")


def _invoke_bench_arm(
    *,
    arm_label: str,
    binary_path: Path | None,
    runner_template: str | None,
    shape: str,
    warmup: int,
    iters: int,
    dump_path: Path,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute one arm (baseline or candidate) for a single shape and extract timing + output."""
    if runner_template:
        rendered = runner_template.format(
            variant=arm_label,
            binary=str(binary_path or ""),
            shape=shape,
            warmup=warmup,
            iters=iters,
            out_bin=str(dump_path),
        )
        cmd = shlex.split(rendered)
    else:
        assert binary_path is not None
        cmd = [
            str(binary_path),
            "--shape",
            shape,
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
            "--dump-out",
            str(dump_path),
        ]
    runner = run_fn or subprocess.run
    proc = runner(cmd, capture_output=True, text=True, timeout=120, check=False)
    rc = proc.returncode if hasattr(proc, "returncode") else int(proc[0])
    stdout = proc.stdout if hasattr(proc, "stdout") else str(proc[1])
    stderr = proc.stderr if hasattr(proc, "stderr") else str(proc[2])
    if rc != 0:
        raise RuntimeError(f"{arm_label} runner failed (rc={rc}): {stderr.strip()[:300]}")
    obj = _parse_runner_json(stdout)
    if obj.get("ok") is False:
        raise RuntimeError(f"{arm_label} runner reported ok=false: {obj.get('error') or obj}")

    raw_samples = obj.get("raw_samples_us")
    if isinstance(raw_samples, list) and raw_samples:
        samples_f = [float(x) for x in raw_samples]
        med_us = float(statistics.median(samples_f))
    elif obj.get("median_us") is not None:
        med_us = float(obj["median_us"])
        samples_f = [med_us]
    elif obj.get("latency_us") is not None:
        med_us = float(obj["latency_us"])
        samples_f = [med_us]
    else:
        raise ValueError(f"{arm_label} runner JSON missing 'median_us'/'raw_samples_us'")

    if not math.isfinite(med_us) or med_us <= 0.0:
        raise ValueError(f"{arm_label} runner produced non-positive median_us={med_us!r}")

    out_vals: list[float] | None = None
    if isinstance(obj.get("output_values"), list):
        out_vals = [float(x) for x in obj["output_values"]]
    elif dump_path.is_file() and dump_path.stat().st_size > 0:
        out_vals = _read_f64_file(dump_path)
    elif obj.get("output_file"):
        ofp = Path(str(obj["output_file"]))
        if ofp.is_file() and ofp.stat().st_size > 0:
            out_vals = _read_f64_file(ofp)

    return {
        "arm": arm_label,
        "shape": shape,
        "median_us": med_us,
        "raw_samples_us": samples_f,
        "output_values": out_vals,
        "eviction": {
            "l2_eviction_method": obj.get("l2_eviction_method", "unknown"),
            "l2_eviction_checksum": obj.get("l2_eviction_checksum"),
        },
        "reported_parity": {
            k: obj[k]
            for k in (
                "max_abs",
                "max_rel",
                "mismatched_elements",
                "rel_l2",
                "cos",
                "parity_ok",
                "kl_delta",
                "kl_divergence",
                "bitwise_match",
                "all_bitwise_equal",
                "bit_exact",
                "nonfinite_count",
            )
            if k in obj
        },
    }


def _check_reported_parity(
    metrics: Mapping[str, Any], *, parity_mode: str, atol: float, rtol: float, max_kl: float,
) -> dict[str, Any]:
    """Validate summary-only runners when a pair of output buffers is unavailable."""
    def number(key: str, minimum: float = 0.0) -> float:
        value = metrics.get(key)
        if type(value) not in (int, float) or not minimum <= value < math.inf:
            raise ValueError(f"Missing or invalid runner parity metric: {key}")
        return float(value)

    count = metrics.get("nonfinite_count")
    if type(count) is not int or count < 0:
        raise ValueError("Missing or invalid runner parity metric: nonfinite_count")
    ma = number("max_abs")
    flags = [metrics[k] for k in ("bitwise_match", "all_bitwise_equal", "bit_exact") if k in metrics]
    if parity_mode == "bit_exact" and not flags:
        raise ValueError("bit_exact requires an explicit bitwise_match flag")
    if any(type(flag) is not bool or flag != flags[0] for flag in flags):
        raise ValueError("Invalid or contradictory exactness flags")
    mismatches = metrics.get("mismatched_elements", 0)
    if type(mismatches) is not int or mismatches < 0:
        raise ValueError("Invalid runner parity metric: mismatched_elements")
    bitwise = bool(flags and flags[0])
    kl_values = [number(k) for k in ("kl_delta", "kl_divergence") if k in metrics]
    if parity_mode == "kl_tol" and not kl_values:
        raise ValueError("kl_tol requires kl_delta or kl_divergence")
    if len(set(kl_values)) > 1:
        raise ValueError("Contradictory KL measurements")
    ok = metrics.get("parity_ok", True) is True and count == 0 and ma <= atol
    if parity_mode == "bit_exact":
        ok = ok and bitwise
    if parity_mode == "kl_tol":
        ok = ok and max(kl_values) <= max_kl
    result = {
        "ok": ok, "parity_mode": parity_mode, "elements": None,
        "nonfinite_count": count, "bitwise_match": bitwise, "max_abs": ma,
        "max_kl": max_kl, "atol": atol, "rtol": rtol,
    }
    if kl_values:
        result["kl_delta"] = max(kl_values)
    if "mismatched_elements" in metrics:
        result["mismatched_elements"] = mismatches
    for key in ("rel_l2", "max_rel"):
        if key in metrics:
            result[key] = number(key)
    if "cos" in metrics:
        cos_eps = 1e-6
        cos_val = number("cos", -1.0 - cos_eps)
        if cos_val > 1.0 + cos_eps:
            raise ValueError("Invalid runner parity metric: cos")
        result["cos"] = cos_val
    if bitwise and (
        count or mismatches or ma or any(kl_values) or result.get("rel_l2") or result.get("max_rel")
        or not math.isclose(result.get("cos", 1.0), 1.0, abs_tol=1e-7)
    ):
        raise ValueError("Reported errors contradict bitwise equality")
    return result


def _parity_telemetry(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report worst diagnostics only when every shape supplied a value."""
    return {
        "nonfinite_count": sum(p.get("nonfinite_count", 0) for p in rows),
        "kl_delta": max(p["kl_delta"] for p in rows) if rows and all("kl_delta" in p for p in rows) else None,
        "rel_l2": max(p["rel_l2"] for p in rows) if rows and all("rel_l2" in p for p in rows) else None,
        "cos": min(p["cos"] for p in rows) if rows and all("cos" in p for p in rows) else None,
    }


def format_bench_kernel_verdict(res: Mapping[str, Any]) -> str:
    """Format a compact 5-line agent verdict for `cuda-xray bench-kernel`."""
    verdict = str(res.get("verdict") or "REVERT")
    detail = str(res.get("verdict_detail") or verdict)
    elapsed_s = float(res.get("elapsed_s") or 0.0)
    dc = res.get("dev_check") if isinstance(res.get("dev_check"), Mapping) else None
    if dc is not None:
        r = dc.get("resources") if isinstance(dc.get("resources"), Mapping) else {}
        vs = dc.get("verify_sync") if isinstance(dc.get("verify_sync"), Mapping) else {}
        dc_line = (
            f"CPU Pre-Gate: {dc.get('verdict')} (regs={r.get('registers')}, "
            f"lmem={r.get('local_mem_bytes')} B, spills={r.get('spill_stores')}/{r.get('spill_loads')} B, "
            f"sync={vs.get('status')})"
        )
    else:
        dc_line = "CPU Pre-Gate: SKIPPED (precompiled binary or --skip-dev-check)"

    if verdict == "INVALID_INPUT":
        return f"bench-kernel INVALID_INPUT: {res.get('error')}"
    if verdict == "DRY_RUN_CPU_OK":
        return "\n".join([
            f"=== CUDA X-Ray BENCH-KERNEL: {detail} ===",
            dc_line,
            f"Shapes: {', '.join(res.get('shapes') or ['default'])} (warmup={res.get('warmup')}, iters={res.get('iters')})",
            "GPU Execution: SKIPPED (--no-gpu dry-run mode; CPU pre-gate passed)",
            f"Verdict: {detail} | Elapsed: {elapsed_s:.2f}s",
        ])

    timing = res.get("timing") if isinstance(res.get("timing"), Mapping) else {}
    parity = res.get("parity") if isinstance(res.get("parity"), Mapping) else {}
    if not timing:
        aborted_pre = res.get("aborted_before_gpu", True)
        if aborted_pre:
            blockers = (dc.get("blockers") if dc else None) or res.get("errors") or []
            reason = blockers[0].get("message") if (blockers and isinstance(blockers[0], Mapping)) else (
                str(blockers[0]) if blockers else str(res.get("error") or "aborted before GPU")
            )
            return "\n".join([
                f"=== CUDA X-Ray BENCH-KERNEL: {detail} ===",
                dc_line,
                f"Aborted Before GPU: {reason}",
                "Parity: NOT_RUN (fix CPU pre-gate blocker first)",
                f"Verdict: {detail} | Elapsed: {elapsed_s:.2f}s",
            ])
        errs = res.get("errors") or []
        reason = str(errs[0]) if errs else str(res.get("error") or "runner execution failed")
        return "\n".join([
            f"=== CUDA X-Ray BENCH-KERNEL: {detail} ===",
            dc_line,
            f"Runner Failed: {reason}",
            "Parity: NOT_RUN (runner execution failed)",
            f"Verdict: {detail} | Elapsed: {elapsed_s:.2f}s",
        ])

    b_us = float(timing.get("baseline_median_us") or 0.0)
    c_us = float(timing.get("candidate_median_us") or 0.0)
    sp = float(timing.get("speedup_pct") or 0.0)
    p_ok = bool(parity.get("ok"))
    max_abs = parity.get("max_abs")
    rel_l2 = parity.get("rel_l2")
    cos = parity.get("cos")
    ma_s = f"{float(max_abs):.3e}" if isinstance(max_abs, (int, float)) and math.isfinite(float(max_abs)) else "n/a"
    rl_s = f"{float(rel_l2):.3e}" if isinstance(rel_l2, (int, float)) and math.isfinite(float(rel_l2)) else "n/a"
    cs_s = f"{float(cos):.6f}" if isinstance(cos, (int, float)) and math.isfinite(float(cos)) else "n/a"

    lines = [
        f"=== CUDA X-Ray BENCH-KERNEL: {detail} ===",
        dc_line,
        f"Timing (warm={res.get('warmup')}, iters={res.get('iters')}): base={b_us:.2f} us -> cand={c_us:.2f} us ({sp:+.1f}% standalone)",
    ]
    per_shape = res.get("per_shape")
    if isinstance(per_shape, list) and len(per_shape) > 1:
        parts = [
            f"{ps.get('shape')}: {float(ps.get('speedup_pct') or 0.0):+.1f}%"
            for ps in per_shape
            if isinstance(ps, Mapping)
        ]
        lines.append(f"Shapes ({len(per_shape)}): {', '.join(parts)}")
    lines.extend([
        f"Parity: {'PASS' if p_ok else 'FAIL'} (max_abs={ma_s}, rel_l2={rl_s}, cos={cs_s}, atol={parity.get('atol')}, rtol={parity.get('rtol')})",
        f"Verdict: {detail} | Elapsed: {elapsed_s:.2f}s",
    ])
    return "\n".join(lines)


def run_bench_kernel(
    *,
    baseline: str | Path | None = None,
    candidate: str | Path | None = None,
    runner: str | None = None,
    shapes: Sequence[str] | str = (),
    entry: str | None = None,
    arch: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    atol: float = 1e-4,
    rtol: float = 1e-4,
    parity_mode: str = DEFAULT_PARITY_MODE,
    max_kl: float = DEFAULT_MAX_KL,
    salvage_standalone_pct: float = DEFAULT_SALVAGE_STANDALONE_PCT,
    salvage_e2e_pct: float = DEFAULT_SALVAGE_E2E_PCT,
    min_gain_pct: float = 0.0,
    warmup: int = 5,
    iters: int = 30,
    no_gpu: bool = False,
    fuzz_odd_tails: bool = False,
    allow_spills: bool = False,
    skip_dev_check: bool = False,
    cache_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
    dev_check_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run the <10s standalone kernel inner loop: CPU dev-check -> compile/run -> parity + verdict."""
    t0 = time.perf_counter()
    norm_arch = normalize_arch(arch or "sm_120a")
    eff_shapes = parse_shapes_spec(shapes)
    fuzz_shapes: list[str] = []
    if fuzz_odd_tails:
        fuzz_shapes = generate_odd_tail_fuzz_shapes(eff_shapes)
        base_clean = [] if eff_shapes == ["default"] else list(eff_shapes)
        merged: list[str] = []
        seen_s: set[str] = set()
        for s in base_clean + fuzz_shapes:
            if s not in seen_s:
                seen_s.add(s)
                merged.append(s)
        eff_shapes = merged or ["default"]

    if not runner and (baseline is None or candidate is None):
        return {
            "schema": BENCH_KERNEL_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": "Provide --baseline <base.cu-or-bin> and --candidate <cand.cu-or-bin> (or --runner <cmd>, or --scaffold <name>).",
            "exit_code": 1,
        }

    base_p = Path(baseline) if baseline is not None else None
    cand_p = Path(candidate) if candidate is not None else None
    if base_p is not None and not base_p.is_file():
        return {
            "schema": BENCH_KERNEL_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Baseline file not found: {base_p}",
            "exit_code": 1,
        }
    if cand_p is not None and not cand_p.is_file():
        return {
            "schema": BENCH_KERNEL_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Candidate file not found: {cand_p}",
            "exit_code": 1,
        }

    # Step 1: CPU-only `dev-check` pre-gate on candidate `.cu`/`.ptx` BEFORE touching GPU!
    dc_res: dict[str, Any] | None = None
    if not skip_dev_check and cand_p is not None and cand_p.suffix.lower() in (".cu", ".ptx"):
        base_for_dc = base_p if (base_p is not None and base_p.suffix.lower() in (".cu", ".ptx", ".json")) else None
        dc_caller = dev_check_fn or run_dev_check
        dc_res = dc_caller(
            cand_p,
            arch=norm_arch,
            entry=entry,
            baseline_path=base_for_dc,
            include_dirs=include_dirs,
            defines=defines,
            nvcc_flags=nvcc_flags,
            allow_spills=allow_spills,
            cache_dir=cache_dir,
        )
        if not dc_res.get("ok") or dc_res.get("verdict") != "GO_TO_GPU":
            elapsed_s = round(time.perf_counter() - t0, 3)
            res: dict[str, Any] = {
                "schema": BENCH_KERNEL_SCHEMA,
                "ok": False,
                "verdict": "REVERT",
                "verdict_detail": "REVERT (DEV_CHECK_FAILED — aborted before GPU)",
                "aborted_before_gpu": True,
                "arch": norm_arch,
                "baseline": str(base_p) if base_p else None,
                "candidate": str(cand_p),
                "shapes": eff_shapes,
                "warmup": int(warmup),
                "iters": int(iters),
                "dev_check": dc_res,
                "timing": None,
                "parity": None,
                "runtime_verified": False,
                "elapsed_s": elapsed_s,
                "exit_code": 2,
            }
            res["summary_text"] = format_bench_kernel_verdict(res)
            first_b = (dc_res.get("blockers") or [{}])[0]
            trap_sym = (
                str(first_b.get("code") or "FIX_BEFORE_GPU")
                if isinstance(first_b, Mapping)
                else "FIX_BEFORE_GPU"
            )
            trap_why = (
                str(first_b.get("message") or "CPU pre-gate spill or sync failure")
                if isinstance(first_b, Mapping)
                else "CPU pre-gate spill or sync failure"
            )
            trap_tip = format_record_trap_tip(
                trap_id=f"{entry or cand_p.stem}_{trap_sym.lower()}",
                arch=norm_arch,
                op="<op>",
                symptom=trap_sym,
                why=trap_why,
            )
            if trap_tip:
                res["summary_text"] += f"\n  {trap_tip}"
            if out_path is not None:
                op = Path(out_path)
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            return res

    if no_gpu:
        elapsed_s = round(time.perf_counter() - t0, 3)
        res = {
            "schema": BENCH_KERNEL_SCHEMA,
            "ok": True,
            "verdict": "DRY_RUN_CPU_OK",
            "verdict_detail": "DRY_RUN_CPU_OK (CPU pre-gate passed; GPU skipped via --no-gpu)",
            "aborted_before_gpu": False,
            "arch": norm_arch,
            "baseline": str(base_p) if base_p else None,
            "candidate": str(cand_p) if cand_p else None,
            "runner": runner,
            "shapes": eff_shapes,
            "warmup": int(warmup),
            "iters": int(iters),
            "dev_check": dc_res,
            "timing": None,
            "parity": None,
            "runtime_verified": False,
            "elapsed_s": elapsed_s,
            "exit_code": 0,
        }
        res["summary_text"] = format_bench_kernel_verdict(res)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    # Step 2: Compile standalone `.cu` files if needed (unless `--runner` handles invocation directly)
    base_bin = base_p
    cand_bin = cand_p
    compile_cache_hits: dict[str, bool] = {}
    if not runner:
        if base_p is not None and base_p.suffix.lower() == ".cu":
            b_bin, b_err, b_hit = _compile_standalone_cu(
                base_p,
                arch=norm_arch,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                cache_dir=cache_dir,
                run_fn=run_fn,
            )
            if b_err or b_bin is None:
                elapsed_s = round(time.perf_counter() - t0, 3)
                res = {
                    "schema": BENCH_KERNEL_SCHEMA,
                    "ok": False,
                    "verdict": "REVERT",
                    "verdict_detail": "REVERT (BASELINE_COMPILE_FAILED)",
                    "aborted_before_gpu": True,
                    "error": b_err,
                    "errors": [b_err],
                    "arch": norm_arch,
                    "dev_check": dc_res,
                    "timing": None,
                    "parity": None,
                    "runtime_verified": False,
                    "elapsed_s": elapsed_s,
                    "exit_code": 2,
                }
                res["summary_text"] = format_bench_kernel_verdict(res)
                return res
            base_bin = b_bin
            compile_cache_hits["baseline"] = b_hit
        if cand_p is not None and cand_p.suffix.lower() == ".cu":
            c_bin, c_err, c_hit = _compile_standalone_cu(
                cand_p,
                arch=norm_arch,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                cache_dir=cache_dir,
                run_fn=run_fn,
            )
            if c_err or c_bin is None:
                elapsed_s = round(time.perf_counter() - t0, 3)
                res = {
                    "schema": BENCH_KERNEL_SCHEMA,
                    "ok": False,
                    "verdict": "REVERT",
                    "verdict_detail": "REVERT (CANDIDATE_COMPILE_FAILED)",
                    "aborted_before_gpu": True,
                    "error": c_err,
                    "errors": [c_err],
                    "arch": norm_arch,
                    "dev_check": dc_res,
                    "timing": None,
                    "parity": None,
                    "runtime_verified": False,
                    "elapsed_s": elapsed_s,
                    "exit_code": 2,
                }
                res["summary_text"] = format_bench_kernel_verdict(res)
                return res
            cand_bin = c_bin
            compile_cache_hits["candidate"] = c_hit

    # Step 3: Execute shapes, collect warm median timings & numeric parity
    eff_parity_mode = normalize_parity_mode(parity_mode, allow_legacy_tolerance=True)
    eff_atol = 0.0 if eff_parity_mode == "bit_exact" else float(atol)
    eff_rtol = 0.0 if eff_parity_mode == "bit_exact" else float(rtol)
    eff_max_kl = 0.0 if eff_parity_mode == "bit_exact" else float(max_kl)

    per_shape: list[dict[str, Any]] = []
    ratios: list[float] = []
    worst_max_abs = 0.0
    all_bitwise_match = True
    all_parity_ok = True
    any_parity_checked = False

    try:
        with tempfile.TemporaryDirectory(prefix="cuda_xray_bench_") as tmpdir:
            td = Path(tmpdir)
            for idx, shp in enumerate(eff_shapes):
                b_out = td / f"base_{idx}.f64"
                c_out = td / f"cand_{idx}.f64"
                b_arm = _invoke_bench_arm(
                    arm_label="baseline",
                    binary_path=base_bin,
                    runner_template=runner,
                    shape=shp,
                    warmup=int(warmup),
                    iters=int(iters),
                    dump_path=b_out,
                    run_fn=run_fn,
                )
                c_arm = _invoke_bench_arm(
                    arm_label="candidate",
                    binary_path=cand_bin,
                    runner_template=runner,
                    shape=shp,
                    warmup=int(warmup),
                    iters=int(iters),
                    dump_path=c_out,
                    run_fn=run_fn,
                )

                b_med = float(b_arm["median_us"])
                c_med = float(c_arm["median_us"])
                sp_pct = (b_med - c_med) / b_med * 100.0
                ratios.append(b_med / c_med)

                if b_arm["output_values"] is not None and c_arm["output_values"] is not None:
                    p_info = compute_numeric_parity(
                        b_arm["output_values"],
                        c_arm["output_values"],
                        atol=eff_atol,
                        rtol=eff_rtol,
                        parity_mode=eff_parity_mode,
                        max_kl=eff_max_kl,
                    )
                    any_parity_checked = True
                elif c_arm["reported_parity"]:
                    p_info = _check_reported_parity(
                        c_arm["reported_parity"], parity_mode=eff_parity_mode,
                        atol=eff_atol, rtol=eff_rtol, max_kl=eff_max_kl,
                    )
                    any_parity_checked = True
                else:
                    p_info = {
                        "ok": False,
                        "parity_mode": eff_parity_mode,
                        "error": "No output buffer or parity metrics emitted by baseline/candidate.",
                        "bitwise_match": False,
                        "max_abs": float("inf"),
                        "rel_l2": float("inf"),
                        "cos": 0.0,
                        "kl_delta": float("inf"),
                        "max_kl": eff_max_kl,
                        "atol": eff_atol,
                        "rtol": eff_rtol,
                    }

                if not p_info["ok"]:
                    all_parity_ok = False
                if p_info.get("bitwise_match") is False:
                    all_bitwise_match = False
                if isinstance(p_info.get("max_abs"), (int, float)):
                    worst_max_abs = max(worst_max_abs, float(p_info["max_abs"]))

                per_shape.append({
                    "shape": shp,
                    "eviction": {"baseline": b_arm.get("eviction"), "candidate": c_arm.get("eviction")},
                    "baseline_median_us": round(b_med, 4),
                    "candidate_median_us": round(c_med, 4),
                    "speedup_pct": round(sp_pct, 3),
                    "parity": p_info,
                })
    except (RuntimeError, ValueError, OSError) as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        res = {
            "schema": BENCH_KERNEL_SCHEMA,
            "ok": False,
            "verdict": "REVERT",
            "verdict_detail": "REVERT (RUNNER_EXECUTION_FAILED)",
            "aborted_before_gpu": False,
            "error": str(exc),
            "errors": [str(exc)],
            "arch": norm_arch,
            "dev_check": dc_res,
            "timing": None,
            "parity": None,
            "runtime_verified": False,
            "elapsed_s": elapsed_s,
            "exit_code": 2,
        }
        res["summary_text"] = format_bench_kernel_verdict(res)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    geom_ratio = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    agg_speedup_pct = (1.0 - (1.0 / geom_ratio)) * 100.0
    agg_base_us = statistics.median([s["baseline_median_us"] for s in per_shape])
    agg_cand_us = statistics.median([s["candidate_median_us"] for s in per_shape])

    parity_summary = {
        "ok": bool(all_parity_ok and any_parity_checked),
        "parity_mode": eff_parity_mode,
        "bitwise_match": all_bitwise_match,
        **_parity_telemetry([row["parity"] for row in per_shape]),
        "max_kl": eff_max_kl,
        "max_abs": worst_max_abs,
        "atol": eff_atol,
        "rtol": eff_rtol,
    }
    timing_summary = {
        "baseline_median_us": round(agg_base_us, 4),
        "candidate_median_us": round(agg_cand_us, 4),
        "speedup_pct": round(agg_speedup_pct, 2),
        "speedup_x": round(geom_ratio, 4),
        "min_gain_pct": float(min_gain_pct),
    }

    salvage = evaluate_salvage_candidate(
        speedup_pct=agg_speedup_pct,
        parity_ok=bool(parity_summary["ok"]),
        kl_ok=True,
        bug_category="PARITY_FAIL" if not parity_summary["ok"] else "NONE",
        failure_summary=f"Standalone race parity check failed (max_abs={worst_max_abs:.3e}, parity_mode={eff_parity_mode})",
        standalone_threshold_pct=salvage_standalone_pct,
        e2e_threshold_pct=salvage_e2e_pct,
        candidate_label=str(cand_p.name) if cand_p else None,
    )

    if not parity_summary["ok"]:
        if salvage["is_salvage_candidate"]:
            verdict = "SALVAGE_CANDIDATE"
            detail = (
                f"SALVAGE_CANDIDATE ({agg_speedup_pct:+.1f}% standalone / PARITY_FAIL, "
                f"max_abs={worst_max_abs:.3e} -- preserve branch & isolate first-diff bug before revert)"
            )
            exit_code = 2
        else:
            verdict = "REVERT"
            detail = f"REVERT ({agg_speedup_pct:+.1f}% / PARITY_FAIL, max_abs={worst_max_abs:.3e})"
            exit_code = 2
    elif agg_speedup_pct > float(min_gain_pct):
        verdict = "KEEP"
        detail = f"KEEP ({agg_speedup_pct:+.1f}% standalone, max_abs={worst_max_abs:.3e})"
        exit_code = 0
    else:
        verdict = "REVERT"
        detail = f"REVERT ({agg_speedup_pct:+.1f}% standalone, max_abs={worst_max_abs:.3e})"
        exit_code = 2

    elapsed_s = round(time.perf_counter() - t0, 3)
    res = {
        "schema": BENCH_KERNEL_SCHEMA,
        "ok": verdict == "KEEP",
        "verdict": verdict,
        "verdict_detail": detail,
        "parity_mode": eff_parity_mode,
        "aborted_before_gpu": False,
        "arch": norm_arch,
        "baseline": str(base_p) if base_p else None,
        "candidate": str(cand_p) if cand_p else None,
        "runner": runner,
        "shapes": eff_shapes,
        "warmup": int(warmup),
        "iters": int(iters),
        "compile_cache_hits": compile_cache_hits,
        "dev_check": dc_res,
        "timing": timing_summary,
        "parity": parity_summary,
        "per_shape": per_shape,
        "runtime_verified": True,
        "elapsed_s": elapsed_s,
        "exit_code": exit_code,
    }
    if salvage["is_salvage_candidate"]:
        res["preserve_branch"] = True
        res["branch_metadata"] = salvage["branch_metadata"]
        res["salvage_guidance"] = salvage["salvage_guidance"]
    res["summary_text"] = format_bench_kernel_verdict(res)
    if not parity_summary["ok"]:
        trap_tip = format_record_trap_tip(
            trap_id=f"{entry or (cand_p.stem if cand_p else 'kernel')}_{verdict.lower()}",
            arch=norm_arch,
            op="<op>",
            symptom=f"{verdict} ({agg_speedup_pct:+.1f}% parity fail)",
            why=f"max_abs={worst_max_abs:.3e} in {eff_parity_mode}",
        )
        if trap_tip:
            res["summary_text"] += f"\n  {trap_tip}"
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _eval_safe_elements_expr(expr: str, shape: Mapping[str, int]) -> int:
    """Safely evaluate a positive integer arithmetic expression over shape keys (e.g. `T*K`, `M*N`)."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in shape:
                return int(shape[node.id])
            raise ValueError(f"Unknown shape key {node.id!r} in --output-elements expression {expr!r} (known: {sorted(shape)})")
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add, ast.Sub, ast.FloorDiv)):
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if rv <= 0:
                raise ValueError(f"Division by non-positive value in --output-elements expression {expr!r}")
            return lv // rv
        raise ValueError(f"Unsupported syntax in --output-elements expression {expr!r}")

    val = _eval(tree)
    if val <= 0:
        raise ValueError(f"--output-elements expression {expr!r} evaluated to non-positive {val}")
    return val


def _parse_output_elements_override(
    raw: int | str,
    base_shape: Mapping[str, int],
) -> tuple[int, int | str]:
    """Parse explicit `--output-elements` integer or shape-key expression (e.g. `2048` or `T*K`)."""
    if isinstance(raw, bool):
        raise ValueError("output_elements must be a positive integer or shape expression")
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f"output_elements must be > 0, got {raw}")
        return raw, raw
    s = str(raw).strip()
    if not s:
        raise ValueError("output_elements cannot be empty")
    if s.isdigit():
        iv = int(s)
        if iv <= 0:
            raise ValueError(f"output_elements must be > 0, got {iv}")
        return iv, iv
    val = _eval_safe_elements_expr(s, base_shape)
    return val, s


def _estimate_output_elements(
    base_shape: Mapping[str, int],
) -> tuple[int, int | str, str, str | None]:
    """Safely estimate `(output_elements, output_elements_expr, source, warning)` without multiplying metadata/huge dims."""
    if not base_shape:
        return 32768, 32768, "default", None

    raw_prod = 1
    for v in base_shape.values():
        raw_prod *= max(1, int(v))

    # 1. Strip non-output metadata keys (e.g. Z/zeros/nnz/seed/split_k) when spatial keys exist
    spatial = {k: int(v) for k, v in base_shape.items() if k.lower() not in _NON_OUTPUT_SHAPE_KEYS}
    if not spatial:
        spatial = {k: int(v) for k, v in base_shape.items()}

    # 2. For classic GEMM shapes {M, N, K} (or {B, M, N, K}), exclude reduction dim K from output elements
    low_to_key = {k.lower(): k for k in spatial}
    if {"m", "n", "k"}.issubset(low_to_key.keys()):
        spatial = {k: v for k, v in spatial.items() if k.lower() != "k"}

    spatial_prod = 1
    for v in spatial.values():
        spatial_prod *= max(1, int(v))

    if spatial_prod <= MAX_AUTO_OUTPUT_ELEMENTS:
        expr: int | str = "*".join(str(k) for k in spatial.keys())
        src = "shape_product" if len(spatial) == len(base_shape) else "shape_spatial_product"
        return spatial_prod, expr, src, None

    # 3. Huge multi-key product (e.g. T=1,L=131072,K=2048,Z=130000 -> 34.9T): NEVER multiply all keys!
    if {"t", "k"}.issubset(low_to_key.keys()) and "l" in low_to_key:
        tk = spatial[low_to_key["t"]] * spatial[low_to_key["k"]]
        if 0 < tk <= MAX_AUTO_OUTPUT_ELEMENTS:
            warn = (
                f"Shape {dict(base_shape)} naive product ({raw_prod:,} elems) exceeds safe auto cap "
                f"({MAX_AUTO_OUTPUT_ELEMENTS:,}); inferred {low_to_key['t']}*{low_to_key['k']}={tk:,} elems "
                "(pass --output-elements <N|expr> or let live harness probe override)."
            )
            return tk, tk, "bounded_fallback", warn

    max_dim = max(spatial.values())
    bounded = min(max_dim, MAX_AUTO_OUTPUT_ELEMENTS)
    warn = (
        f"Shape {dict(base_shape)} naive product ({raw_prod:,} elems) exceeds safe auto cap "
        f"({MAX_AUTO_OUTPUT_ELEMENTS:,}); capped auto estimate to {bounded:,} elems "
        "(pass --output-elements <N|expr> or let live harness probe report exact output_elements)."
    )
    return bounded, bounded, "bounded_fallback", warn


def _probe_harness_output_elements(
    binary_path: Path,
    shape_str: str,
    *,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """Run a single lightweight `--grad-mode` probe on the compiled harness to read exact `output_elements` & `dtype`."""
    cmd = [
        str(binary_path),
        "--grad-mode",
        "--mode", "bench",
        "--variant", "baseline",
        "--slot", "probe_0",
        "--shape", shape_str,
        "--warmup", "0",
        "--iters", "1",
        # Size-only probe, excluded from pick slots. Clean runners reject zero.
        "--l2-flush-mib", "1" if os.getenv("CUDA_XRAY_L2_EVICTION_METHOD") == "clean_read" else "0",
    ]
    runner = run_fn or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    rc = proc.returncode if hasattr(proc, "returncode") else int(proc[0])
    stdout = proc.stdout if hasattr(proc, "stdout") else str(proc[1])
    if rc != 0:
        return None
    try:
        obj = _parse_runner_json(stdout)
    except (ValueError, json.JSONDecodeError):
        return None
    raw_oe = obj.get("output_elements")
    if isinstance(raw_oe, int) and not isinstance(raw_oe, bool) and raw_oe > 0:
        out: dict[str, Any] = {"output_elements": raw_oe}
        if isinstance(obj.get("dtype"), str) and obj["dtype"].strip():
            out["dtype"] = obj["dtype"].strip()
        return out
    return None


def _parse_shape_dict(shape_str: str) -> tuple[dict[str, int], int]:
    """Parse a shape string like `N=32768` or `M=1,N=4096` into `(shape_dict, safe_output_elements)`."""
    out: dict[str, int] = {}
    for part in str(shape_str or "N=32768").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip()
            try:
                iv = int(v.strip())
                if k and iv > 0:
                    out[k] = iv
            except ValueError:
                pass
        else:
            try:
                iv = int(tok)
                if iv > 0:
                    out["N"] = iv
            except ValueError:
                pass
    if not out:
        out = {"N": 32768}
    elems, _, _, _ = _estimate_output_elements(out)
    return out, elems


def _resolve_mangled_entry(
    target_path: Path,
    *,
    entry: str | None,
    arch: str,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    analyze_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Resolve a base/substring `--entry` to the exact mangled PTX/ELF symbol automatically."""
    from .analyzer import analyze_file, demangle_short_name

    # Fast path for raw `.ptx` without needing nvcc
    if target_path.suffix.lower() == ".ptx" and analyze_fn is None:
        ptx_text = target_path.read_text(encoding="utf-8", errors="replace")
        entries = re.findall(r"\.entry\s+([A-Za-z0-9_$.]+)\s*\(", ptx_text)
        if entries:
            if not entry:
                return {"ok": True, "resolved_entry": entries[0], "all_entries": entries, "source": "ptx_scan"}
            if entry in entries:
                return {"ok": True, "resolved_entry": entry, "all_entries": entries, "source": "ptx_exact"}
            matches = [
                e for e in entries
                if entry in e or demangle_short_name(e) == entry or entry.lower() in demangle_short_name(e).lower()
            ]
            if matches:
                return {"ok": True, "resolved_entry": matches[0], "all_entries": matches, "source": "ptx_substring"}

    caller = analyze_fn or analyze_file
    try:
        an = caller(
            target_path,
            arch=arch,
            kernel_filter=re.escape(entry) if entry else None,
            include_dirs=include_dirs,
            defines=defines,
            extra_nvcc_flags=nvcc_flags,
            cache_dir=cache_dir,
            include_sass=False,
            dev_mode=True,
        )
    except Exception as exc:
        an = {"ok": False, "error": str(exc)}

    if isinstance(an, Mapping) and an.get("ok") and an.get("kernels"):
        ks = [str(k.get("kernel") or "") for k in an["kernels"] if k.get("kernel")]
        if ks:
            exact = next((k for k in ks if entry and k == entry), None)
            return {
                "ok": True,
                "resolved_entry": exact or ks[0],
                "all_entries": ks,
                "source": "analyzer",
            }

    # Graceful fallback for CPU dry-run plans when nvcc is absent on host
    fallback_sym = entry or target_path.stem
    return {
        "ok": True,
        "resolved_entry": fallback_sym,
        "all_entries": [fallback_sym],
        "source": "fallback_uncompiled",
        "warning": (an.get("error") if isinstance(an, Mapping) else None),
    }


def _build_ephemeral_toolchain(arch: str, nvcc_flags: Sequence[str] = ()) -> dict[str, Any]:
    """Build a canonical A/B toolchain record (100% CPU-only) matching `pick.check_ab_toolchains`."""
    from .toolchain import detect_toolchain

    norm_arch = normalize_arch(arch)
    det = detect_toolchain(sm_arch=norm_arch)
    tc: dict[str, Any] = {
        "cuda_version": det.get("cuda_version") or det.get("cuda_release") or "offline",
        "sm_arch": norm_arch,
    }
    if det.get("cuda_release"):
        tc["cuda_release"] = det["cuda_release"]
    if det.get("cxx_id"):
        tc["cxx_id"] = det["cxx_id"]
    if det.get("cxx_version"):
        tc["cxx_version"] = det["cxx_version"]
    if nvcc_flags:
        tc["flags"] = [str(f) for f in nvcc_flags]
    return tc


def _build_fuzz_cases(shapes_list: Sequence[str]) -> list[dict[str, Any]]:
    """Convert shape spec strings into RUNNER_CONTRACT `cases` entries for `diff-test`."""
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for s in shapes_list:
        s_dict, _ = _parse_shape_dict(s)
        key = ",".join(f"{k}={v}" for k, v in sorted(s_dict.items()))
        if key in seen:
            continue
        seen.add(key)
        lbl = "fuzz_" + "_".join(f"{k}{v}" for k, v in s_dict.items())
        cases.append({"label": lbl, "kind": "odd_tail", "shape": s_dict})
    return cases


def _build_ephemeral_diff_spec(
    *,
    baseline_bin: Path,
    candidate_bin: Path,
    resolved_entry: str,
    arch: str,
    base_shape: dict[str, int],
    output_elements: int,
    output_elements_expr: str | int | None = None,
    warmup: int,
    iters: int,
    l2_flush_mib: int,
    atol: float,
    rtol: float,
    parity_mode: str | None = None,
    max_kl: float = DEFAULT_MAX_KL,
    dtype: str = "f32",
    chip: str | None = None,
    nvcc_flags: Sequence[str] = (),
    canary_bytes: int = 256,
    seed: int = 42,
    extra_cases: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Generate an ephemeral `diff_spec.json` 100% aligned with `diff_tester` & `pick` RUNNER_CONTRACT."""
    norm_arch = normalize_arch(arch)
    spec_id = f"grad_{re.sub(r'[^A-Za-z0-9_]+', '_', resolved_entry)[:48]}"
    base_sha = _sha256_file(baseline_bin) if baseline_bin.is_file() else ""
    cand_sha = _sha256_file(candidate_bin) if candidate_bin.is_file() else ""

    device_obj: dict[str, Any] = {
        "sm_arch": norm_arch,
        "name": "unknown-device",
    }
    if chip:
        from .chip_profiles import resolve_chip_profile

        cprof = resolve_chip_profile(chip)
        device_obj["chip"] = cprof.chip_id if cprof is not None else str(chip)
        if cprof is not None and cprof.l2_cache_mib is not None:
            device_obj["l2_cache_mib"] = float(cprof.l2_cache_mib)

    if output_elements_expr is not None:
        eff_output_expr: str | int = output_elements_expr
    else:
        shape_prod = 1
        for v in base_shape.values():
            shape_prod *= int(v)
        if base_shape and int(output_elements) == shape_prod and shape_prod <= MAX_AUTO_OUTPUT_ELEMENTS:
            eff_output_expr = "*".join(str(k) for k in base_shape.keys())
        else:
            eff_output_expr = int(output_elements)

    shape_tmpl = ",".join(f"{k}={{{k}}}" for k in base_shape.keys()) if base_shape else f"N={int(output_elements)}"
    tc_obj = _build_ephemeral_toolchain(norm_arch, nvcc_flags=nvcc_flags)
    eff_parity_mode = normalize_parity_mode(parity_mode, dtype=dtype, allow_legacy_tolerance=True)

    def _variant_rec(label: str, bin_p: Path, bsha: str) -> dict[str, Any]:
        diff_cmd = [
            str(bin_p),
            "--grad-mode",
            "--mode", "diff",
            "--variant", "{variant}",
            "--shape-json", "{shape_json}",
            "--input-x", "{input_x}",
            "--output-file", "{output_file}",
            "--canary-bytes", "{canary_bytes}",
            "--output-bytes", "{output_bytes}",
            "--warmup", "1",
            "--iters", "1",
            "--l2-flush-mib", "0",
        ]
        bench_cmd = [
            str(bin_p),
            "--grad-mode",
            "--mode", "bench",
            "--variant", "{variant}",
            "--slot", "{slot}",
            "--run-nonce", "{run_nonce}",
            "--shape", shape_tmpl,
            "--warmup", "{warmup}",
            "--iters", str(int(iters)),
            "--l2-flush-mib", "{l2_flush_mib}",
        ]
        if bsha:
            diff_cmd.extend(["--binary-sha256", bsha])
            bench_cmd.extend(["--binary-sha256", bsha])
        return {
            "label": label,
            "function_name": resolved_entry,
            "binary": str(bin_p),
            "binary_path": str(bin_p),
            "binary_sha256": bsha,
            "toolchain": dict(tc_obj),
            "diff_cmd": diff_cmd,
            "bench_cmd": bench_cmd,
        }

    return {
        "schema": "cuda-xray-diff-spec/2",
        "id": spec_id,
        "spec_id": spec_id,
        "sm_arch": norm_arch,
        "device": device_obj,
        "toolchain": dict(tc_obj),
        "output_dtype": dtype,
        "parity_mode": eff_parity_mode,
        "atol": float(atol),
        "rtol": float(rtol),
        "max_kl": float(max_kl),
        "tolerance": {"atol": float(atol), "rtol": float(rtol), "max_kl": float(max_kl)},
        "canary_bytes": max(32, int(canary_bytes)),
        "seed": int(seed),
        "base_shape": dict(base_shape),
        "output_elements": eff_output_expr,
        "base_output_elements": int(output_elements),
        "inputs": [
            {
                "name": "x",
                "elements": eff_output_expr,
                "dtype": dtype,
                "init": "rand",
            }
        ],
        "variants": [
            _variant_rec("baseline", baseline_bin, base_sha),
            _variant_rec("candidate", candidate_bin, cand_sha),
        ],
        **({"cases": [dict(c) for c in extra_cases]} if extra_cases else {}),
    }


def run_bench_kernel_graduate(
    *,
    baseline: str | Path,
    candidate: str | Path,
    entry: str | None = None,
    arch: str | None = None,
    chip: str | None = None,
    shapes: Sequence[str] | str = (),
    output_elements: int | str | None = None,
    rounds: int = 3,
    warmup: int = 2,
    iters: int = 30,
    l2_flush_mib: int = 192,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    parity_mode: str = DEFAULT_PARITY_MODE,
    max_kl: float = DEFAULT_MAX_KL,
    salvage_standalone_pct: float = DEFAULT_SALVAGE_STANDALONE_PCT,
    salvage_e2e_pct: float = DEFAULT_SALVAGE_E2E_PCT,
    min_gain_pct: float = 3.0,
    max_clock_drift_pct: float | None = None,
    baseline_kind: str = "autotuned",
    breaks_fusion: bool = False,
    require_clean_eviction: bool = False,
    fuzz_odd_tails: bool = False,
    cuobjdump_path: str | Path | None = None,
    donor_id: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    dry_run_plan: bool = False,
    auto_telemetry: bool = True,
    analyze_fn: Callable[..., Any] | None = None,
    compile_fn: Callable[..., Any] | None = None,
    diff_fn: Callable[..., Any] | None = None,
    pick_fn: Callable[..., Any] | None = None,
    graduate_fn: Callable[..., Any] | None = None,
    probe_fn: Callable[..., Any] | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """One-command graduation (`bench-kernel --graduate` / `race --graduate`).

    Eliminates bespoke graduation wrapper boilerplate:
      1. Auto-resolves base/substring `--entry` to the exact mangled PTX symbol.
      2. Compiles standalone `--grad-mode` binaries (or reuses precompiled binaries).
      3. Generates ephemeral `diff_spec.json` conforming to RUNNER_CONTRACT.
      4. Runs `diff-test` + rotated cold-L2 ABBA `pick --auto-telemetry` + `verify-sync` + `graduate`.
      5. Enforces autotuned baseline and fusion-boundary guards before emitting `GRADUATED`.
    """
    t0 = time.perf_counter()
    norm_arch = normalize_arch(arch or "sm_120a")
    norm_baseline_kind = str(baseline_kind or "autotuned").strip().lower()
    if norm_baseline_kind not in VALID_BASELINE_KINDS:
        return {
            "schema": BENCH_GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Invalid --baseline-kind {baseline_kind!r}. Expected autotuned, untuned, or eager.",
            "exit_code": 1,
        }
    base_p = Path(baseline)
    cand_p = Path(candidate)
    if not base_p.is_file():
        return {
            "schema": BENCH_GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Baseline file not found: {base_p}",
            "exit_code": 1,
        }
    if not cand_p.is_file():
        return {
            "schema": BENCH_GRADUATE_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": f"Candidate file not found: {cand_p}",
            "exit_code": 1,
        }

    eff_shapes = parse_shapes_spec(shapes)
    fuzz_shapes: list[str] = []
    if fuzz_odd_tails:
        fuzz_shapes = generate_odd_tail_fuzz_shapes(eff_shapes)
        base_clean = [] if eff_shapes == ["default"] else list(eff_shapes)
        merged: list[str] = []
        seen_s: set[str] = set()
        for s in base_clean + fuzz_shapes:
            if s not in seen_s:
                seen_s.add(s)
                merged.append(s)
        eff_shapes = merged or ["default"]
    base_shape_dict, _ = _parse_shape_dict(eff_shapes[0])
    if output_elements is not None:
        base_elems, base_elems_expr = _parse_output_elements_override(output_elements, base_shape_dict)
        elems_source = "explicit"
        elems_warning: str | None = None
    else:
        base_elems, base_elems_expr, elems_source, elems_warning = _estimate_output_elements(base_shape_dict)
    eff_dtype = "f32"

    # Stage 1: Resolve base/substring `--entry` -> exact mangled PTX/ELF symbol
    entry_info = _resolve_mangled_entry(
        cand_p,
        entry=entry,
        arch=norm_arch,
        include_dirs=include_dirs,
        defines=defines,
        nvcc_flags=nvcc_flags,
        cache_dir=cache_dir,
        analyze_fn=analyze_fn,
    )
    resolved_entry = str(entry_info["resolved_entry"])

    guard_reasons: list[str] = []
    if norm_baseline_kind != "autotuned":
        guard_reasons.append(f"baseline_kind='{norm_baseline_kind}' is not 'autotuned'")
    if breaks_fusion:
        guard_reasons.append("breaks_fusion=true (candidate breaks an existing fused kernel/epilogue boundary)")
    provisional_only = bool(guard_reasons)
    graduation_guard = {
        "baseline_kind": norm_baseline_kind,
        "breaks_fusion": bool(breaks_fusion),
        "allowed_graduate": not provisional_only,
        "reasons": guard_reasons,
        "recommended_action": (
            f"Run paired in-graph `cuda-xray ablate run --assert-active {resolved_entry}` "
            "proving E2E ms/round gain against the autotuned production stack before graduating."
            if provisional_only
            else None
        ),
    }

    fuzz_cases = _build_fuzz_cases(fuzz_shapes) if fuzz_shapes else []

    if dry_run_plan:
        ephemeral_spec = _build_ephemeral_diff_spec(
            baseline_bin=base_p,
            candidate_bin=cand_p,
            resolved_entry=resolved_entry,
            arch=norm_arch,
            base_shape=base_shape_dict,
            output_elements=base_elems,
            output_elements_expr=base_elems_expr,
            warmup=warmup,
            iters=iters,
            l2_flush_mib=l2_flush_mib,
            atol=atol,
            rtol=rtol,
            parity_mode=parity_mode,
            max_kl=max_kl,
            dtype=eff_dtype,
            chip=chip,
            nvcc_flags=nvcc_flags,
            extra_cases=fuzz_cases,
        )
        res_plan: dict[str, Any] = {
            "schema": BENCH_GRADUATE_SCHEMA,
            "ok": True,
            "verdict": "PROVISIONAL_MICRO_ONLY" if provisional_only else "DRY_RUN_PLAN",
            "arch": norm_arch,
            "chip": chip,
            "baseline": str(base_p),
            "candidate": str(cand_p),
            "baseline_kind": norm_baseline_kind,
            "breaks_fusion": bool(breaks_fusion),
            "graduation_guard": graduation_guard,
            "odd_tail_fuzz_enabled": bool(fuzz_odd_tails and fuzz_cases),
            **({"odd_tail_fuzz_shapes": fuzz_shapes} if fuzz_shapes else {}),
            "requested_entry": entry,
            "resolved_entry": resolved_entry,
            "entry_resolution": entry_info,
            "output_elements": base_elems,
            "output_elements_source": elems_source,
            **({"output_elements_warning": elems_warning} if elems_warning else {}),
            **({"max_clock_drift_pct": float(max_clock_drift_pct)} if max_clock_drift_pct is not None else {}),
            "planned_steps": [
                "resolve_mangled_entry",
                "compile_standalone_grad_mode",
                "probe_output_elements",
                "generate_ephemeral_diff_spec",
                "diff_test",
                "pick_abba_cold_l2_auto_telemetry",
                "verify_sync_and_graduate",
            ],
            "ephemeral_diff_spec": ephemeral_spec,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "runtime_verified": False,
            "exit_code": 0,
        }
        warn_line = f"\nWarning: {elems_warning}" if elems_warning else ""
        res_plan["summary_text"] = (
            f"=== CUDA X-Ray BENCH-KERNEL --GRADUATE (DRY-RUN PLAN) ===\n"
            f"Resolved Entry: {resolved_entry} (from {entry or '<auto>'}, source={entry_info.get('source')})\n"
            f"Arch: {norm_arch} | Shape: {base_shape_dict} ({base_elems} elems, source={elems_source}) | Rounds: {rounds}, L2 Flush: {l2_flush_mib} MiB\n"
            f"Planned Pipeline: {' -> '.join(res_plan['planned_steps'])}{warn_line}"
        )
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res_plan, indent=2) + "\n", encoding="utf-8")
        return res_plan

    # Stage 2: Compile standalone binaries if `.cu` inputs
    compiler = compile_fn or _compile_standalone_cu
    base_bin = base_p
    cand_bin = cand_p
    if base_p.suffix.lower() == ".cu":
        b_bin, b_err, _ = compiler(
            base_p,
            arch=norm_arch,
            include_dirs=include_dirs,
            defines=defines,
            nvcc_flags=nvcc_flags,
            cache_dir=cache_dir,
            run_fn=run_fn,
        )
        if b_err or b_bin is None:
            return {
                "schema": BENCH_GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "BLOCKED_FROM_GRADUATION",
                "failed_stage": "compile_baseline",
                "error": b_err or "Baseline compile failed",
                "resolved_entry": resolved_entry,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "exit_code": 2,
            }
        base_bin = Path(b_bin)

    if cand_p.suffix.lower() == ".cu":
        c_bin, c_err, _ = compiler(
            cand_p,
            arch=norm_arch,
            include_dirs=include_dirs,
            defines=defines,
            nvcc_flags=nvcc_flags,
            cache_dir=cache_dir,
            run_fn=run_fn,
        )
        if c_err or c_bin is None:
            return {
                "schema": BENCH_GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "BLOCKED_FROM_GRADUATION",
                "failed_stage": "compile_candidate",
                "error": c_err or "Candidate compile failed",
                "resolved_entry": resolved_entry,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "exit_code": 2,
            }
        cand_bin = Path(c_bin)

    # Stage 2b: When output_elements was not explicitly overridden, probe the compiled harness
    # for its exact `output_elements` (and `dtype`) so multi-key shapes never multiply metadata keys.
    if output_elements is None and (diff_fn is None or probe_fn is not None):
        shape_str_for_probe = ",".join(f"{k}={v}" for k, v in base_shape_dict.items())
        probed = (
            probe_fn(base_bin, shape_str_for_probe)
            if probe_fn is not None
            else (
                _probe_harness_output_elements(base_bin, shape_str_for_probe, run_fn=run_fn)
                if (base_bin.is_file() and os.access(base_bin, os.X_OK))
                else None
            )
        )
        if isinstance(probed, Mapping) and isinstance(probed.get("output_elements"), int) and probed["output_elements"] > 0:
            base_elems = int(probed["output_elements"])
            # Preserve symbolic product expression only if exact match to spatial product; else pin exact int
            sp_prod = 1
            for v in base_shape_dict.values():
                sp_prod *= int(v)
            base_elems_expr = (
                "*".join(str(k) for k in base_shape_dict.keys())
                if (base_elems == sp_prod and sp_prod <= MAX_AUTO_OUTPUT_ELEMENTS)
                else base_elems
            )
            elems_source = "harness_probe"
            elems_warning = None
            if isinstance(probed.get("dtype"), str) and probed["dtype"].strip():
                eff_dtype = probed["dtype"].strip()

    with tempfile.TemporaryDirectory(prefix="cuda_xray_grad_") as td_raw:
        td = Path(td_raw)
        spec_obj = _build_ephemeral_diff_spec(
            baseline_bin=base_bin,
            candidate_bin=cand_bin,
            resolved_entry=resolved_entry,
            arch=norm_arch,
            base_shape=base_shape_dict,
            output_elements=base_elems,
            output_elements_expr=base_elems_expr,
            warmup=warmup,
            iters=iters,
            l2_flush_mib=l2_flush_mib,
            atol=atol,
            rtol=rtol,
            parity_mode=parity_mode,
            max_kl=max_kl,
            dtype=eff_dtype,
            chip=chip,
            nvcc_flags=nvcc_flags,
            extra_cases=fuzz_cases,
        )
        spec_path = td / "ephemeral_diff_spec.json"
        diff_receipt_path = td / "diff_receipt.json"
        pick_result_path = td / "pick_result.json"
        spec_path.write_text(json.dumps(spec_obj, indent=2) + "\n", encoding="utf-8")

        # Stage 3: Run `diff-test`
        if diff_fn is not None:
            diff_res = diff_fn(spec_obj, out_path=diff_receipt_path)
        else:
            from .diff_tester import run_diff_test

            diff_res = run_diff_test(
                spec_obj,
                expected_chip=chip,
                cuobjdump_path=cuobjdump_path,
                out_path=diff_receipt_path,
            )
        if not diff_receipt_path.is_file() and isinstance(diff_res, Mapping):
            diff_receipt_path.write_text(json.dumps(dict(diff_res), indent=2) + "\n", encoding="utf-8")
        if not isinstance(diff_res, Mapping) or not diff_res.get("ok"):
            fail_verdict = (
                "SALVAGE_CANDIDATE"
                if isinstance(diff_res, Mapping) and diff_res.get("verdict") == "SALVAGE_CANDIDATE"
                else "BLOCKED_FROM_GRADUATION"
            )
            res_fail: dict[str, Any] = {
                "schema": BENCH_GRADUATE_SCHEMA,
                "ok": False,
                "verdict": fail_verdict,
                "parity_mode": normalize_parity_mode(parity_mode, allow_legacy_tolerance=True),
                "failed_stage": "diff_test",
                "resolved_entry": resolved_entry,
                "diff_receipt": dict(diff_res) if isinstance(diff_res, Mapping) else None,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "exit_code": 2,
            }
            if fail_verdict == "SALVAGE_CANDIDATE" and isinstance(diff_res, Mapping):
                res_fail["preserve_branch"] = True
                res_fail["branch_metadata"] = diff_res.get("branch_metadata")
                res_fail["salvage_guidance"] = diff_res.get("salvage_guidance")
            res_fail["summary_text"] = f"bench-kernel --graduate {fail_verdict} at diff-test for `{resolved_entry}`."
            trap_tip = format_record_trap_tip(
                trap_id=f"{resolved_entry}_{fail_verdict.lower()}",
                arch=norm_arch,
                op="<op>",
                symptom=f"{fail_verdict} at diff-test",
                why="parity or KL failure during graduation",
            )
            if trap_tip:
                res_fail["summary_text"] += f"\n  {trap_tip}"
            if out_path is not None:
                op = Path(out_path)
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps(res_fail, indent=2) + "\n", encoding="utf-8")
            return res_fail

        # When --fuzz-odd-tails is requested, ensure diff-test actually executed fuzz cases
        fuzz_verified = False
        if fuzz_cases:
            raw_cases_exec = diff_res.get("cases_executed")
            raw_cases_tested = diff_res.get("cases_tested")
            if raw_cases_exec is not None and int(raw_cases_exec) <= 0:
                res_ffail: dict[str, Any] = {
                    "schema": BENCH_GRADUATE_SCHEMA,
                    "ok": False,
                    "verdict": "BLOCKED_FROM_GRADUATION",
                    "failed_stage": "diff_test_odd_tail_fuzz",
                    "error": "odd-tail fuzz enabled but diff-test executed 0 cases",
                    "resolved_entry": resolved_entry,
                    "odd_tail_fuzz_enabled": False,
                    "odd_tail_fuzz_shapes": fuzz_shapes,
                    "diff_receipt": dict(diff_res),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "exit_code": 2,
                }
                res_ffail["summary_text"] = f"bench-kernel --graduate BLOCKED: odd-tail fuzz cases did not run for `{resolved_entry}`."
                if out_path is not None:
                    op = Path(out_path)
                    op.parent.mkdir(parents=True, exist_ok=True)
                    op.write_text(json.dumps(res_ffail, indent=2) + "\n", encoding="utf-8")
                return res_ffail
            if isinstance(raw_cases_tested, list):
                tested_labels = {str(ct.get("label") or "") for ct in raw_cases_tested if isinstance(ct, Mapping)}
                missing_fuzz = [fc["label"] for fc in fuzz_cases if fc["label"] not in tested_labels]
                if missing_fuzz:
                    res_mfail: dict[str, Any] = {
                        "schema": BENCH_GRADUATE_SCHEMA,
                        "ok": False,
                        "verdict": "BLOCKED_FROM_GRADUATION",
                        "failed_stage": "diff_test_odd_tail_fuzz",
                        "error": f"odd-tail fuzz enabled but missing executed case(s): {', '.join(missing_fuzz)}",
                        "resolved_entry": resolved_entry,
                        "odd_tail_fuzz_enabled": False,
                        "odd_tail_fuzz_shapes": fuzz_shapes,
                        "missing_fuzz_cases": missing_fuzz,
                        "diff_receipt": dict(diff_res),
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        "exit_code": 2,
                    }
                    res_mfail["summary_text"] = (
                        f"bench-kernel --graduate BLOCKED: missing {len(missing_fuzz)} odd-tail fuzz case(s) for `{resolved_entry}`."
                    )
                    if out_path is not None:
                        op = Path(out_path)
                        op.parent.mkdir(parents=True, exist_ok=True)
                        op.write_text(json.dumps(res_mfail, indent=2) + "\n", encoding="utf-8")
                    return res_mfail
            fuzz_verified = True

        # Stage 4: Run rotated cold-L2 ABBA `pick --auto-telemetry`
        if pick_fn is not None:
            pick_res = pick_fn(spec_obj, diff_receipt=diff_receipt_path, out_path=pick_result_path)
        else:
            from .pick import run_pick

            pick_res = run_pick(
                spec_obj,
                diff_receipt=diff_receipt_path,
                chip=chip,
                expected_chip=chip,
                rounds=int(rounds),
                warmup=int(warmup),
                l2_flush_mib=int(l2_flush_mib),
                max_clock_drift_pct=max_clock_drift_pct,
                rotate_schedule=True,
                auto_telemetry=bool(auto_telemetry),
                allow_tolerance_parity=True,
                write_cache=False,
            )
        if not pick_result_path.is_file() and isinstance(pick_res, Mapping):
            pick_result_path.write_text(json.dumps(dict(pick_res), indent=2) + "\n", encoding="utf-8")
        if not isinstance(pick_res, Mapping) or not pick_res.get("ok") or not pick_res.get("winner_selected"):
            res_pfail: dict[str, Any] = {
                "schema": BENCH_GRADUATE_SCHEMA,
                "ok": False,
                "verdict": "BLOCKED_FROM_GRADUATION",
                "failed_stage": "pick",
                "resolved_entry": resolved_entry,
                "diff_receipt": dict(diff_res),
                "pick_result": dict(pick_res) if isinstance(pick_res, Mapping) else None,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "exit_code": 2,
            }
            res_pfail["summary_text"] = (
                f"bench-kernel --graduate BLOCKED at pick (status={(pick_res or {}).get('status')}) for `{resolved_entry}`."
            )
            if out_path is not None:
                op = Path(out_path)
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps(res_pfail, indent=2) + "\n", encoding="utf-8")
            return res_pfail

        from .eviction import audit_pick, slot_evidence
        eviction = audit_pick(pick_res)
        if require_clean_eviction and not eviction["ok"]:
            blocked = {"schema": BENCH_GRADUATE_SCHEMA, "ok": False, "exit_code": 2,
                       "verdict": "BLOCKED_FROM_GRADUATION", "eviction_audit": eviction,
                       "eviction_evidence": slot_evidence(pick_res),
                       "summary_text": "Clean eviction required: " + "; ".join(eviction["errors"][:3])}
            if out_path is not None:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(json.dumps(blocked, indent=2) + "\n", encoding="utf-8")
            return blocked

        # Stage 5: Run `verify-sync` + `graduate` to emit the signed GRADUATED receipt
        if graduate_fn is not None:
            grad_res = graduate_fn(
                cu_path=cand_p if cand_p.suffix.lower() == ".cu" else None,
                ptx_path=cand_p if cand_p.suffix.lower() == ".ptx" else None,
                arch=norm_arch,
                entry=resolved_entry,
                pick_json=pick_result_path,
                diff_receipt=diff_receipt_path,
                binary_path=cand_bin if cand_bin.is_file() else None,
                min_gain_pct=float(min_gain_pct),
                out_path=None,
            )
        else:
            from .agent_workflow import run_graduate

            grad_res = run_graduate(
                cu_path=cand_p if cand_p.suffix.lower() == ".cu" else None,
                ptx_path=cand_p if cand_p.suffix.lower() == ".ptx" else None,
                arch=norm_arch,
                entry=resolved_entry,
                pick_json=pick_result_path,
                diff_receipt=diff_receipt_path,
                binary_path=cand_bin if cand_bin.is_file() else None,
                min_gain_pct=float(min_gain_pct),
                max_kl=float(max_kl),
                parity_mode=normalize_parity_mode(parity_mode, allow_legacy_tolerance=False),
                salvage_standalone_pct=float(salvage_standalone_pct),
                salvage_e2e_pct=float(salvage_e2e_pct),
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                cache_dir=cache_dir,
                baseline_kind=norm_baseline_kind,
                breaks_fusion=bool(breaks_fusion),
                require_clean_eviction=require_clean_eviction,
                donor_id=donor_id,
                out_path=None,
            )

        raw_grad_ok = bool(isinstance(grad_res, Mapping) and grad_res.get("ok") and grad_res.get("verdict") == "GRADUATED")
        grad_ok = bool(raw_grad_ok and not provisional_only)
        if provisional_only:
            final_verdict = "PROVISIONAL_MICRO_ONLY"
        else:
            final_verdict = str((grad_res or {}).get("verdict") or ("GRADUATED" if grad_ok else "BLOCKED_FROM_GRADUATION"))
        unified: dict[str, Any] = {
            "schema": BENCH_GRADUATE_SCHEMA,
            "ok": grad_ok,
            "verdict": final_verdict,
            "arch": norm_arch,
            "chip": chip,
            "baseline": str(base_p),
            "candidate": str(cand_p),
            "baseline_kind": norm_baseline_kind,
            "breaks_fusion": bool(breaks_fusion),
            "graduation_guard": graduation_guard,
            "odd_tail_fuzz_enabled": bool(fuzz_verified),
            **({"odd_tail_fuzz_shapes": fuzz_shapes} if fuzz_verified else {}),
            "requested_entry": entry,
            "resolved_entry": resolved_entry,
            "entry_resolution": entry_info,
            "ephemeral_diff_spec": spec_obj,
            "eviction_evidence": slot_evidence(pick_res),
            "stages": {
                "diff_test": {"ok": True, "parity_passed": diff_res.get("parity_passed", True)},
                "pick": {
                    "ok": True,
                    "eviction_audit": eviction,
                    "status": pick_res.get("status"),
                    "winner_label": pick_res.get("winner_label"),
                    "winner_stats": pick_res.get("winner_stats"),
                },
                "graduate": dict(grad_res) if isinstance(grad_res, Mapping) else None,
            },
            "graduate_receipt": dict(grad_res) if isinstance(grad_res, Mapping) else None,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "exit_code": 0 if grad_ok else 2,
        }
        guard_note = (
            f"\n[GUARD] PROVISIONAL_MICRO_ONLY: {'; '.join(guard_reasons)}. {graduation_guard['recommended_action']}"
            if provisional_only
            else ""
        )
        unified["summary_text"] = (
            f"=== CUDA X-Ray BENCH-KERNEL --GRADUATE: {unified['verdict']} ({unified['elapsed_s']:.2f}s) ===\n"
            f"Resolved Entry: {resolved_entry} ({norm_arch}) | Baseline: {norm_baseline_kind} | Breaks Fusion: {bool(breaks_fusion)}\n"
            f"Diff-Test: PASS | Pick: {pick_res.get('status')} (winner={pick_res.get('winner_label')}) | "
            f"Graduate: {unified['verdict']}{guard_note}"
            + ("" if eviction["ok"] else "\nWarning: clean L2 eviction unverified")
        )
        if grad_ok and donor_id:
            from .klib_hook import writeback_external_graduate
            wb = writeback_external_graduate(
                unified,
                donor_id=donor_id,
                arch=norm_arch,
                sku=chip,
            )
            if wb is not None:
                unified["external_library_writeback"] = wb
        elif grad_ok and not donor_id:
            promote_tip = format_promote_winner_tip(
                kernel_id=str(resolved_entry or cand_p.stem),
                source=str(cand_p),
                arch=norm_arch,
                op_family="<op>",
            )
            if promote_tip:
                unified["summary_text"] += f"\n  {promote_tip}"
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")
        return unified
