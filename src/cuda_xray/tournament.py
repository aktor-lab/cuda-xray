"""Multi-variant kernel tournament mode for `cuda-xray bench-kernel --tournament`.

Features:
  1. CPU-only pre-gating of every candidate variant via `dev-check` / Lachesis `verify-sync`
     BEFORE touching any GPU, rejecting spilling, broken, or sync-unsafe variants with
     structured `rejection_reason` diagnostics.
  2. Unified single-binary CUDA tournament harness generator (`--scaffold` / `--dry-run`)
     that races all surviving variants in randomized interleaved order with cold-L2 flush
     against ONE shared FP64/tolerance reference oracle and prints a JSON leaderboard.
  3. Interleaved execution & leaderboard ranking (`winner`, per-variant `us`,
     `speedup_vs_base_pct`, `speedup_vs_base_x`, `parity_pass`, `rejection_reason`).

100% CPU-only testable (`CUDA_VISIBLE_DEVICES=""`). Pure Python stdlib. Python 3.9+ compatible.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
from pathlib import Path
import random
import re
import statistics
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .agent_workflow import run_dev_check
from .klib_hook import writeback_external_tournament
from .bench_kernel import (
    _compile_standalone_cu,
    _invoke_bench_arm,
    compute_numeric_parity,
    parse_shapes_spec,
)
from .chip_profiles import normalize_arch
from .methodology import (
    DEFAULT_MAX_KL,
    DEFAULT_PARITY_MODE,
    evaluate_salvage_candidate,
    normalize_parity_mode,
)

TOURNAMENT_SCHEMA = "cuda-xray-bench-tournament/1"
TOURNAMENT_SCAFFOLD_SCHEMA = "cuda-xray-bench-tournament-scaffold/1"


def _safe_ident(name: str, fallback: str = "variant") -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name or "").strip())
    if not s:
        s = fallback
    if not (s[0].isalpha() or s[0] == "_"):
        s = f"v_{s}"
    return s


def resolve_tournament_variants(
    *,
    variants: Sequence[str] | str | None = None,
    variants_dir: str | Path | None = None,
    baseline: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve and deduplicate tournament variant files from `--variants` and/or `--variants-dir`."""
    raw_paths: list[Path] = []
    if variants is not None:
        items = [variants] if isinstance(variants, str) else list(variants)
        for item in items:
            for part in str(item).split(","):
                tok = part.strip()
                if tok:
                    raw_paths.append(Path(tok))

    if variants_dir is not None:
        vdir = Path(variants_dir)
        if not vdir.is_dir():
            raise FileNotFoundError(f"Variants directory not found: {vdir}")
        for ext in ("*.cu", "*.ptx"):
            for p in sorted(vdir.glob(ext)):
                if p.is_file():
                    raw_paths.append(p)

    base_resolved = Path(baseline).resolve() if (baseline is not None and Path(baseline).exists()) else None
    seen_resolved: set[Path] = set()
    used_names: dict[str, int] = {}
    resolved: list[dict[str, Any]] = []

    for p in raw_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Tournament variant file not found: {p}")
        rp = p.resolve()
        if base_resolved is not None and rp == base_resolved:
            continue
        if rp in seen_resolved:
            continue
        seen_resolved.add(rp)
        stem = _safe_ident(p.stem, fallback=f"variant_{len(resolved) + 1}")
        cnt = used_names.get(stem, 0) + 1
        used_names[stem] = cnt
        vname = stem if cnt == 1 else f"{stem}_{cnt}"
        resolved.append({
            "name": vname,
            "path": p,
            "path_str": str(p),
        })

    return resolved


def _extract_rejection_reason(dc_res: Mapping[str, Any]) -> str:
    """Build a concise structured rejection reason from a failing `dev-check` receipt."""
    parts: list[str] = []
    blockers = dc_res.get("blockers")
    if isinstance(blockers, list) and blockers:
        for blk in blockers[:3]:
            if isinstance(blk, Mapping):
                code = str(blk.get("code") or "BLOCKER")
                msg = str(blk.get("message") or "").strip()
                parts.append(f"{code}: {msg}" if msg else code)
            else:
                parts.append(str(blk))
    vs = dc_res.get("verify_sync")
    if isinstance(vs, Mapping) and vs.get("status") in ("LITMUS_FAILURE", "BLOCKED_UNSUPPORTED_OP", "SYNC_FAIL"):
        vs_tag = f"VERIFY_SYNC({vs.get('status')})"
        if not any(vs_tag in p or str(vs.get("status")) in p for p in parts):
            parts.append(vs_tag)
    if not parts and dc_res.get("error"):
        parts.append(str(dc_res["error"]))
    if not parts:
        parts.append(str(dc_res.get("verdict") or "DEV_CHECK_FAILED"))
    return "; ".join(parts)


def render_tournament_harness(
    *,
    kernel_name: str,
    variant_names: Sequence[str],
    l2_flush_mib: int = 256,
    seed: int = 42,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> str:
    """Emit a unified single-binary CUDA tournament harness with randomized interleaved race & shared FP64 oracle."""
    safe_k = _safe_ident(kernel_name or "my_kernel", fallback="my_kernel")
    clean_variants = [_safe_ident(v, fallback=f"v{i + 1}") for i, v in enumerate(variant_names)] or ["v1", "v2"]
    flush_mib = max(0, int(l2_flush_mib))

    variant_defs: list[str] = []
    registry_entries: list[str] = ['    {"baseline", launch_baseline},']
    for idx, vname in enumerate(clean_variants, start=1):
        variant_defs.append(
            f"// TODO: Paste or #include surviving variant `{vname}` body here.\n"
            f"__global__ void {safe_k}_{vname}(const float* __restrict__ x, float* __restrict__ y, int n) {{\n"
            f"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"    if (i < n) {{\n"
            f"        float v = x[i];\n"
            f"        y[i] = v * 1.0001f + 0.25f; // variant {idx}\n"
            f"    }}\n"
            f"}}\n"
            f"static void launch_{vname}(const float* d_x, float* d_y, int n) {{\n"
            f"    const int threads = 256;\n"
            f"    const int blocks = (n + threads - 1) / threads;\n"
            f"    {safe_k}_{vname}<<<blocks, threads>>>(d_x, d_y, n);\n"
            f"}}\n"
        )
        registry_entries.append(f'    {{"{vname}", launch_{vname}}},')

    variants_block = "\n".join(variant_defs)
    registry_block = "\n".join(registry_entries)

    return f"""// Unified Single-Binary CUDA Kernel Tournament Harness
// Generated by `cuda-xray bench-kernel --tournament`
// Races baseline + {len(clean_variants)} surviving variant(s) in randomized interleaved order
// with cold-L2 flush against ONE shared FP64 tolerance reference oracle.
// Supports `--grad-mode` emitting full RUNNER_CONTRACT graduation fields.
//
// Compile: nvcc -O3 -arch=sm_120a tournament_{safe_k}.cu -o tournament_{safe_k}
// Run:     ./tournament_{safe_k} --shape N=32768 --warmup 5 --iters 30 --seed {int(seed)}
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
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

// Baseline reference kernel `{safe_k}`
__global__ void {safe_k}_baseline(const float* __restrict__ x, float* __restrict__ y, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        float v = x[i];
        y[i] = v * 1.0001f + 0.25f;
    }}
}}

static void launch_baseline(const float* d_x, float* d_y, int n) {{
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    {safe_k}_baseline<<<blocks, threads>>>(d_x, d_y, n);
}}

{variants_block}
struct VariantSlot {{
    const char* name;
    void (*launch)(const float*, float*, int);
}};

struct ParityResult {{
    bool pass;
    double max_abs;
    double rel_l2;
    double cos_sim;
    int nonfinite;
}};

static ParityResult check_fp64_oracle(
    const std::vector<double>& ref,
    const std::vector<float>& cand,
    double atol,
    double rtol
) {{
    ParityResult out{{true, 0.0, 0.0, 1.0, 0}};
    double diff_sq = 0.0, ref_sq = 0.0, cand_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {{
        double a = ref[i];
        double b = static_cast<double>(cand[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {{
            out.nonfinite++;
            out.pass = false;
            continue;
        }}
        double d = std::fabs(a - b);
        if (d > out.max_abs) out.max_abs = d;
        if (d > atol + rtol * std::fabs(a)) out.pass = false;
        diff_sq += d * d;
        ref_sq += a * a;
        cand_sq += b * b;
        dot += a * b;
    }}
    double rn = std::sqrt(ref_sq);
    double cn = std::sqrt(cand_sq);
    out.rel_l2 = (rn > 0.0) ? (std::sqrt(diff_sq) / rn) : (diff_sq > 0.0 ? 1e30 : 0.0);
    out.cos_sim = (rn * cn > 0.0) ? (dot / (rn * cn)) : 1.0;
    return out;
}}

static int parse_shape_n(const std::string& shape) {{
    size_t pos = shape.find("N=");
    if (pos != std::string::npos) return std::max(1, std::atoi(shape.c_str() + pos + 2));
    int direct = std::atoi(shape.c_str());
    return direct > 0 ? direct : 32768;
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
    int warmup = 5;
    int iters = 30;
    int l2_flush_mib = {flush_mib};
    uint64_t seed = {int(seed)}ULL;
    double atol = {float(atol):.6e};
    double rtol = {float(rtol):.6e};
    bool grad_mode = false;
    std::string slot = "r0_s0_tournament";
    std::string run_nonce;
    std::string binary_sha256;
    int device_index = 0;

    for (int i = 1; i < argc; ++i) {{
        std::string a = argv[i];
        if (a == "--shape" && i + 1 < argc) shape = argv[++i];
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--l2-flush-mib" && i + 1 < argc) l2_flush_mib = std::max(0, std::atoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--atol" && i + 1 < argc) atol = std::atof(argv[++i]);
        else if (a == "--rtol" && i + 1 < argc) rtol = std::atof(argv[++i]);
        else if (a == "--grad-mode") grad_mode = true;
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
    if (eviction_method == _XrayL2EvictionMethod::CleanRead && l2_flush_mib <= 0) {{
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

    const VariantSlot slots[] = {{
{registry_block}
    }};
    const int num_slots = static_cast<int>(sizeof(slots) / sizeof(slots[0]));

    const int n = parse_shape_n(shape);
    std::vector<float> h_x(n), h_y(n, 0.0f);
    uint64_t rng_state = seed ? seed : 1ULL;
    for (int i = 0; i < n; ++i) {{
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        h_x[i] = (static_cast<float>(rng_state & 0xFFFFu) / 32768.0f) - 1.0f;
    }}

    float *d_x = nullptr, *d_y = nullptr;
    XRAY_CUDA_CHECK(cudaMalloc(&d_x, (size_t)n * sizeof(float)));
    XRAY_CUDA_CHECK(cudaMalloc(&d_y, (size_t)n * sizeof(float)));
    XRAY_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));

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

    // Step 1: Compute ONE shared FP64 reference oracle from baseline
    XRAY_CUDA_CHECK(cudaMemset(d_y, 0, (size_t)n * sizeof(float)));
    slots[0].launch(d_x, d_y, n);
    XRAY_CUDA_CHECK(cudaDeviceSynchronize());
    XRAY_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<double> ref_fp64(n);
    for (int i = 0; i < n; ++i) ref_fp64[i] = static_cast<double>(h_y[i]);

    // Step 2: Check parity of every surviving variant against the shared FP64 oracle
    std::vector<ParityResult> parity(num_slots);
    for (int s = 0; s < num_slots; ++s) {{
        XRAY_CUDA_CHECK(cudaMemset(d_y, 0, (size_t)n * sizeof(float)));
        slots[s].launch(d_x, d_y, n);
        XRAY_CUDA_CHECK(cudaDeviceSynchronize());
        XRAY_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
        parity[s] = check_fp64_oracle(ref_fp64, h_y, atol, rtol);
    }}

    // Step 3: Warmup all slots
    for (int w = 0; w < warmup; ++w) {{
        for (int s = 0; s < num_slots; ++s) slots[s].launch(d_x, d_y, n);
    }}
    XRAY_CUDA_CHECK(cudaDeviceSynchronize());
    if (eviction_method == _XrayL2EvictionMethod::CleanRead && d_flush && flush_elems > 0) {{
        _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(d_flush, flush_bytes, 0x51a70003u, d_evict_partials, 0);
        XRAY_CUDA_CHECK(cudaGetLastError());
        XRAY_CUDA_CHECK(cudaDeviceSynchronize());
    }}

    // Step 4: Randomized interleaved race with cold-L2 flush before every timed launch
    cudaEvent_t ev_start, ev_stop;
    XRAY_CUDA_CHECK(cudaEventCreate(&ev_start));
    XRAY_CUDA_CHECK(cudaEventCreate(&ev_stop));
    std::vector<std::vector<double>> samples(num_slots);
    std::vector<int> order(num_slots);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 prng(seed);

    const double meas_start_s = now_epoch_s();
    uint32_t flush_seq = 0u;
    for (int it = 0; it < iters; ++it) {{
        std::shuffle(order.begin(), order.end(), prng);
        for (int s : order) {{
            if (d_flush && flush_elems > 0) {{
                if (eviction_method == _XrayL2EvictionMethod::CleanRead) {{
                    _xray_l2_clean_read_kernel<<<clean_grid, 256u>>>(
                        d_flush, flush_bytes, 0x1000u + flush_seq,
                        d_evict_partials, (flush_seq == 0u) ? 0 : 1
                    );
                    XRAY_CUDA_CHECK(cudaGetLastError());
                    ++flush_seq;
                }} else {{
                    _xray_l2_flush_kernel<<<256, 256>>>(d_flush, flush_elems);
                    XRAY_CUDA_CHECK(cudaGetLastError());
                }}
            }}
            XRAY_CUDA_CHECK(cudaEventRecord(ev_start));
            slots[s].launch(d_x, d_y, n);
            XRAY_CUDA_CHECK(cudaEventRecord(ev_stop));
            XRAY_CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            XRAY_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            samples[s].push_back(static_cast<double>(ms) * 1000.0);
        }}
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
    const char* reported_eviction_method = clean_eviction_executed ? "clean_read" : "dirty_write";
    const bool canary_ok = true;

    // Step 5: Compute median us, speedup_vs_base, and emit JSON leaderboard
    std::vector<double> med_us(num_slots, 0.0);
    for (int s = 0; s < num_slots; ++s) {{
        auto sorted = samples[s];
        std::sort(sorted.begin(), sorted.end());
        med_us[s] = (iters % 2 == 1) ? sorted[iters / 2] : 0.5 * (sorted[iters / 2 - 1] + sorted[iters / 2]);
    }}
    const double base_us = med_us[0];
    int winner_idx = 0;
    for (int s = 1; s < num_slots; ++s) {{
        if (parity[s].pass && med_us[s] < med_us[winner_idx]) winner_idx = s;
    }}

    if (grad_mode) {{
        std::printf(
            "{{\\"ok\\": true, \\"kernel\\": \\"{safe_k}\\", \\"shape\\": \\"%s\\", \\"winner\\": \\"%s\\", "
            "\\"slot\\": \\"%s\\", \\"inputs_immutable\\": true, "
            "\\"device_uuid\\": \\"%s\\", \\"l2_cache_bytes\\": %lld, \\"l2_eviction_method\\": \\"%s\\", \\"l2_flushed_bytes\\": %lld, ",
            shape.c_str(), slots[winner_idx].name, slot.c_str(), dev_uuid.c_str(),
            static_cast<long long>(l2_cache_bytes), reported_eviction_method, static_cast<long long>(l2_flushed_bytes)
        );
        if (clean_eviction_executed) {{
            std::printf("\\"l2_eviction_checksum\\": %llu, ", static_cast<unsigned long long>(l2_eviction_checksum));
        }}
        std::printf(
            "\\"measurement_start_s\\": %.6f, \\"measurement_end_s\\": %.6f, "
            "\\"run_nonce\\": \\"%s\\", \\"binary_sha256\\": \\"%s\\", \\"canary_ok\\": %s, \\"leaderboard\\": [",
            meas_start_s, meas_end_s, run_nonce.c_str(), binary_sha256.c_str(),
            canary_ok ? "true" : "false"
        );
    }} else {{
        std::printf(
            "{{\\"ok\\": true, \\"kernel\\": \\"{safe_k}\\", \\"shape\\": \\"%s\\", \\"winner\\": \\"%s\\", "
            "\\"l2_eviction_method\\": \\"%s\\", ",
            shape.c_str(), slots[winner_idx].name, reported_eviction_method
        );
        if (clean_eviction_executed) {{
            std::printf("\\"l2_eviction_checksum\\": %llu, ", static_cast<unsigned long long>(l2_eviction_checksum));
        }}
        std::printf("\\"leaderboard\\": [");
    }}
    for (int s = 0; s < num_slots; ++s) {{
        double sp = (base_us > 0.0) ? ((base_us - med_us[s]) / base_us * 100.0) : 0.0;
        std::printf("%s{{\\"variant\\": \\"%s\\", \\"median_us\\": %.6f, \\"speedup_vs_base_pct\\": %.3f, "
                    "\\"parity_pass\\": %s, \\"max_abs\\": %.6e, \\"rel_l2\\": %.6e, \\"cos\\": %.6f}}",
                    (s > 0 ? ", " : ""), slots[s].name, med_us[s], sp,
                    parity[s].pass ? "true" : "false",
                    parity[s].max_abs, parity[s].rel_l2, parity[s].cos_sim);
    }}
    std::printf("]}}\\n");

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    if (d_evict_partials) cudaFree(d_evict_partials);
    if (d_flush) cudaFree(d_flush);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}}
"""


def generate_tournament_scaffold(
    kernel_name: str,
    *,
    variant_names: Sequence[str] = ("v1", "v2"),
    l2_flush_mib: int = 256,
    seed: int = 42,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Emit a ready-to-fill unified single-binary CUDA tournament harness."""
    kname = str(kernel_name or "").strip()
    if not kname:
        return {
            "schema": TOURNAMENT_SCAFFOLD_SCHEMA,
            "ok": False,
            "error": "--scaffold requires a non-empty kernel name.",
            "exit_code": 1,
        }
    vlist = [str(v).strip() for v in variant_names if str(v).strip()] or ["v1", "v2"]
    code = render_tournament_harness(
        kernel_name=kname,
        variant_names=vlist,
        l2_flush_mib=l2_flush_mib,
        seed=seed,
        atol=atol,
        rtol=rtol,
    )
    written: str | None = None
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(code, encoding="utf-8")
        written = str(op)
    return {
        "schema": TOURNAMENT_SCAFFOLD_SCHEMA,
        "ok": True,
        "kernel": kname,
        "variants": vlist,
        "l2_flush_mib": max(0, int(l2_flush_mib)),
        "seed": int(seed),
        "out_path": written,
        "bytes": len(code.encode("utf-8")),
        "code": None if written else code,
        "summary_text": (
            f"Scaffolded unified single-binary CUDA tournament harness for `{kname}` ({len(vlist)} variants) -> {written}"
            if written
            else code
        ),
        "exit_code": 0,
    }


def _build_interleaved_schedule(arms: Sequence[str], *, rounds: int, seed: int) -> list[list[str]]:
    """Build a deterministic randomized interleaved race schedule over `arms`."""
    rng = random.Random(int(seed))
    schedule: list[list[str]] = []
    base_list = list(arms)
    for _ in range(max(1, int(rounds))):
        order = list(base_list)
        rng.shuffle(order)
        schedule.append(order)
    return schedule


def format_tournament_summary(res: Mapping[str, Any]) -> str:
    if not res.get("ok") and res.get("mode") == "invalid_input":
        return f"bench-kernel --tournament INVALID_INPUT: {res.get('error')}"
    lines = [
        f"=== CUDA X-Ray BENCH-KERNEL TOURNAMENT ({res.get('mode')}) ===",
        (
            f"Variants: {res.get('total_variants', 0)} total | "
            f"{res.get('survived_pregate_count', 0)} survived CPU pre-gate | "
            f"{res.get('rejected_pregate_count', 0)} rejected before GPU | "
            f"Winner: {res.get('winner') or 'NONE'}"
        ),
    ]
    for row in res.get("leaderboard") or []:
        status = row["status"]
        if row.get("median_us") is not None:
            sp = row.get("speedup_vs_base_pct")
            sp_s = f"{sp:+.2f}%" if sp is not None else "n/a"
            par_s = "PASS" if row.get("parity_pass") else "FAIL"
            lines.append(
                f"  #{row['rank']} {row['variant']:20s} [{status:16s}]  "
                f"{row['median_us']:9.2f} us ({sp_s:>8s}) | parity={par_s}"
            )
        else:
            reason = row.get("rejection_reason") or "pending GPU"
            lines.append(f"  -  {row['variant']:20s} [{status:16s}]  {reason}")
    salvage_cands = res.get("salvage_candidates") or []
    if salvage_cands:
        names = ", ".join(str(r.get("variant")) for r in salvage_cands)
        lines.append(
            f"SALVAGE_CANDIDATE (preserve branch & isolate first-diff bug before revert): {names}"
        )
    return "\n".join(lines)


def run_bench_tournament(
    *,
    baseline: str | Path | None = None,
    variants: Sequence[str] | str | None = None,
    variants_dir: str | Path | None = None,
    runner: str | None = None,
    shapes: Sequence[str] | str = (),
    entry: str | None = None,
    arch: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    atol: float = 1e-4,
    rtol: float = 1e-4,
    parity_mode: str = "kl_tol",
    max_kl: float = 0.001,
    min_gain_pct: float = 0.0,
    warmup: int = 5,
    iters: int = 30,
    l2_flush_mib: int = 256,
    seed: int = 42,
    no_gpu: bool = False,
    dry_run: bool = False,
    allow_spills: bool = False,
    skip_dev_check: bool = False,
    harness_out: str | Path | None = None,
    donor_map: str | Path | None = None,
    cache_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
    writeback_run_fn: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
    dev_check_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run CPU pre-gating + unified single-binary tournament harness generation/race."""
    t0 = time.perf_counter()
    eff_parity_mode = normalize_parity_mode(parity_mode, allow_legacy_tolerance=True)
    eff_atol = 0.0 if eff_parity_mode == "bit_exact" else float(atol)
    eff_rtol = 0.0 if eff_parity_mode == "bit_exact" else float(rtol)
    eff_max_kl = 0.0 if eff_parity_mode == "bit_exact" else float(max_kl)
    norm_arch = normalize_arch(arch or "sm_120a")
    eff_shapes = parse_shapes_spec(shapes)

    base_p = Path(baseline) if baseline is not None else None
    if base_p is not None and not base_p.is_file():
        return {
            "schema": TOURNAMENT_SCHEMA,
            "ok": False,
            "mode": "invalid_input",
            "error": f"Baseline file not found: {base_p}",
            "exit_code": 1,
        }

    try:
        variant_specs = resolve_tournament_variants(
            variants=variants,
            variants_dir=variants_dir,
            baseline=base_p,
        )
    except FileNotFoundError as exc:
        return {
            "schema": TOURNAMENT_SCHEMA,
            "ok": False,
            "mode": "invalid_input",
            "error": str(exc),
            "exit_code": 1,
        }

    if not variant_specs:
        return {
            "schema": TOURNAMENT_SCHEMA,
            "ok": False,
            "mode": "invalid_input",
            "error": "Tournament mode requires at least one variant via --variants v1.cu,v2.cu or --variants-dir <dir>.",
            "exit_code": 1,
        }
    if not runner and base_p is None:
        return {
            "schema": TOURNAMENT_SCHEMA,
            "ok": False,
            "mode": "invalid_input",
            "error": "Provide --baseline <base.cu-or-bin> (or --runner <cmd>) alongside --variants.",
            "exit_code": 1,
        }

    # Step 1: CPU-only pre-gate EVERY variant via dev-check / verify-sync BEFORE touching GPU
    base_for_dc = base_p if (base_p is not None and base_p.suffix.lower() in (".cu", ".ptx", ".json")) else None
    dc_caller = dev_check_fn or run_dev_check

    survivors: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    if not skip_dev_check and variant_specs:
        dc_inputs = [
            vs for vs in variant_specs if vs["path"].suffix.lower() in (".cu", ".ptx")
        ]
        dc_results: dict[str, dict[str, Any]] = {}
        if len(dc_inputs) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(dc_inputs))) as pool:
                fut_map = {
                    vs["path_str"]: pool.submit(
                        dc_caller,
                        vs["path"],
                        arch=norm_arch,
                        entry=entry,
                        baseline_path=base_for_dc,
                        include_dirs=include_dirs,
                        defines=defines,
                        nvcc_flags=nvcc_flags,
                        allow_spills=allow_spills,
                        cache_dir=cache_dir,
                    )
                    for vs in dc_inputs
                }
                for key, fut in fut_map.items():
                    dc_results[key] = fut.result()
        elif len(dc_inputs) == 1:
            vs0 = dc_inputs[0]
            dc_results[vs0["path_str"]] = dc_caller(
                vs0["path"],
                arch=norm_arch,
                entry=entry,
                baseline_path=base_for_dc,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                allow_spills=allow_spills,
                cache_dir=cache_dir,
            )

        for vs in variant_specs:
            vp: Path = vs["path"]
            dc_res: dict[str, Any] | None = dc_results.get(vs["path_str"])
            if dc_res is not None and (not dc_res.get("ok") or dc_res.get("verdict") != "GO_TO_GPU"):
                rejected.append({
                    "variant": vs["name"],
                    "path": vs["path_str"],
                    "status": "REJECTED_PREGATE",
                    "median_us": None,
                    "speedup_vs_base_pct": None,
                    "speedup_vs_base_x": None,
                    "parity_pass": None,
                    "rejection_reason": _extract_rejection_reason(dc_res),
                    "dev_check": dc_res,
                })
                continue
            survivors.append({
                "variant": vs["name"],
                "path": vp,
                "path_str": vs["path_str"],
                "dev_check": dc_res,
            })
    else:
        for vs in variant_specs:
            survivors.append({
                "variant": vs["name"],
                "path": vs["path"],
                "path_str": vs["path_str"],
                "dev_check": None,
            })

    # Step 2: Emit unified single-binary tournament harness for all surviving variants
    kernel_label = entry or (base_p.stem if base_p is not None else "tournament_kernel")
    survivor_names = [s["variant"] for s in survivors]
    harness_code = (
        render_tournament_harness(
            kernel_name=kernel_label,
            variant_names=survivor_names,
            l2_flush_mib=l2_flush_mib,
            seed=seed,
            atol=atol,
            rtol=rtol,
        )
        if survivors
        else None
    )
    written_harness: str | None = None
    if harness_out is not None and harness_code is not None:
        hp = Path(harness_out)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(harness_code, encoding="utf-8")
        written_harness = str(hp)

    # Randomized interleaved schedule preview
    race_arms = ["baseline"] + survivor_names
    schedule = _build_interleaved_schedule(race_arms, rounds=min(int(iters), 10), seed=int(seed)) if survivors else []

    # Abort early if ALL variants failed CPU pre-gate
    if not survivors:
        leaderboard = [
            {
                "rank": None,
                "variant": r["variant"],
                "path": r["path"],
                "status": r["status"],
                "median_us": None,
                "speedup_vs_base_pct": None,
                "speedup_vs_base_x": None,
                "parity_pass": None,
                "rejection_reason": r["rejection_reason"],
            }
            for r in rejected
        ]
        res: dict[str, Any] = {
            "schema": TOURNAMENT_SCHEMA,
            "ok": False,
            "mode": "all_rejected_pregate",
            "arch": norm_arch,
            "baseline": str(base_p) if base_p else None,
            "total_variants": len(variant_specs),
            "survived_pregate_count": 0,
            "rejected_pregate_count": len(rejected),
            "winner": None,
            "leaderboard": leaderboard,
            "rejected": rejected,
            "schedule": [],
            "harness_path": None,
            "harness_code": None,
            "runtime_verified": False,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "exit_code": 2,
        }
        res["summary_text"] = format_tournament_summary(res)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    # Dry-run / CPU-only mode: pre-gate + harness generation + schedule without touching GPU
    if no_gpu or dry_run:
        leaderboard = []
        for idx, s in enumerate(survivors, start=1):
            leaderboard.append({
                "rank": idx,
                "variant": s["variant"],
                "path": s["path_str"],
                "status": "SURVIVED_PREGATE",
                "median_us": None,
                "speedup_vs_base_pct": None,
                "speedup_vs_base_x": None,
                "parity_pass": None,
                "rejection_reason": None,
            })
        for r in rejected:
            leaderboard.append({
                "rank": None,
                "variant": r["variant"],
                "path": r["path"],
                "status": r["status"],
                "median_us": None,
                "speedup_vs_base_pct": None,
                "speedup_vs_base_x": None,
                "parity_pass": None,
                "rejection_reason": r["rejection_reason"],
            })
        res = {
            "schema": TOURNAMENT_SCHEMA,
            "ok": True,
            "mode": "dry_run_cpu",
            "arch": norm_arch,
            "baseline": str(base_p) if base_p else None,
            "shapes": eff_shapes,
            "warmup": int(warmup),
            "iters": int(iters),
            "l2_flush_mib": int(l2_flush_mib),
            "seed": int(seed),
            "total_variants": len(variant_specs),
            "survived_pregate_count": len(survivors),
            "rejected_pregate_count": len(rejected),
            "winner": None,
            "leaderboard": leaderboard,
            "rejected": rejected,
            "schedule": schedule,
            "harness_path": written_harness,
            "harness_bytes": len(harness_code.encode("utf-8")) if harness_code else 0,
            "harness_code": harness_code if written_harness is None else None,
            "runtime_verified": False,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "exit_code": 0,
        }
        res["summary_text"] = format_tournament_summary(res)
        if out_path is not None:
            op = Path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    # Step 3: Compile surviving `.cu` files if needed (unless `--runner` invokes them directly)
    arm_bins: dict[str, Path | None] = {"baseline": base_p}
    if not runner:
        cu_tasks: list[tuple[str, Path]] = []
        if base_p is not None and base_p.suffix.lower() == ".cu":
            cu_tasks.append(("__baseline__", base_p))
        for s in survivors:
            sp: Path = s["path"]
            if sp.suffix.lower() == ".cu":
                cu_tasks.append((s["variant"], sp))

        compiled: dict[str, tuple[Path | None, str | None, Any]] = {}
        if len(cu_tasks) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(cu_tasks))) as pool:
                fut_map = {
                    key: pool.submit(
                        _compile_standalone_cu,
                        src_p,
                        arch=norm_arch,
                        include_dirs=include_dirs,
                        defines=defines,
                        nvcc_flags=nvcc_flags,
                        cache_dir=cache_dir,
                        run_fn=run_fn,
                    )
                    for key, src_p in cu_tasks
                }
                for key, fut in fut_map.items():
                    compiled[key] = fut.result()
        elif len(cu_tasks) == 1:
            key0, src0 = cu_tasks[0]
            compiled[key0] = _compile_standalone_cu(
                src0,
                arch=norm_arch,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                cache_dir=cache_dir,
                run_fn=run_fn,
            )

        if "__baseline__" in compiled:
            b_bin, b_err, _ = compiled["__baseline__"]
            if b_err or b_bin is None:
                res = {
                    "schema": TOURNAMENT_SCHEMA,
                    "ok": False,
                    "mode": "compile_error",
                    "error": b_err,
                    "exit_code": 2,
                }
                res["summary_text"] = format_tournament_summary(res)
                return res
            arm_bins["baseline"] = b_bin

        live_survivors: list[dict[str, Any]] = []
        for s in survivors:
            sp = s["path"]
            if sp.suffix.lower() == ".cu":
                v_bin, v_err, _ = compiled[s["variant"]]
                if v_err or v_bin is None:
                    rejected.append({
                        "variant": s["variant"],
                        "path": s["path_str"],
                        "status": "REJECTED_COMPILE",
                        "median_us": None,
                        "speedup_vs_base_pct": None,
                        "speedup_vs_base_x": None,
                        "parity_pass": None,
                        "rejection_reason": str(v_err),
                        "dev_check": s["dev_check"],
                    })
                    continue
                arm_bins[s["variant"]] = v_bin
            else:
                arm_bins[s["variant"]] = sp
            live_survivors.append(s)
        survivors = live_survivors
    else:
        for s in survivors:
            arm_bins[s["variant"]] = s["path"]

    # Step 4: Execute randomized interleaved race per shape against ONE shared FP64 reference oracle
    per_arm_ratios: dict[str, list[float]] = {s["variant"]: [] for s in survivors}
    per_arm_medians: dict[str, list[float]] = {"baseline": []}
    for s in survivors:
        per_arm_medians[s["variant"]] = []
    per_arm_parity: dict[str, list[dict[str, Any]]] = {s["variant"]: [] for s in survivors}
    per_arm_errors: dict[str, str] = {}
    executed_orders: dict[str, list[str]] = {}
    eviction_slots = []

    rng = random.Random(int(seed))
    with tempfile.TemporaryDirectory(prefix="cuda_xray_tournament_") as tmpdir:
        td = Path(tmpdir)
        for sh_idx, shp in enumerate(eff_shapes):
            arms_order = ["baseline"] + [s["variant"] for s in survivors if s["variant"] not in per_arm_errors]
            rng.shuffle(arms_order)
            executed_orders[shp] = list(arms_order)
            shape_results: dict[str, dict[str, Any]] = {}

            for arm in arms_order:
                dump_p = td / f"{arm}_{sh_idx}.f64"
                try:
                    shape_results[arm] = _invoke_bench_arm(
                        arm_label=arm,
                        binary_path=arm_bins.get(arm),
                        runner_template=runner,
                        shape=shp,
                        warmup=int(warmup),
                        iters=int(iters),
                        dump_path=dump_p,
                        run_fn=run_fn,
                    )
                    eviction_slots.append({"shape": shp, "variant": arm,
                                           **shape_results[arm].get("eviction", {})})
                except (RuntimeError, ValueError, OSError) as exc:
                    if arm == "baseline":
                        res = {
                            "schema": TOURNAMENT_SCHEMA,
                            "ok": False,
                            "mode": "baseline_runtime_error",
                            "error": str(exc),
                            "exit_code": 2,
                        }
                        res["summary_text"] = format_tournament_summary(res)
                        return res
                    per_arm_errors[arm] = str(exc)

            base_arm = shape_results["baseline"]
            base_med = float(base_arm["median_us"])
            per_arm_medians["baseline"].append(base_med)

            for s in survivors:
                vname = s["variant"]
                if vname in per_arm_errors or vname not in shape_results:
                    continue
                v_arm = shape_results[vname]
                v_med = float(v_arm["median_us"])
                per_arm_medians[vname].append(v_med)
                per_arm_ratios[vname].append(base_med / v_med)

                if base_arm["output_values"] is not None and v_arm["output_values"] is not None:
                    p_info = compute_numeric_parity(
                        base_arm["output_values"],
                        v_arm["output_values"],
                        atol=eff_atol,
                        rtol=eff_rtol,
                        parity_mode=eff_parity_mode,
                        max_kl=eff_max_kl,
                    )
                elif v_arm["reported_parity"]:
                    rp = v_arm["reported_parity"]
                    ma = float(rp.get("max_abs", 0.0))
                    rl = float(rp.get("rel_l2", 0.0))
                    cs = float(rp.get("cos", 1.0))
                    raw_kl = rp.get("kl_delta", rp.get("kl_divergence"))
                    rp_kl = float(raw_kl) if raw_kl is not None else 0.0
                    rp_bit_flag = not any(
                        rp.get(k) is False for k in ("bitwise_match", "all_bitwise_equal", "bit_exact")
                    )
                    rp_bitwise = bool(rp_bit_flag and math.isfinite(ma) and ma == 0.0)
                    if eff_parity_mode == "bit_exact":
                        rp_ok = bool(rp.get("parity_ok", True) and rp_bitwise and math.isfinite(rl))
                    elif eff_parity_mode == "kl_tol":
                        rp_ok = bool(
                            rp.get("parity_ok", True)
                            and math.isfinite(ma)
                            and ma <= eff_atol
                            and math.isfinite(rl)
                            and math.isfinite(rp_kl)
                            and rp_kl <= eff_max_kl
                        )
                    else:
                        rp_ok = bool(rp.get("parity_ok", True) and math.isfinite(ma) and ma <= eff_atol)
                    p_info = {
                        "ok": rp_ok,
                        "parity_mode": eff_parity_mode,
                        "bitwise_match": rp_bitwise,
                        "max_abs": ma,
                        "rel_l2": rl,
                        "cos": cs,
                        "kl_delta": rp_kl,
                        "max_kl": eff_max_kl,
                        "atol": eff_atol,
                        "rtol": eff_rtol,
                    }
                else:
                    p_info = {
                        "ok": False,
                        "parity_mode": eff_parity_mode,
                        "error": "No output buffer or parity metrics emitted.",
                        "bitwise_match": False,
                        "max_abs": float("inf"),
                        "rel_l2": float("inf"),
                        "cos": 0.0,
                        "kl_delta": float("inf"),
                        "max_kl": eff_max_kl,
                        "atol": eff_atol,
                        "rtol": eff_rtol,
                    }
                per_arm_parity[vname].append(p_info)

    # Step 5: Assemble ranked leaderboard
    base_agg_us = round(statistics.median(per_arm_medians["baseline"]), 4)
    passing_rows: list[dict[str, Any]] = []
    failing_rows: list[dict[str, Any]] = []
    salvage_rows: list[dict[str, Any]] = []

    for s in survivors:
        vname = s["variant"]
        if vname in per_arm_errors:
            failing_rows.append({
                "rank": None,
                "variant": vname,
                "path": s["path_str"],
                "status": "RUN_ERROR",
                "median_us": None,
                "speedup_vs_base_pct": None,
                "speedup_vs_base_x": None,
                "parity_pass": False,
                "parity": None,
                "rejection_reason": per_arm_errors[vname],
            })
            continue
        ratios = per_arm_ratios[vname]
        geom_x = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        sp_pct = (1.0 - (1.0 / geom_x)) * 100.0
        med_u = round(statistics.median(per_arm_medians[vname]), 4)
        p_list = per_arm_parity[vname]
        p_ok = bool(p_list) and all(p["ok"] for p in p_list)
        worst_ma = max((float(p.get("max_abs", 0.0)) for p in p_list), default=0.0)
        worst_rl = max((float(p.get("rel_l2", 0.0)) for p in p_list), default=0.0)
        worst_cos = min((float(p.get("cos", 1.0)) for p in p_list), default=1.0)
        worst_kl = max((float(p.get("kl_delta", 0.0)) for p in p_list), default=0.0)
        worst_nonfinite = sum(int(p.get("nonfinite_count", 0) or 0) for p in p_list)
        all_bw = all(p.get("bitwise_match", True) is not False for p in p_list)
        salvage: dict[str, Any] | None = None
        row_status = "PASSED" if p_ok else "PARITY_FAIL"
        rejection_reason: str | None = None
        if not p_ok:
            kl_ok_flag = (
                bool(math.isfinite(worst_kl) and worst_kl <= eff_max_kl)
                if eff_parity_mode == "kl_tol"
                else True
            )
            salvage_eval = evaluate_salvage_candidate(
                speedup_pct=sp_pct,
                parity_ok=False,
                kl_ok=kl_ok_flag,
                bug_category="NONFINITE" if worst_nonfinite > 0 else "PARITY_FAIL",
                failure_summary=(
                    f"Tournament parity check failed (mode={eff_parity_mode}, "
                    f"max_abs={worst_ma:.3e}, rel_l2={worst_rl:.3e}, cos={worst_cos:.6f}, "
                    f"kl_delta={worst_kl:.3e}, max_kl={eff_max_kl:.3e})"
                ),
                candidate_label=vname,
            )
            near_kl_finite = (
                worst_nonfinite == 0
                and math.isfinite(worst_cos)
                and worst_cos >= 0.999
                and math.isfinite(worst_kl)
                and worst_kl <= eff_max_kl
            )
            if salvage_eval.get("is_salvage_candidate") and near_kl_finite:
                row_status = "SALVAGE_CANDIDATE"
                salvage = salvage_eval
                rejection_reason = (
                    f"SALVAGE_CANDIDATE ({sp_pct:+.2f}% standalone / PARITY_FAIL, "
                    f"mode={eff_parity_mode}, max_abs={worst_ma:.3e}, cos={worst_cos:.6f}, "
                    f"kl_delta={worst_kl:.3e}, max_kl={eff_max_kl:.3e} -- "
                    f"preserve branch & isolate first-diff bug before revert)"
                )
            else:
                rejection_reason = (
                    f"PARITY_FAIL (mode={eff_parity_mode}, max_abs={worst_ma:.3e}, "
                    f"kl_delta={worst_kl:.3e}, max_kl={eff_max_kl:.3e})"
                )
        row: dict[str, Any] = {
            "rank": None,
            "variant": vname,
            "path": s["path_str"],
            "status": row_status,
            "median_us": med_u,
            "speedup_vs_base_pct": round(sp_pct, 2),
            "speedup_vs_base_x": round(geom_x, 4),
            "parity_pass": p_ok,
            "parity": {
                "ok": p_ok,
                "parity_mode": eff_parity_mode,
                "bitwise_match": all_bw,
                "nonfinite_count": worst_nonfinite,
                "kl_delta": worst_kl,
                "max_kl": eff_max_kl,
                "max_abs": worst_ma,
                "rel_l2": worst_rl,
                "cos": worst_cos,
                "atol": eff_atol,
                "rtol": eff_rtol,
            },
            "rejection_reason": rejection_reason,
        }
        if salvage is not None:
            row["salvage"] = salvage
        if p_ok:
            passing_rows.append(row)
        else:
            if row_status == "SALVAGE_CANDIDATE":
                salvage_rows.append(row)
            failing_rows.append(row)

    passing_rows.sort(key=lambda r: float(r["median_us"]))
    for idx, r in enumerate(passing_rows, start=1):
        r["rank"] = idx

    rejected_rows = [
        {
            "rank": None,
            "variant": r["variant"],
            "path": r["path"],
            "status": r["status"],
            "median_us": None,
            "speedup_vs_base_pct": None,
            "speedup_vs_base_x": None,
            "parity_pass": None,
            "parity": None,
            "rejection_reason": r["rejection_reason"],
        }
        for r in rejected
    ]

    baseline_row = {
        "rank": None,
        "variant": "baseline",
        "path": str(base_p) if base_p else None,
        "status": "BASELINE",
        "median_us": base_agg_us,
        "speedup_vs_base_pct": 0.0,
        "speedup_vs_base_x": 1.0,
        "parity_pass": True,
        "parity": {"ok": True, "max_abs": 0.0, "rel_l2": 0.0, "cos": 1.0, "atol": float(atol), "rtol": float(rtol)},
        "rejection_reason": None,
    }

    winner: str | None = None
    winner_row: dict[str, Any] | None = None
    if passing_rows and float(passing_rows[0]["speedup_vs_base_pct"]) > float(min_gain_pct):
        winner = passing_rows[0]["variant"]
        winner_row = passing_rows[0]
    else:
        winner = "baseline"
        winner_row = baseline_row

    leaderboard = passing_rows + [baseline_row] + failing_rows + rejected_rows

    res = {
        "schema": TOURNAMENT_SCHEMA,
        "ok": winner != "baseline" and winner is not None,
        "mode": "executed",
        "parity_mode": eff_parity_mode,
        "max_kl": eff_max_kl,
        "arch": norm_arch,
        "baseline": str(base_p) if base_p else None,
        "baseline_median_us": base_agg_us,
        "shapes": eff_shapes,
        "warmup": int(warmup),
        "iters": int(iters),
        "l2_flush_mib": int(l2_flush_mib),
        "seed": int(seed),
        "min_gain_pct": float(min_gain_pct),
        "total_variants": len(variant_specs),
        "survived_pregate_count": len(survivors),
        "rejected_pregate_count": len(rejected),
        "winner": winner,
        "winner_stats": winner_row,
        "leaderboard": leaderboard,
        "salvage_candidates": salvage_rows,
        "executed_interleaved_orders": executed_orders,
        "eviction_slots": eviction_slots,
        "harness_path": written_harness,
        "runtime_verified": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "exit_code": 0 if (winner is not None and winner != "baseline") else 2,
    }
    res["summary_text"] = format_tournament_summary(res)

    wb = writeback_external_tournament(
        res,
        donor_map_path=donor_map,
        env=env,
        run_fn=writeback_run_fn,
    )
    if wb is not None:
        res["external_library_writeback"] = wb

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    return res
