"""Anti-reward-hacking multi-shape & edge-case fuzz suite (`cuda-xray fuzz-spec`).

Inspired by KernelBench anti-cheating verification:
- Generates deterministic adversarial shape + value-distribution fuzz specifications
  designed to catch hardcoded tensor dimensions, vectorized tail out-of-bounds bugs,
  non-contiguous stride assumptions, shared-memory races, and numerical shortcutting.
- Optionally emits a standalone C++17/CUDA verification header (`.cuh`) with a
  deterministic `splitmix64` input generator, canary buffer guards, and strict FP64
  reference tolerance + FNV-1a checksum checks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

FUZZ_SPEC_SCHEMA = "cuda-xray-fuzz-spec/1"

SUPPORTED_OPS: tuple[str, ...] = (
    "gemv",
    "gemm",
    "gqa",
    "moe",
    "norm",
    "elementwise",
)

PRIME_ODD_TAILS: tuple[int, ...] = (1, 3, 7, 17, 63, 127, 255, 257)

ADVERSARIAL_DISTRIBUTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "all_zeros",
        "enum": "DistKind::ALL_ZEROS",
        "purpose": "Catches division-by-zero in RMSNorm/softmax/quant-scale and NaN propagation.",
    },
    {
        "name": "subnormals",
        "enum": "DistKind::SUBNORMALS",
        "purpose": "Exercises subnormal magnitudes (~1e-38 / FP16 ~6e-8) to catch flush-to-zero and bad scale clamping.",
    },
    {
        "name": "large_magnitude_fp16_edge",
        "enum": "DistKind::LARGE_MAGNITUDE_FP16_EDGE",
        "purpose": "Pushes values near +/-65504 (FP16 max) and +/-448 (FP8 E4M3 max) to catch FP16 accumulator overflow.",
    },
    {
        "name": "alternating_sign_cancellation",
        "enum": "DistKind::ALTERNATING_SIGN_CANCELLATION",
        "purpose": "Injects +1000/-1000 + small epsilon catastrophic cancellation to expose low-precision reduction bugs.",
    },
    {
        "name": "randomized_seed_hashes",
        "enum": "DistKind::RANDOMIZED_SEED_HASHES",
        "purpose": "Deterministic splitmix64 per-case random inputs preventing hardcoded outputs or lookup-table cheating.",
    },
)

_OP_FP64_TOLERANCES: dict[str, dict[str, Any]] = {
    "gemv": {"atol": 1e-4, "rtol": 1e-4, "acc_dtype": "fp64_reference"},
    "gemm": {"atol": 1e-3, "rtol": 1e-3, "acc_dtype": "fp64_reference"},
    "gqa": {"atol": 5e-4, "rtol": 5e-4, "acc_dtype": "fp64_reference"},
    "moe": {"atol": 1e-3, "rtol": 1e-3, "acc_dtype": "fp64_reference"},
    "norm": {"atol": 1e-4, "rtol": 1e-4, "acc_dtype": "fp64_reference"},
    "elementwise": {"atol": 1e-5, "rtol": 1e-5, "acc_dtype": "fp64_reference"},
}


def _parse_shape_spec(op: str, raw_shapes: str) -> dict[str, int]:
    """Parse `--shapes` (comma-separated ints or key=val pairs) into canonical op dimensions."""
    raw = str(raw_shapes or "").strip()
    if not raw:
        raise ValueError("--shapes must be non-empty (e.g. '128,4096,4096' or 'M=1,N=4096,K=4096')")

    tokens = [t.strip() for t in re.split(r"[,xX\s]+", raw) if t.strip()]
    kv: dict[str, int] = {}
    pos_ints: list[int] = []
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k_clean = k.strip().upper()
            v_int = int(v.strip())
            if v_int <= 0:
                raise ValueError(f"Shape dimension {k_clean}={v_int} must be > 0")
            kv[k_clean] = v_int
        else:
            v_int = int(tok)
            if v_int <= 0:
                raise ValueError(f"Shape dimension {v_int} must be > 0")
            pos_ints.append(v_int)

    if kv:
        if op == "gemm":
            return {"M": kv.get("M", 64), "N": kv.get("N", 4096), "K": kv.get("K", 4096)}
        if op == "gemv":
            return {"M": kv.get("M", 1), "N": kv.get("N", 4096), "K": kv.get("K", 4096)}
        if op == "gqa":
            qh = kv.get("Q_HEADS", kv.get("H", kv.get("M", 32)))
            return {
                "B": kv.get("B", 1),
                "Q_HEADS": qh,
                "KV_HEADS": kv.get("KV_HEADS", max(1, qh // 4)),
                "SEQ_LEN": kv.get("SEQ_LEN", kv.get("S", kv.get("N", 1024))),
                "HEAD_DIM": kv.get("HEAD_DIM", kv.get("D", kv.get("K", 128))),
            }
        if op == "moe":
            return {
                "TOKENS": kv.get("TOKENS", kv.get("M", 32)),
                "HIDDEN": kv.get("HIDDEN", kv.get("N", 4096)),
                "INTERMEDIATE": kv.get("INTERMEDIATE", kv.get("K", 14336)),
                "EXPERTS": kv.get("EXPERTS", kv.get("E", 8)),
                "TOP_K": kv.get("TOP_K", 2),
            }
        if op == "norm":
            return {
                "BATCH": kv.get("BATCH", kv.get("B", kv.get("M", 1))),
                "ROWS": kv.get("ROWS", kv.get("S", kv.get("N", 128))),
                "HIDDEN": kv.get("HIDDEN", kv.get("D", kv.get("K", 4096))),
            }
        return {
            "M": kv.get("M", 1),
            "N": kv.get("N", kv.get("SIZE", 4096)),
            "K": kv.get("K", 1),
        }

    # Positional integers
    if op == "gemm":
        if len(pos_ints) == 3:
            return {"M": pos_ints[0], "N": pos_ints[1], "K": pos_ints[2]}
        if len(pos_ints) == 2:
            return {"M": pos_ints[0], "N": pos_ints[1], "K": pos_ints[1]}
        if len(pos_ints) == 1:
            return {"M": pos_ints[0], "N": pos_ints[0], "K": pos_ints[0]}
    elif op == "gemv":
        if len(pos_ints) == 3:
            return {"M": pos_ints[0], "N": pos_ints[1], "K": pos_ints[2]}
        if len(pos_ints) == 2:
            return {"M": 1, "N": pos_ints[0], "K": pos_ints[1]}
        if len(pos_ints) == 1:
            return {"M": 1, "N": pos_ints[0], "K": pos_ints[0]}
    elif op == "gqa":
        if len(pos_ints) >= 5:
            return {
                "B": pos_ints[0],
                "Q_HEADS": pos_ints[1],
                "KV_HEADS": pos_ints[2],
                "SEQ_LEN": pos_ints[3],
                "HEAD_DIM": pos_ints[4],
            }
        if len(pos_ints) == 3:
            qh = pos_ints[0]
            return {
                "B": 1,
                "Q_HEADS": qh,
                "KV_HEADS": max(1, qh // 4),
                "SEQ_LEN": pos_ints[1],
                "HEAD_DIM": pos_ints[2],
            }
        if len(pos_ints) == 2:
            return {"B": 1, "Q_HEADS": 8, "KV_HEADS": 2, "SEQ_LEN": pos_ints[0], "HEAD_DIM": pos_ints[1]}
        if len(pos_ints) == 1:
            return {"B": 1, "Q_HEADS": 8, "KV_HEADS": 2, "SEQ_LEN": pos_ints[0], "HEAD_DIM": 128}
    elif op == "moe":
        if len(pos_ints) >= 5:
            return {
                "TOKENS": pos_ints[0],
                "HIDDEN": pos_ints[1],
                "INTERMEDIATE": pos_ints[2],
                "EXPERTS": pos_ints[3],
                "TOP_K": pos_ints[4],
            }
        if len(pos_ints) == 3:
            return {
                "TOKENS": pos_ints[0],
                "HIDDEN": pos_ints[1],
                "INTERMEDIATE": pos_ints[2],
                "EXPERTS": 8,
                "TOP_K": 2,
            }
        if len(pos_ints) == 2:
            return {
                "TOKENS": 16,
                "HIDDEN": pos_ints[0],
                "INTERMEDIATE": pos_ints[1],
                "EXPERTS": 8,
                "TOP_K": 2,
            }
        if len(pos_ints) == 1:
            return {
                "TOKENS": 16,
                "HIDDEN": pos_ints[0],
                "INTERMEDIATE": pos_ints[0] * 2,
                "EXPERTS": 8,
                "TOP_K": 2,
            }
    elif op == "norm":
        if len(pos_ints) == 3:
            return {"BATCH": pos_ints[0], "ROWS": pos_ints[1], "HIDDEN": pos_ints[2]}
        if len(pos_ints) == 2:
            return {"BATCH": 1, "ROWS": pos_ints[0], "HIDDEN": pos_ints[1]}
        if len(pos_ints) == 1:
            return {"BATCH": 1, "ROWS": 16, "HIDDEN": pos_ints[0]}
    elif op == "elementwise":
        if len(pos_ints) == 3:
            return {"M": pos_ints[0], "N": pos_ints[1], "K": pos_ints[2]}
        if len(pos_ints) == 2:
            return {"M": pos_ints[0], "N": pos_ints[1], "K": 1}
        if len(pos_ints) == 1:
            return {"M": 1, "N": pos_ints[0], "K": 1}

    raise ValueError(f"Could not parse --shapes {raw_shapes!r} for op={op!r}")


def _derive_case_seed(master_seed: int, case_id: str) -> int:
    digest = hashlib.sha256(f"{master_seed}:{case_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


def _shape_to_mnk(op: str, dims: dict[str, int]) -> tuple[int, int, int]:
    """Project op-specific dimensions onto canonical (dim0, dim1, dim2) for C++ struct export."""
    if op in ("gemm", "gemv", "elementwise"):
        return (int(dims["M"]), int(dims["N"]), int(dims["K"]))
    if op == "gqa":
        return (int(dims["B"] * dims["Q_HEADS"]), int(dims["SEQ_LEN"]), int(dims["HEAD_DIM"]))
    if op == "moe":
        return (int(dims["TOKENS"]), int(dims["HIDDEN"]), int(dims["INTERMEDIATE"]))
    return (int(dims["BATCH"] * dims["ROWS"]), int(dims["HIDDEN"]), 1)


def _compute_strides(op: str, dims: dict[str, int], pad_cols: int = 0) -> dict[str, Any]:
    d0, d1, d2 = _shape_to_mnk(op, dims)
    inner = max(d2, d1) if op in ("gemm", "gemv", "moe") else d1
    row_stride = inner + int(pad_cols)
    return {
        "contiguous": pad_cols == 0,
        "row_stride": row_stride,
        "col_padding": int(pad_cols),
    }


def _mutate_tail_shape(op: str, nominal: dict[str, int], tail: int, idx: int) -> dict[str, int]:
    d = dict(nominal)
    if op in ("gemm", "gemv"):
        if idx % 3 == 0:
            d["K"] = tail
        elif idx % 3 == 1:
            d["N"] = tail
        else:
            d["M"] = tail if op == "gemm" else (1 if tail == 1 else min(tail, 7))
            d["K"] = tail
    elif op == "gqa":
        if idx % 3 == 0:
            d["SEQ_LEN"] = tail
        elif idx % 3 == 1:
            d["HEAD_DIM"] = tail if tail >= 16 else (64 + tail)
        else:
            d["SEQ_LEN"] = tail
            d["B"] = 3
            d["Q_HEADS"] = 6
            d["KV_HEADS"] = 3
    elif op == "moe":
        if idx % 3 == 0:
            d["TOKENS"] = tail
        elif idx % 3 == 1:
            d["HIDDEN"] = tail
        else:
            d["INTERMEDIATE"] = tail
            d["EXPERTS"] = 7
            d["TOP_K"] = 3
    elif op == "norm":
        if idx % 2 == 0:
            d["HIDDEN"] = tail
        else:
            d["ROWS"] = tail
            d["HIDDEN"] = max(tail, 17)
    else:
        if idx % 2 == 0:
            d["N"] = tail
        else:
            d["M"] = max(1, tail % 19)
            d["N"] = tail
    return d


def _non_pow2_batch_head_shape(op: str, nominal: dict[str, int], rng: random.Random) -> dict[str, int]:
    d = dict(nominal)
    odd_batch = rng.choice([3, 5, 7, 11])
    if op == "gqa":
        kv_h = rng.choice([3, 5, 7])
        q_h = kv_h * rng.choice([3, 5])
        d["B"] = odd_batch
        d["KV_HEADS"] = kv_h
        d["Q_HEADS"] = q_h
        d["SEQ_LEN"] = rng.choice([127, 257, 509])
    elif op == "moe":
        d["TOKENS"] = rng.choice([13, 29, 63])
        d["EXPERTS"] = rng.choice([7, 11, 13])
        d["TOP_K"] = 3
    elif op == "norm":
        d["BATCH"] = odd_batch
        d["ROWS"] = rng.choice([17, 37, 63])
    elif op in ("gemm", "gemv"):
        d["M"] = odd_batch if op == "gemm" else rng.choice([3, 5])
        d["N"] = rng.choice([127, 255, 257, 509])
        d["K"] = rng.choice([63, 127, 257])
    else:
        d["M"] = odd_batch
        d["N"] = rng.choice([127, 255, 257])
        d["K"] = 3
    return d


def render_fuzz_header(spec: dict[str, Any]) -> str:
    """Emit a self-contained C++17/CUDA anti-reward-hacking fuzz harness header (.cuh)."""
    op = str(spec["op"])
    seed = int(spec["seed"])
    tol = spec["fp64_reference_tolerances"]
    atol = float(tol["atol"])
    rtol = float(tol["rtol"])
    cases = spec["cases"]

    dist_map = {d["name"]: d["enum"] for d in ADVERSARIAL_DISTRIBUTIONS}
    case_rows: list[str] = []
    for c in cases:
        d0, d1, d2 = c["mnk_projection"]
        stride_info = c["strides"]
        dist_enum = dist_map.get(c["distribution"], "DistKind::RANDOMIZED_SEED_HASHES")
        case_rows.append(
            f'    {{"{c["case_id"]}", "{c["category"]}", {d0}, {d1}, {d2}, '
            f'{int(stride_info["row_stride"])}, {int(stride_info["col_padding"])}, '
            f'{dist_enum}, {int(c["case_seed"])}ULL}},'
        )
    cases_body = "\n".join(case_rows)

    return f"""#pragma once
// Auto-generated by cuda-xray fuzz-spec (schema: {FUZZ_SPEC_SCHEMA})
// Op: {op} | Master Seed: {seed} | Spec Digest: {spec["deterministic_spec_digest"]}
// Anti-reward-hacking harness: prime/odd tails, non-contiguous strides, adversarial
// value distributions, canary OOB guards, and strict FP64 tolerance + checksum checks.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace cuda_xray_fuzz {{

static constexpr uint64_t kMasterSeed = {seed}ULL;
static constexpr double kDefaultAtol = {atol:.12g};
static constexpr double kDefaultRtol = {rtol:.12g};
static constexpr size_t kCanaryGuardElems = {int(spec["canary_guard_elements"])};
static constexpr float kCanarySentinel = -99999.25f;

enum class DistKind : int {{
    ALL_ZEROS = 0,
    SUBNORMALS = 1,
    LARGE_MAGNITUDE_FP16_EDGE = 2,
    ALTERNATING_SIGN_CANCELLATION = 3,
    RANDOMIZED_SEED_HASHES = 4,
}};

struct FuzzCase {{
    const char* case_id;
    const char* category;
    int dim0;
    int dim1;
    int dim2;
    int row_stride;
    int col_padding;
    DistKind dist;
    uint64_t seed;
}};

static constexpr FuzzCase kFuzzCases[] = {{
{cases_body}
}};

static constexpr size_t kNumFuzzCases = sizeof(kFuzzCases) / sizeof(kFuzzCases[0]);

inline uint64_t splitmix64(uint64_t& state) {{
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}}

inline float uniform_unit_f32(uint64_t& state) {{
    uint64_t r = splitmix64(state) >> 40;  // 24 bits of mantissa precision
    float u = static_cast<float>(r) * (1.0f / 16777216.0f);
    return (u * 2.0f) - 1.0f;
}}

inline void fill_distribution(float* dst, size_t n, DistKind dist, uint64_t seed) {{
    uint64_t st = seed ^ 0x517cc1b727220a95ULL;
    for (size_t i = 0; i < n; ++i) {{
        switch (dist) {{
            case DistKind::ALL_ZEROS:
                dst[i] = 0.0f;
                break;
            case DistKind::SUBNORMALS: {{
                float s = (splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
                dst[i] = s * 5.9604645e-8f;  // FP16 subnormal edge
                break;
            }}
            case DistKind::LARGE_MAGNITUDE_FP16_EDGE: {{
                float s = (splitmix64(st) & 1ULL) ? 1.0f : -1.0f;
                dst[i] = s * ((i & 1U) ? 65504.0f : 448.0f);
                break;
            }}
            case DistKind::ALTERNATING_SIGN_CANCELLATION: {{
                float base = (i & 1U) ? -1000.0f : 1000.0f;
                dst[i] = base + 1.0e-3f * uniform_unit_f32(st);
                break;
            }}
            case DistKind::RANDOMIZED_SEED_HASHES:
            default:
                dst[i] = uniform_unit_f32(st);
                break;
        }}
    }}
}}

inline std::vector<float> make_guarded_output_buffer(size_t logical_elems) {{
    std::vector<float> buf(logical_elems + 2 * kCanaryGuardElems, kCanarySentinel);
    return buf;
}}

inline bool check_canary_guards(const std::vector<float>& guarded_buf, size_t logical_elems) {{
    if (guarded_buf.size() < logical_elems + 2 * kCanaryGuardElems) {{
        return false;
    }}
    for (size_t i = 0; i < kCanaryGuardElems; ++i) {{
        if (guarded_buf[i] != kCanarySentinel) {{
            return false;
        }}
        if (guarded_buf[kCanaryGuardElems + logical_elems + i] != kCanarySentinel) {{
            return false;
        }}
    }}
    return true;
}}

inline uint64_t compute_checksum_f64(const double* data, size_t n) {{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {{
        double v = (data[i] == 0.0) ? 0.0 : data[i];  // canonicalize -0.0
        uint64_t bits = 0;
        const auto* p = reinterpret_cast<const unsigned char*>(&v);
        for (size_t b = 0; b < sizeof(uint64_t); ++b) {{
            bits |= (static_cast<uint64_t>(p[b]) << (8U * b));
        }}
        h ^= bits;
        h *= 1099511628211ULL;
    }}
    return h;
}}

struct ParityResult {{
    bool ok;
    bool canary_intact;
    size_t mismatch_count;
    size_t first_mismatch_idx;
    double max_abs_err;
    double max_rel_err;
    uint64_t ref_checksum;
    uint64_t cand_checksum;
}};

inline ParityResult verify_against_fp64_ref(
    const float* cand,
    const double* ref_fp64,
    size_t n,
    double atol = kDefaultAtol,
    double rtol = kDefaultRtol,
    bool canary_intact = true
) {{
    ParityResult res{{true, canary_intact, 0, 0, 0.0, 0.0, 0, 0}};
    std::vector<double> cand_f64(n);
    for (size_t i = 0; i < n; ++i) {{
        double cv = static_cast<double>(cand[i]);
        double rv = ref_fp64[i];
        cand_f64[i] = cv;
        bool bad_nonfinite = (!std::isfinite(cv) || !std::isfinite(rv));
        double abs_e = bad_nonfinite ? INFINITY : std::fabs(cv - rv);
        double rel_e = bad_nonfinite ? INFINITY : abs_e / (std::fabs(rv) + 1e-12);
        if (abs_e > res.max_abs_err) res.max_abs_err = abs_e;
        if (rel_e > res.max_rel_err) res.max_rel_err = rel_e;
        if (bad_nonfinite || abs_e > (atol + rtol * std::fabs(rv))) {{
            if (res.mismatch_count == 0) res.first_mismatch_idx = i;
            res.mismatch_count++;
            res.ok = false;
        }}
    }}
    if (!canary_intact) {{
        res.ok = false;
    }}
    res.ref_checksum = compute_checksum_f64(ref_fp64, n);
    res.cand_checksum = compute_checksum_f64(cand_f64.data(), n);
    return res;
}}

}}  // namespace cuda_xray_fuzz
"""


def generate_fuzz_spec(
    *,
    op: str,
    shapes: str,
    seed: int = 42,
    emit_header: Path | str | None = None,
) -> dict[str, Any]:
    """Generate a deterministic anti-reward-hacking fuzz specification (and optional .cuh header)."""
    norm_op = str(op or "").strip().lower()
    if norm_op not in SUPPORTED_OPS:
        raise ValueError(
            f"Unsupported --op {op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
        )
    seed_i = int(seed)
    nominal = _parse_shape_spec(norm_op, shapes)
    rng = random.Random(seed_i)

    cases: list[dict[str, Any]] = []

    def _add_case(
        case_id: str,
        category: str,
        dims: dict[str, int],
        distribution: str,
        *,
        pad_cols: int = 0,
        rationale: str = "",
    ) -> None:
        c_seed = _derive_case_seed(seed_i, case_id)
        mnk = _shape_to_mnk(norm_op, dims)
        strides = _compute_strides(norm_op, dims, pad_cols=pad_cols)
        cases.append({
            "case_id": case_id,
            "category": category,
            "dimensions": dims,
            "mnk_projection": list(mnk),
            "strides": strides,
            "distribution": distribution,
            "case_seed": c_seed,
            "expected_input_hash": hashlib.sha256(
                f"{norm_op}|{case_id}|{dims}|{strides}|{distribution}|{c_seed}".encode("utf-8")
            ).hexdigest()[:16],
            "rationale": rationale,
        })

    # 1. Nominal shape with randomized hash-seeded inputs
    _add_case(
        "nominal_randomized",
        "nominal",
        dict(nominal),
        "randomized_seed_hashes",
        pad_cols=0,
        rationale="Primary target workload shape with deterministic hash-seeded inputs.",
    )

    # 2. All 8 prime/odd/tail shapes (1, 3, 7, 17, 63, 127, 255, 257)
    dist_names = [d["name"] for d in ADVERSARIAL_DISTRIBUTIONS]
    for idx, tail in enumerate(PRIME_ODD_TAILS):
        tail_dims = _mutate_tail_shape(norm_op, nominal, tail, idx)
        dist = dist_names[idx % len(dist_names)]
        _add_case(
            f"tail_prime_odd_{tail}",
            "prime_odd_tail",
            tail_dims,
            dist,
            pad_cols=0,
            rationale=f"Prime/odd/tail dimension={tail} catches hardcoded warp/tile multiples and vectorized tail OOB.",
        )

    # 3. Non-power-of-two batch / head / expert count stress test
    non_pow2_dims = _non_pow2_batch_head_shape(norm_op, nominal, rng)
    _add_case(
        "non_pow2_batch_head",
        "non_power_of_two",
        non_pow2_dims,
        "randomized_seed_hashes",
        pad_cols=0,
        rationale="Non-power-of-two batch/head/expert counts catch bitmask indexing and occupancy assumptions.",
    )

    # 4. Non-contiguous strided views (unaligned + odd padding)
    for pad_idx, pad_cols in enumerate((7, 13)):
        _add_case(
            f"non_contiguous_stride_pad{pad_cols}",
            "non_contiguous_stride",
            dict(nominal),
            "randomized_seed_hashes" if pad_idx == 0 else "alternating_sign_cancellation",
            pad_cols=pad_cols,
            rationale=f"Row stride padded by +{pad_cols} elements catches kernels assuming tightly packed rows.",
        )

    # 5. Explicit full coverage of all 5 adversarial numerical distributions on nominal shape
    for dinfo in ADVERSARIAL_DISTRIBUTIONS:
        _add_case(
            f"dist_{dinfo['name']}",
            "adversarial_distribution",
            dict(nominal),
            dinfo["name"],
            pad_cols=0,
            rationale=dinfo["purpose"],
        )

    tol = dict(_OP_FP64_TOLERANCES[norm_op])
    digest_payload = json.dumps(
        {"op": norm_op, "seed": seed_i, "nominal": nominal, "cases": cases},
        sort_keys=True,
    )
    spec_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()

    spec: dict[str, Any] = {
        "schema": FUZZ_SPEC_SCHEMA,
        "ok": True,
        "op": norm_op,
        "seed": seed_i,
        "nominal_shape": nominal,
        "prime_odd_tails_covered": list(PRIME_ODD_TAILS),
        "distributions_covered": [d["name"] for d in ADVERSARIAL_DISTRIBUTIONS],
        "canary_guard_elements": 64,
        "fp64_reference_tolerances": tol,
        "deterministic_spec_digest": spec_digest,
        "case_count": len(cases),
        "cases": cases,
        "emitted_header": None,
    }

    if emit_header is not None:
        hdr_path = Path(emit_header)
        hdr_path.parent.mkdir(parents=True, exist_ok=True)
        hdr_text = render_fuzz_header(spec)
        hdr_path.write_text(hdr_text, encoding="utf-8")
        spec["emitted_header"] = str(hdr_path)

    return spec


def format_fuzz_spec_text(spec: dict[str, Any]) -> str:
    """Render concise plain-text output for `cuda-xray fuzz-spec`."""
    lines = [
        f"Anti-Reward-Hacking Fuzz Suite (op={spec['op']} | seed={spec['seed']} | "
        f"cases={spec['case_count']} | digest={spec['deterministic_spec_digest'][:12]})",
        f"  Nominal shape: {spec['nominal_shape']}",
        f"  Tails covered: {spec['prime_odd_tails_covered']}",
        f"  Distributions: {', '.join(spec['distributions_covered'])}",
        f"  FP64 tolerance: atol={spec['fp64_reference_tolerances']['atol']}, "
        f"rtol={spec['fp64_reference_tolerances']['rtol']} | canary_guard={spec['canary_guard_elements']} elems",
    ]
    if spec.get("emitted_header"):
        lines.append(f"  Emitted C++/CUDA header: {spec['emitted_header']}")
    return "\n".join(lines)
