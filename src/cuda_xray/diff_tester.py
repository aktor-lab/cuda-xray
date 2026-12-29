"""Mandatory differential correctness verifier with dual-side output poison canaries.

Must pass before `cuda-xray pick` is allowed to benchmark or persist a winner.
Every receipt embeds a canonical manifest (`canonical_manifest`) and unkeyed integrity
digest (`receipt_sha256` over the entire receipt body, plus `manifest_sha256`) bound to:
  - Rehashed on-disk baseline & candidate binary artifacts AND invoked runner executables
  - Ordered variant roles, unique labels, function names, diff_cmd and bench_cmd argv
  - Target device identity, toolchain metadata, output dtype/expression, inputs, seed, policy
  - Exact deployment/timed workload (`base_shape`) PLUS aligned and real odd/vector-residue tail shapes
  - SHA-256 input hashes verified immutable on EVERY read-only input before and after execution

Note: `receipt_sha256` is an unkeyed integrity checksum to detect accidental staleness or edits;
if adversarial local tampering is in scope, wrap receipts with an external HMAC/keyed signature.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from .arch_check import (
    _incompatible as _arch_image_incompatible,
    ar_archive_has_cuda_device_sections,
    binding_errors,
    check_arch_portability,
    elf_has_cuda_device_sections,
    inspect_cuda_artifact,
    inspect_host_elf,
    is_ar_archive,
    is_fatbin_magic,
    normalize_host_isa,
)
from .chip_profiles import base_arch, normalize_arch, resolve_chip_profile
from .methodology import (
    DEFAULT_MAX_KL,
    DEFAULT_SALVAGE_E2E_PCT,
    DEFAULT_SALVAGE_STANDALONE_PCT,
    compute_softmax_kl_delta,
    evaluate_salvage_candidate,
    normalize_parity_mode,
    resolve_kl_tol_bounds,
)

SCHEMA = "cuda-xray-diff-receipt/3"
_RE_CUDA_UUID = re.compile(
    r"^(?:GPU|MIG)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_RE_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_SHA256_HEX_RE = _RE_SHA256_HEX
TENSOR_HASH_KEYS: tuple[str, ...] = (
    "raw_input_a_sha256",
    "raw_input_b_sha256",
    "weights_sha256",
    "prequant_x_sha256",
    "quantized_xq_sha256",
    "input_digest_sha256",
)

DEFAULT_CANARY_BYTES = 256
LEADING_CANARY_WORD = b"\xef\xbe\xad\xde"   # 0xDEADBEEF little-endian
TRAILING_CANARY_WORD = b"\xbe\xba\xfe\xca"  # 0xCAFEBABE little-endian
INTERIOR_POISON_F32 = b"\xef\xbe\xc0\x7f"   # 0x7FC0BEEF quiet NaN sentinel
INTERIOR_POISON_F64 = b"\xef\xbe\xad\xde\xef\xbe\xf8\x7f"  # quiet NaN f64 sentinel
INTERIOR_POISON_U16 = b"\x01\x7e"           # 0x7E01 NaN in f16/bf16
INTERIOR_POISON_BYTE_A = b"\xa5"
INTERIOR_POISON_BYTE_B = b"\x5a"

DTYPE_INFO: dict[str, tuple[int, str]] = {
    "f32": (4, "<f"),
    "f64": (8, "<d"),
    "f16": (2, "<e"),
    "bf16": (2, "<H"),
    "i32": (4, "<i"),
    "u32": (4, "<I"),
    "i16": (2, "<h"),
    "u16": (2, "<H"),
    "i8": (1, "<b"),
    "u8": (1, "<B"),
}
INT_DTYPES: frozenset[str] = frozenset({"i32", "u32", "i16", "u16", "i8", "u8"})
FLOAT_DTYPES: frozenset[str] = frozenset({"f32", "f64", "f16", "bf16"})

VariantExecFn = Callable[
    [dict[str, Any], dict[str, Any], dict[str, bytes], bytes, int, int],
    "tuple[bool, bytes, dict[str, bytes] | None, str]",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _repeat_pattern(word: bytes, nbytes: int) -> bytes:
    if nbytes <= 0:
        return b""
    reps = (nbytes + len(word) - 1) // len(word)
    return (word * reps)[:nbytes]


def make_leading_canary(canary_bytes: int = DEFAULT_CANARY_BYTES) -> bytes:
    return _repeat_pattern(LEADING_CANARY_WORD, canary_bytes)


def make_trailing_canary(canary_bytes: int = DEFAULT_CANARY_BYTES) -> bytes:
    return _repeat_pattern(TRAILING_CANARY_WORD, canary_bytes)


def make_interior_poison(output_bytes: int, dtype: str, *, alt: bool = False) -> bytes:
    if dtype == "f32":
        return _repeat_pattern(INTERIOR_POISON_F32, output_bytes)
    if dtype == "f64":
        return _repeat_pattern(INTERIOR_POISON_F64, output_bytes)
    if dtype in ("f16", "bf16"):
        return _repeat_pattern(INTERIOR_POISON_U16, output_bytes)
    return _repeat_pattern(INTERIOR_POISON_BYTE_B if alt else INTERIOR_POISON_BYTE_A, output_bytes)


def make_guarded_output_buffer(
    output_bytes: int,
    dtype: str,
    *,
    canary_bytes: int = DEFAULT_CANARY_BYTES,
    alt_poison: bool = False,
) -> bytes:
    """Construct [leading_canary | interior_poison | trailing_canary] output buffer."""
    return (
        make_leading_canary(canary_bytes)
        + make_interior_poison(output_bytes, dtype, alt=alt_poison)
        + make_trailing_canary(canary_bytes)
    )


def _decode_bf16_bits(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _encode_bf16_bits(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (u32 >> 16) & 0xFFFF


def unpack_elements(raw: bytes, dtype: str) -> list[float | int]:
    if dtype not in DTYPE_INFO:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {', '.join(sorted(DTYPE_INFO))}")
    esize, fmt = DTYPE_INFO[dtype]
    if len(raw) % esize != 0:
        raise ValueError(f"Buffer length {len(raw)} not divisible by element size {esize} for {dtype}")
    n = len(raw) // esize
    if dtype == "bf16":
        u16s = struct.unpack(f"<{n}H", raw)
        return [_decode_bf16_bits(v) for v in u16s]
    return list(struct.unpack(fmt[0] + f"{n}" + fmt[1], raw))


def pack_elements(values: Sequence[float | int], dtype: str) -> bytes:
    if dtype not in DTYPE_INFO:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    if dtype == "bf16":
        return struct.pack(f"<{len(values)}H", *(_encode_bf16_bits(float(v)) for v in values))
    _, fmt = DTYPE_INFO[dtype]
    return struct.pack(fmt[0] + f"{len(values)}" + fmt[1], *values)


def generate_deterministic_buffer(
    n_elements: int,
    dtype: str,
    *,
    seed: int,
    init: str = "rand",
) -> bytes:
    """Deterministically generate non-empty input tensor bytes for reproducible diff-testing."""
    if n_elements <= 0:
        raise ValueError(f"Buffer element count must be > 0, got {n_elements}")
    rng = random.Random(seed)
    if init == "zeros":
        esize, _ = DTYPE_INFO[dtype]
        return b"\x00" * (n_elements * esize)
    if dtype in FLOAT_DTYPES:
        vals = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(n_elements)]
        return pack_elements(vals, dtype)
    if dtype in ("i8", "i16", "i32"):
        lo, hi = (-64, 63) if dtype == "i8" else (-1000, 1000)
        vals = [rng.randint(lo, hi) for _ in range(n_elements)]
        return pack_elements(vals, dtype)
    hi_u = 250 if dtype == "u8" else 4096
    vals = [rng.randint(0, hi_u) for _ in range(n_elements)]
    return pack_elements(vals, dtype)


# --------------------------------------------------------------------------- Aligned + Vector-Residue Odd Tail + Deployment Shapes

_META_DIM_KEYS: frozenset[str] = frozenset({
    "batch", "batch_size", "bs", "heads", "num_heads", "n_heads", "kv_heads",
    "groups", "group_size", "rank", "world_size", "stride", "pad", "padding",
    "dilation", "device", "seed", "iters", "warmup",
})


def _int_dims(shape: dict[str, Any]) -> dict[str, int]:
    return {k: int(v) for k, v in shape.items() if isinstance(v, int) and not isinstance(v, bool) and int(v) > 0}


def _relevant_dims(shape: dict[str, Any]) -> dict[str, int]:
    """Return tensor/spatial integer dimensions, excluding metadata keys like `batch` when other dims exist."""
    all_dims = _int_dims(shape)
    non_meta = {k: v for k, v in all_dims.items() if k.lower() not in _META_DIM_KEYS}
    return non_meta if non_meta else all_dims


def is_warp_aligned_shape(shape: dict[str, Any]) -> bool:
    """True iff EVERY relevant integer dimension is a positive multiple of 32 (warp-aligned)."""
    dims = list(_relevant_dims(shape).values())
    if not dims:
        return False
    return all((d >= 32) and (d % 32 == 0) for d in dims)


def is_odd_tail_shape(shape: dict[str, Any]) -> bool:
    """True iff at least one relevant integer dimension has a non-zero vector residue (mod 4 != 0) AND mod 32 != 0."""
    dims = list(_relevant_dims(shape).values())
    if not dims:
        return False
    return any((d % 4 != 0) and (d % 32 != 0) for d in dims)


def _odd_value_for(val: int, residue: int) -> int:
    """Choose a compact positive integer with `(x % 4) == residue` (1, 2, or 3) and `(x % 32) != 0`."""
    res = residue if residue in (1, 2, 3) else 1
    if val <= 8:
        cand = res if res != val else (res + 4)
        return cand
    base = 36 + res  # 37, 38, 39 — all > 32, not div by 32, and exact mod 4 residue!
    if base == val:
        base += 4
    return base


def ensure_aligned_and_odd_cases(
    cases: Sequence[dict[str, Any]] | None,
    base_shape: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build test cases guaranteeing:
      1. The exact deployment/timed `base_shape` is tested (never silently collapsed)
      2. At least one real warp-aligned case (all relevant dims >= 32 and divisible by 32)
      3. Every missing mod-4 residue in {1, 2, 3} (with mod 32 != 0) is tested for EVERY relevant dimension
         individually (plus a combined multi-dim odd tail for multi-dim shapes like GEMM M/N/K)
      4. Metadata dims like `batch=1` never suppress vector-tail generation on spatial dims
      5. Never emits duplicate identical shapes under contradictory labels.
    """
    normalized: list[dict[str, Any]] = []
    seen_shapes: set[str] = set()

    def _classify(shape: dict[str, Any]) -> str:
        if is_odd_tail_shape(shape):
            return "odd_tail"
        if is_warp_aligned_shape(shape):
            return "aligned"
        return "unaligned"

    def _add(label: str, shape: dict[str, Any], force_kind: str | None = None) -> None:
        sig = _canonical_digest(shape)
        if sig in seen_shapes:
            return
        seen_shapes.add(sig)
        kind = force_kind or _classify(shape)
        normalized.append({"label": label, "kind": kind, "shape": dict(shape)})

    for idx, c in enumerate(cases or []):
        if "shape" in c and isinstance(c["shape"], dict):
            shp = dict(c["shape"])
            lbl = str(c.get("label") or f"case_{idx}")
        else:
            shp = dict(c)
            lbl = f"case_{idx}"
        _add(lbl, shp)

    ref_shape = dict(base_shape or (normalized[0]["shape"] if normalized else {"M": 64, "N": 128, "K": 64}))
    rel_dims = _relevant_dims(ref_shape)
    if not rel_dims:
        raise ValueError(f"base_shape must contain at least one positive integer dimension, got {ref_shape!r}")

    # 1. Always include the exact deployment/timed base_shape!
    _add("deployment", ref_shape)

    # 2. Guarantee a real warp-aligned case (all relevant dims >= 32 and % 32 == 0)
    if not any(is_warp_aligned_shape(c["shape"]) for c in normalized):
        aligned = dict(ref_shape)
        for k, v in rel_dims.items():
            aligned[k] = max(32, ((min(v, 256) + 31) // 32) * 32)
        _add("aligned", aligned, force_kind="aligned")

    # 3. Guarantee EVERY missing mod-4 residue {1, 2, 3} (and % 32 != 0) per relevant dimension!
    rel_keys = sorted(rel_dims.keys())
    # Hold non-target dims at warp-aligned compact sizes for per-dimension isolation (or ref_shape for 1D)
    base_for_iso = dict(ref_shape)
    if len(rel_keys) > 1:
        for k, v in rel_dims.items():
            base_for_iso[k] = max(32, ((min(v, 128) + 31) // 32) * 32)

    for k in rel_keys:
        covered_residues: set[int] = set()
        for c in normalized:
            val = c["shape"].get(k)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0 and (val % 32 != 0) and (val % 4 in (1, 2, 3)):
                # For multi-dim shapes, count isolated coverage OR combined coverage?
                # Require isolated per-dim coverage when len(rel_keys) > 1 so each dim's tail is tested cleanly!
                if len(rel_keys) == 1:
                    covered_residues.add(val % 4)
                else:
                    others_aligned = all(
                        isinstance(c["shape"].get(ok), int) and c["shape"][ok] > 0 and c["shape"][ok] % 32 == 0
                        for ok in rel_keys if ok != k
                    )
                    if others_aligned:
                        covered_residues.add(val % 4)
        for res in (1, 2, 3):
            if res not in covered_residues:
                odd_k = dict(base_for_iso)
                odd_k[k] = _odd_value_for(int(ref_shape[k]), res)
                _add(f"odd_tail_{k}_r{res}", odd_k, force_kind="odd_tail")

    # 4. For multi-dim shapes (e.g. GEMM M/N/K), also ensure a combined all-dims odd-tail case exists!
    if len(rel_keys) > 1:
        has_combined = any(
            all(
                isinstance(c["shape"].get(k), int) and c["shape"][k] > 0 and (c["shape"][k] % 4 != 0) and (c["shape"][k] % 32 != 0)
                for k in rel_keys
            )
            for c in normalized
        )
        if not has_combined:
            odd_all = dict(ref_shape)
            for idx, k in enumerate(rel_keys):
                odd_all[k] = _odd_value_for(int(ref_shape[k]), (idx % 3) + 1)
            _add("odd_tail_combined", odd_all, force_kind="odd_tail")

    return normalized


# --------------------------------------------------------------------------- Guarded Output & Strict Numerical Policy

def verify_guarded_output(
    guarded_buf: bytes,
    *,
    output_bytes: int,
    dtype: str,
    canary_bytes: int = DEFAULT_CANARY_BYTES,
) -> dict[str, Any]:
    """Verify leading canary, trailing canary, payload length, and extract output payload."""
    expected_len = canary_bytes + output_bytes + canary_bytes
    if len(guarded_buf) != expected_len:
        return {
            "ok": False,
            "error_code": "OUTPUT_SIZE_MISMATCH",
            "message": f"Expected guarded buffer of {expected_len} B, got {len(guarded_buf)} B",
            "leading_canary_ok": False,
            "trailing_canary_ok": False,
            "payload": b"",
        }
    lead_actual = guarded_buf[:canary_bytes]
    payload = guarded_buf[canary_bytes : canary_bytes + output_bytes]
    trail_actual = guarded_buf[canary_bytes + output_bytes :]

    lead_ok = lead_actual == make_leading_canary(canary_bytes)
    trail_ok = trail_actual == make_trailing_canary(canary_bytes)

    if not lead_ok:
        return {
            "ok": False,
            "error_code": "CANARY_CORRUPTION_LEADING",
            "message": "Leading output guard canary corrupted (buffer underflow write before output start).",
            "leading_canary_ok": False,
            "trailing_canary_ok": trail_ok,
            "payload": payload,
        }
    if not trail_ok:
        return {
            "ok": False,
            "error_code": "CANARY_CORRUPTION_TRAILING",
            "message": "Trailing output guard canary corrupted (buffer overflow write past output end).",
            "leading_canary_ok": lead_ok,
            "trailing_canary_ok": False,
            "payload": payload,
        }

    return {
        "ok": True,
        "error_code": "NONE",
        "message": "Both leading and trailing output guard canaries intact.",
        "leading_canary_ok": True,
        "trailing_canary_ok": True,
        "payload": payload,
    }


def _validate_tolerances(atol: float, rtol: float) -> tuple[float, float]:
    if isinstance(atol, bool) or isinstance(rtol, bool):
        raise ValueError("atol and rtol must be finite nonnegative numbers")
    a = float(atol)
    r = float(rtol)
    if not math.isfinite(a) or a < 0.0:
        raise ValueError(f"atol must be finite and >= 0, got {atol!r}")
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f"rtol must be finite and >= 0, got {rtol!r}")
    return a, r


def _validate_max_kl(max_kl: float) -> float:
    if isinstance(max_kl, bool):
        raise ValueError("max_kl must be a finite nonnegative number")
    val = float(max_kl)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"max_kl must be finite and >= 0, got {max_kl!r}")
    return val


def compare_outputs(
    base_payload: bytes,
    cand_payload: bytes,
    *,
    dtype: str,
    atol: float = 0.0,
    rtol: float = 0.0,
    parity_mode: str | None = None,
    max_kl: float = DEFAULT_MAX_KL,
    allow_nonfinite: bool = False,
    check_poison: bool = True,
    poison_mask_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Compare baseline and candidate output payloads for poison, NaN/Inf, KL/tolerance, and bitwise telemetry.

    Default `kl_tol` mode for floating-point outputs validates finite/non-poison outputs,
    forward softmax `kl_delta <= max_kl`, and dtype-appropriate tolerance while reporting
    `bitwise_match`, `max_abs_diff`, `max_rel_diff`, `kl_delta`, and `top1_match` as
    informative telemetry (never hard-rejecting on `BITWISE_MISMATCH`).
    Strict `bit_exact` mode enforces `atol=0, rtol=0` and rejects any bitwise delta.
    """
    eff_mode = normalize_parity_mode(parity_mode, dtype=dtype, allow_legacy_tolerance=True)
    eff_atol, eff_rtol = _validate_tolerances(atol, rtol)
    eff_max_kl = _validate_max_kl(max_kl)
    if eff_mode == "bit_exact":
        eff_atol, eff_rtol = 0.0, 0.0
    elif eff_mode == "kl_tol":
        eff_atol, eff_rtol = resolve_kl_tol_bounds(dtype, eff_atol, eff_rtol)
    if len(base_payload) == 0 or len(cand_payload) == 0:
        return {
            "ok": False,
            "error_code": "OUTPUT_SIZE_MISMATCH",
            "message": "Output payload must be non-empty (> 0 bytes).",
        }
    if len(base_payload) != len(cand_payload):
        return {
            "ok": False,
            "error_code": "OUTPUT_SIZE_MISMATCH",
            "message": f"Output payload byte length mismatch: base={len(base_payload)} vs cand={len(cand_payload)}",
        }
    esize, _ = DTYPE_INFO[dtype]
    n_elems = len(base_payload) // esize
    poison_bytes = make_interior_poison(len(base_payload), dtype, alt=False)

    poison_base_count = 0
    poison_cand_count = 0
    if check_poison:
        for i in range(n_elems):
            if poison_mask_indices is not None and i not in poison_mask_indices:
                continue
            off = i * esize
            p_slice = poison_bytes[off : off + esize]
            if base_payload[off : off + esize] == p_slice:
                poison_base_count += 1
            if cand_payload[off : off + esize] == p_slice:
                poison_cand_count += 1

    base_vals = unpack_elements(base_payload, dtype)
    cand_vals = unpack_elements(cand_payload, dtype)
    is_float = dtype in FLOAT_DTYPES

    nan_base = 0
    nan_cand = 0
    inf_base = 0
    inf_cand = 0
    nonfinite_mismatch = 0
    max_abs = 0.0
    max_rel = 0.0
    mismatches = 0
    first_mismatch: dict[str, Any] | None = None

    for idx, (bv, cv) in enumerate(zip(base_vals, cand_vals)):
        if is_float:
            bf, cf = float(bv), float(cv)
            b_nan, c_nan = math.isnan(bf), math.isnan(cf)
            b_inf, c_inf = math.isinf(bf), math.isinf(cf)
            if b_nan:
                nan_base += 1
            if c_nan:
                nan_cand += 1
            if b_inf:
                inf_base += 1
            if c_inf:
                inf_cand += 1
            if b_nan or c_nan or b_inf or c_inf:
                # Even with allow_nonfinite=True, mismatched nonfinite (e.g. finite 1.0 vs Inf, +Inf vs -Inf, NaN vs finite) MUST FAIL!
                same_nonfinite = (b_nan and c_nan) or (b_inf and c_inf and (bf > 0) == (cf > 0))
                if not (allow_nonfinite and same_nonfinite):
                    nonfinite_mismatch += 1
                    mismatches += 1
                    if first_mismatch is None:
                        first_mismatch = {"index": idx, "baseline": str(bf), "candidate": str(cf), "reason": "nonfinite"}
                continue
            abs_err = abs(cf - bf)
            rel_err = abs_err / max(abs(bf), 1e-12) if bf != 0.0 else (0.0 if cf == 0.0 else float("inf"))
            if abs_err > max_abs:
                max_abs = abs_err
            if math.isfinite(rel_err) and rel_err > max_rel:
                max_rel = rel_err
            tol = eff_atol + eff_rtol * abs(bf)
            if abs_err > tol:
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {
                        "index": idx,
                        "baseline": bf,
                        "candidate": cf,
                        "abs_err": abs_err,
                        "rel_err": rel_err if math.isfinite(rel_err) else "inf",
                    }
        else:
            diff = abs(int(cv) - int(bv))
            if diff > max_abs:
                max_abs = float(diff)
            rel_err = diff / max(abs(int(bv)), 1)
            if rel_err > max_rel:
                max_rel = rel_err
            if diff > eff_atol + eff_rtol * abs(int(bv)):
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {"index": idx, "baseline": int(bv), "candidate": int(cv), "abs_err": diff}

    bitwise_equal = base_payload == cand_payload
    if is_float and nan_base == 0 and nan_cand == 0 and inf_base == 0 and inf_cand == 0:
        kl_delta, top1_match = compute_softmax_kl_delta(base_vals, cand_vals)  # type: ignore[arg-type]
    elif not is_float:
        kl_delta = 0.0 if bitwise_equal else float("inf")
        b_idx = max(range(n_elems), key=lambda i: int(base_vals[i])) if n_elems > 0 else 0
        c_idx = max(range(n_elems), key=lambda i: int(cand_vals[i])) if n_elems > 0 else 0
        top1_match = b_idx == c_idx
    else:
        kl_delta = float("inf")
        top1_match = False

    error_code = "NONE"
    ok = True
    message = "Outputs match within tolerance."

    if poison_cand_count > 0 or poison_base_count > 0:
        ok = False
        error_code = "UNWRITTEN_OUTPUT_POISON"
        message = (
            f"Unwritten output poison sentinel survived execution "
            f"(baseline={poison_base_count}/{n_elems}, candidate={poison_cand_count}/{n_elems})."
        )
    elif nonfinite_mismatch > 0 or (not allow_nonfinite and (nan_base > 0 or nan_cand > 0 or inf_base > 0 or inf_cand > 0)):
        ok = False
        error_code = "NAN_OR_INF"
        message = (
            f"Non-finite values rejected: base(nan={nan_base}, inf={inf_base}), "
            f"cand(nan={nan_cand}, inf={inf_cand}), mismatched={nonfinite_mismatch}."
        )
    elif eff_mode == "bit_exact" and not bitwise_equal:
        ok = False
        error_code = "BITWISE_MISMATCH"
        message = f"Strict bitwise check (parity_mode=bit_exact) failed: max_abs={max_abs:g}, mismatches={mismatches}."
    elif eff_mode == "kl_tol" and is_float and math.isfinite(kl_delta) and kl_delta > eff_max_kl:
        ok = False
        error_code = "KL_TOLERANCE_EXCEEDED"
        message = (
            f"KL divergence {kl_delta:.6g} exceeded max_kl={eff_max_kl:g} "
            f"(max_abs={max_abs:g}, max_rel={max_rel:g}, top1_match={top1_match})."
        )
    elif mismatches > 0:
        ok = False
        error_code = "VALUE_OR_LAYOUT_MISMATCH"
        message = f"{mismatches}/{n_elems} elements exceeded tolerance (atol={eff_atol}, rtol={eff_rtol}); max_abs={max_abs:g}, max_rel={max_rel:g}."

    max_abs_out: float | str = round(max_abs, 10) if math.isfinite(max_abs) else "inf"
    max_rel_out: float | str = round(max_rel, 10) if math.isfinite(max_rel) else "inf"
    kl_out: float | str = round(kl_delta, 10) if math.isfinite(kl_delta) else "inf"

    return {
        "ok": ok,
        "parity_mode": eff_mode,
        "error_code": error_code,
        "message": message,
        "elements": n_elems,
        "output_bytes": len(base_payload),
        "dtype": dtype,
        "bitwise_equal": bitwise_equal,
        "bitwise_match": bitwise_equal,
        "baseline_output_sha256": _sha256_bytes(base_payload),
        "candidate_output_sha256": _sha256_bytes(cand_payload),
        "poison_untouched_baseline": poison_base_count,
        "poison_untouched_candidate": poison_cand_count,
        "nan_count_baseline": nan_base,
        "nan_count_candidate": nan_cand,
        "inf_count_baseline": inf_base,
        "inf_count_candidate": inf_cand,
        "max_abs_err": max_abs_out,
        "max_abs_diff": max_abs_out,
        "max_rel_err": max_rel_out,
        "max_rel_diff": max_rel_out,
        "kl_delta": kl_out,
        "max_kl": eff_max_kl if eff_mode == "kl_tol" else 0.0,
        "top1_match": top1_match,
        "mismatched_elements": mismatches,
        "first_mismatch": first_mismatch,
    }


# --------------------------------------------------------------------------- Subprocess Runner Adapter & Artifact Hashing

def _cmd_tokens(raw_cmd: Any) -> list[str]:
    if raw_cmd is None:
        return []
    if isinstance(raw_cmd, str):
        return shlex.split(raw_cmd)
    return [str(t) for t in raw_cmd]


_PURE_RUNTIME_PLACEHOLDERS: frozenset[str] = frozenset({
    "{variant}", "{kernel}", "{inputs_dir}", "{output_file}", "{canary_bytes}",
    "{output_bytes}", "{shape_json}", "{l2_flush_mib}", "{warmup}", "{slot}",
    "{iters}", "{rounds}", "{run_nonce}",
})
_RE_BRACED_TOKEN = re.compile(r"\{[A-Za-z0-9_]+\}")
_SCRIPT_SUFFIXES: tuple[str, ...] = (".py", ".sh", ".bash", ".pl", ".rb", ".so", ".cubin", ".ptx", ".bin", ".out", ".exe")


def _expand_static_token(tok: str, variant: dict[str, Any], shape: dict[str, Any]) -> str:
    subs: dict[str, str] = {
        "variant": str(variant.get("label") or ""),
        "binary": str(variant.get("binary") or variant.get("cubin") or variant.get("source") or ""),
        "kernel": str(variant.get("function_name") or variant.get("kernel") or ""),
    }
    for k, v in shape.items():
        subs[str(k)] = str(v)
    out = tok
    for k, v in subs.items():
        out = out.replace("{" + k + "}", v)
    return out


def _is_pure_runtime_placeholder(tok: str, shape: dict[str, Any]) -> bool:
    if tok in _PURE_RUNTIME_PLACEHOLDERS:
        return True
    if tok.startswith("{input_") and tok.endswith("}"):
        return True
    if tok.startswith("{") and tok.endswith("}"):
        inner = tok[1:-1]
        if inner in shape:
            return True
    return False


def require_strict_int(val: Any, field: str, *, min_val: int = 0) -> tuple[int | None, str | None]:
    """Validate that `val` is an exact JSON integer (rejecting None, bool, float/fractional, or str)."""
    if val is None or isinstance(val, bool) or not isinstance(val, int):
        return None, f"{field} must be an exact integer (got {val!r})"
    if val < min_val:
        return None, f"{field}={val} must be >= {min_val}"
    return val, None


_PLACEHOLDER_DEVICE_NAMES: frozenset[str] = frozenset({
    "unknown", "unknown-device", "n/a", "na", "none", "null", "nil", "nan",
    "tbd", "undefined", "placeholder", "-", "--", "?",
})


def validate_device_name(val: Any, field: str = "device") -> tuple[str | None, str | None]:
    """Validate an actual non-placeholder device name string without coercing non-strings (rejects 42, '42', 'N/A', etc.)."""
    if not isinstance(val, str):
        return None, f"{field} must be a non-empty device name string (got {val!r})"
    s = val.strip()
    if not s:
        return None, f"{field} must be a non-empty device name string"
    if s.lower() in _PLACEHOLDER_DEVICE_NAMES:
        return None, f"{field}={val!r} is a placeholder, not an actual device name"
    if not any(ch.isalpha() for ch in s):
        return None, f"{field}={val!r} must contain alphabetic characters (numeric/punctuation-only names rejected)"
    return s, None


def validate_cuda_uuid(val: Any, field: str = "device_uuid") -> tuple[str | None, str | None]:
    """Validate strict NVIDIA CUDA GPU/MIG UUID format (`GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`).

    Rejects non-strings (int/bool/None), placeholders (`N/A`, `unknown`), and malformed identifiers.
    """
    if not isinstance(val, str):
        return None, f"{field} must be a valid CUDA UUID string (got {val!r})"
    s = val.strip()
    if not _RE_CUDA_UUID.match(s):
        return None, f"{field}={val!r} is not a valid NVIDIA CUDA GPU/MIG UUID"
    return s, None


def reconcile_device_index(
    obj: dict[str, Any],
    *,
    keys: Sequence[str] = ("device_index", "index"),
    required: bool = False,
    prefix: str = "",
) -> tuple[int | None, str | None]:
    """Validate EVERY supplied device-index synonym key in `obj` and require exact integer agreement."""
    present_keys = [k for k in keys if k in obj]
    if not present_keys:
        if required:
            return None, f"{prefix}{keys[0]} missing (expected non-negative exact integer)"
        return None, None
    vals: list[tuple[str, int]] = []
    for k in present_keys:
        v, err = require_strict_int(obj[k], f"{prefix}{k}", min_val=0)
        if err is not None or v is None:
            return None, err
        vals.append((k, v))
    first_k, first_v = vals[0]
    for k, v in vals[1:]:
        if v != first_v:
            return None, f"conflicting device index synonyms: {prefix}{first_k}={first_v} vs {prefix}{k}={v}"
    return first_v, None


def reconcile_device_uuid(
    obj: dict[str, Any],
    *,
    keys: Sequence[str] = ("device_uuid", "uuid"),
    required: bool = False,
    prefix: str = "",
) -> tuple[str | None, str | None]:
    """Validate EVERY supplied CUDA UUID synonym key in `obj` and require exact agreement."""
    present_keys = [k for k in keys if k in obj]
    if not present_keys:
        if required:
            return None, f"{prefix}{keys[0]} missing (expected valid NVIDIA CUDA GPU/MIG UUID)"
        return None, None
    vals: list[tuple[str, str]] = []
    for k in present_keys:
        v, err = validate_cuda_uuid(obj[k], f"{prefix}{k}")
        if err is not None or v is None:
            return None, err
        vals.append((k, v))
    first_k, first_v = vals[0]
    for k, v in vals[1:]:
        if v != first_v:
            return None, f"conflicting device UUID synonyms: {prefix}{first_k}={first_v!r} vs {prefix}{k}={v!r}"
    return first_v, None


def resolve_argv0_executable(tok: str) -> Path:
    """Resolve command `argv[0]` with exact POSIX `execvp` semantics.

    - If `tok` contains a path separator (`/` or `os.sep`), resolve `Path(tok)` directly.
    - If `tok` is a bare command name (no separator), resolve ONLY via `PATH` (`shutil.which`),
      NEVER hashing a same-named local file in CWD outside `PATH`!
    """
    if not tok or not str(tok).strip():
        raise ValueError("empty executable token in command argv[0]")
    has_sep = (os.sep in tok) or (bool(os.altsep) and os.altsep in tok) or ("/" in tok)
    if has_sep:
        p = Path(tok)
        if not p.is_file():
            raise FileNotFoundError(f"Command executable not found on disk: {tok!r}")
        return p.resolve()
    w = shutil.which(tok)
    if not w or not Path(w).is_file():
        raise FileNotFoundError(f"Bare executable {tok!r} not found on PATH")
    return Path(w).resolve()


def _hash_invoked_files(
    cmd_tokens: Sequence[str],
    *,
    variant: dict[str, Any],
    shapes: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """Hash ALL literal AND shape/variant-expanded executable/script files in a command argv.

    Resolves `argv[0]` with exact POSIX `execvp` semantics (`resolve_argv0_executable`), rejects
    dynamic/unresolved executable paths (e.g. `adapter-{slot}.py`), and rejects missing expanded
    adapters/scripts so edits or deletions ALWAYS invalidate the diff receipt before timing.
    """
    hashed: list[dict[str, str]] = []
    seen: set[str] = set()
    shape_list = list(shapes) or [{}]

    for idx, tok in enumerate(cmd_tokens):
        if idx > 0 and tok.startswith("-"):
            continue
        has_braces = "{" in tok or "}" in tok
        if has_braces:
            # Skip non-executable pure parameter/I/O placeholders (e.g. `{N}`, `{output_file}`, `{slot}`, `{input_a}`)
            if idx > 0 and all(_is_pure_runtime_placeholder(tok, shp) for shp in shape_list):
                continue
            for shp in shape_list:
                expanded = _expand_static_token(tok, variant, shp)
                looks_like_exec_or_script = (
                    idx == 0
                    or "/" in expanded
                    or "\\" in expanded
                    or expanded.lower().endswith(_SCRIPT_SUFFIXES)
                    or Path(expanded).exists()
                )
                if "{" in expanded or "}" in expanded:
                    if looks_like_exec_or_script:
                        raise ValueError(
                            f"Dynamic/unresolved executable or script path not allowed in command: {tok!r} -> {expanded!r}"
                        )
                    continue
                if not looks_like_exec_or_script:
                    continue
                if idx == 0:
                    cand = resolve_argv0_executable(expanded)
                else:
                    p = Path(expanded)
                    if not p.is_file():
                        raise FileNotFoundError(
                            f"Expanded invoked script/file not found on disk: {tok!r} -> {expanded!r}"
                        )
                    cand = p.resolve()
                s = str(cand)
                if s not in seen:
                    seen.add(s)
                    hashed.append({"path": s, "sha256": _sha256_file(cand)})
            continue

        cand: Path | None = None
        if idx == 0:
            cand = resolve_argv0_executable(tok)
        else:
            p = Path(tok)
            if p.is_file():
                cand = p.resolve()
        if cand is not None:
            s = str(cand)
            if s not in seen:
                seen.add(s)
                hashed.append({"path": s, "sha256": _sha256_file(cand)})
    return hashed


def _rehash_variant_binary(variant: dict[str, Any]) -> tuple[str, str]:
    """Always rehash the real on-disk binary artifact; never trust a pinned `binary_sha256` to mask edits."""
    bpath = variant.get("binary") or variant.get("cubin") or variant.get("source")
    if not bpath:
        raise ValueError(f"variant {variant.get('label')!r} missing required on-disk 'binary' artifact path")
    p = Path(str(bpath))
    if not p.is_file():
        raise FileNotFoundError(f"variant {variant.get('label')!r} artifact not found on disk: {p}")
    actual_sha = _sha256_file(p)
    pinned = variant.get("binary_sha256")
    if pinned is not None and str(pinned).strip().lower() != actual_sha:
        raise ValueError(
            f"variant {variant.get('label')!r} pinned binary_sha256 ({pinned}) disagrees with on-disk file hash ({actual_sha})"
        )
    return str(p.resolve()), actual_sha


def build_canonical_spec_manifest(
    spec: dict[str, Any],
    *,
    device: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete canonical manifest over EVERY spec field that authorizes timing/caching."""
    variants = list(spec.get("variants") or [])
    if len(variants) < 2:
        raise ValueError("spec requires at least 2 variants (variants[0] is baseline)")
    labels = [str(v.get("label") or "").strip() for v in variants]
    if any(not lbl for lbl in labels) or len(set(labels)) != len(labels):
        raise ValueError("variant labels must be unique non-empty strings")

    dtype = str(spec.get("output_dtype") or spec.get("dtype") or "f32").lower()
    if dtype not in DTYPE_INFO:
        raise ValueError(f"Unsupported output dtype {dtype!r}")
    atol, rtol = _validate_tolerances(spec.get("atol", 0.0), spec.get("rtol", 0.0))
    allow_nonfinite = bool(spec.get("allow_nonfinite", False))
    # Default parity_mode is `kl_tol` for floating-point inference kernels and `bit_exact` for integer dtypes.
    parity_mode = normalize_parity_mode(spec.get("parity_mode"), dtype=dtype, allow_legacy_tolerance=True)
    raw_max_kl = spec.get("max_kl")
    if raw_max_kl is None and isinstance(spec.get("tolerance"), dict):
        raw_max_kl = spec["tolerance"].get("max_kl")
    max_kl = _validate_max_kl(DEFAULT_MAX_KL if raw_max_kl is None else raw_max_kl) if (parity_mode == "kl_tol" or raw_max_kl is not None) else None
    canary_bytes = int(spec.get("canary_bytes", DEFAULT_CANARY_BYTES))
    if canary_bytes < 32 or canary_bytes % 16 != 0:
        raise ValueError(f"canary_bytes must be >= 32 and 16-byte aligned, got {canary_bytes}")
    seed = int(spec.get("seed", 1337))

    dev = dict(device if device is not None else (spec.get("device") or {}))
    if not dev.get("sm_arch"):
        raise ValueError("spec must specify device.sm_arch")
    dev["sm_arch"] = normalize_arch(dev["sm_arch"])
    if "host_isa" in dev:
        dev["host_isa"] = normalize_host_isa(dev["host_isa"]) or ""
    if "name" in dev and dev["name"] is not None:
        if dev["name"] != "unknown-device":
            dname_ok, dname_err = validate_device_name(dev["name"], "device.name")
            if dname_err is not None or dname_ok is None:
                raise ValueError(dname_err)
            dev["name"] = dname_ok
    else:
        dev["name"] = "unknown-device"
    _, di_err = reconcile_device_index(dev, keys=("device_index", "index"), required=False, prefix="device.")
    if di_err is not None:
        raise ValueError(di_err)
    _, du_err = reconcile_device_uuid(dev, keys=("device_uuid", "uuid"), required=False, prefix="device.")
    if du_err is not None:
        raise ValueError(du_err)

    cases = ensure_aligned_and_odd_cases(spec.get("cases"), spec.get("base_shape"))
    base_shape = dict(spec.get("base_shape") or cases[0]["shape"])

    output_elements = spec.get("output_elements", "M*N")
    raw_inputs = spec.get("inputs")
    if raw_inputs is None:
        raise ValueError("spec must explicitly declare non-empty 'inputs' list (no silent shape guessing)")
    inputs_norm: list[dict[str, Any]] = []
    seen_in: set[str] = set()
    for ispec in raw_inputs:
        iname = str(ispec.get("name") or "").strip()
        if not iname or iname in seen_in:
            raise ValueError(f"invalid or duplicate input name: {iname!r}")
        seen_in.add(iname)
        idtype = str(ispec.get("dtype") or dtype).lower()
        if idtype not in DTYPE_INFO:
            raise ValueError(f"unsupported input dtype {idtype!r} for input {iname!r}")
        inputs_norm.append({
            "name": iname,
            "elements": ispec["elements"],
            "dtype": idtype,
            "init": str(ispec.get("init") or "rand"),
        })
    if not inputs_norm:
        raise ValueError("spec 'inputs' must be non-empty")

    # Validate positive element counts across ALL cases up front
    for c in cases:
        oe = _eval_element_expr(output_elements, c["shape"])
        if oe <= 0:
            raise ValueError(f"output_elements evaluated to {oe} <= 0 for case {c['label']!r}")
        for inp in inputs_norm:
            ie = _eval_element_expr(inp["elements"], c["shape"])
            if ie <= 0:
                raise ValueError(f"input {inp['name']!r} elements evaluated to {ie} <= 0 for case {c['label']!r}")

    case_shapes = [c["shape"] for c in cases]
    ordered_variants: list[dict[str, Any]] = []
    for role_idx, v in enumerate(variants):
        lbl = str(v["label"]).strip()
        bin_path, bin_sha = _rehash_variant_binary(v)
        diff_argv = _cmd_tokens(v.get("diff_cmd") or v.get("cmd"))
        bench_argv = _cmd_tokens(v.get("bench_cmd") or v.get("cmd"))
        ordered_variants.append({
            "role": "baseline" if role_idx == 0 else f"candidate_{role_idx}",
            "label": lbl,
            "function_name": str(v.get("function_name") or v.get("kernel") or ""),
            "binary_path": bin_path,
            "binary_sha256": bin_sha,
            "diff_cmd": diff_argv,
            "diff_runner_hashes": _hash_invoked_files(diff_argv, variant=v, shapes=case_shapes),
            "bench_cmd": bench_argv,
            "bench_runner_hashes": _hash_invoked_files(bench_argv, variant=v, shapes=[base_shape]),
            "toolchain": v.get("toolchain"),
        })

    base_output_elements = _eval_element_expr(output_elements, base_shape)
    tol_block: dict[str, Any] = {"atol": atol, "rtol": rtol, "allow_nonfinite": allow_nonfinite}
    if max_kl is not None:
        tol_block["max_kl"] = max_kl
    manifest = {
        "spec_id": str(spec.get("id") or "").strip() or "unnamed-spec",
        "device": dev,
        "toolchain": spec.get("toolchain"),
        "output_dtype": dtype,
        "output_elements": output_elements,
        "base_output_elements": base_output_elements,
        "parity_mode": parity_mode,
        "tolerance": tol_block,
        "canary_bytes": canary_bytes,
        "seed": seed,
        "base_shape": base_shape,
        "workload_digest": _canonical_digest({
            "base_shape": base_shape,
            "output_dtype": dtype,
            "output_elements": output_elements,
            "base_output_elements": base_output_elements,
            "inputs": inputs_norm,
        }),
        "inputs": inputs_norm,
        "cases": [{"label": c["label"], "kind": c["kind"], "shape": c["shape"]} for c in cases],
        "variants": ordered_variants,
    }
    return manifest


def _subprocess_variant_exec(
    variant: dict[str, Any],
    case_shape: dict[str, Any],
    inputs_map: dict[str, bytes],
    guarded_output: bytes,
    canary_bytes: int,
    output_bytes: int,
    *,
    expected_device: dict[str, Any] | None = None,
    expected_dtype: str | None = None,
    expected_output_elements: int | None = None,
    observed_devices: list[tuple[str, int, str]] | None = None,
    observed_bindings: list[tuple[str | None, str | None]] | None = None,
    observed_tensor_hashes_out: list[dict[str, str]] | None = None,
) -> tuple[bool, bytes, dict[str, bytes] | None, str]:
    """Execute an external diff-runner command, requiring affirmative JSON metadata, exact identity/counts, and ALL input post-images."""
    cmd_tmpl = variant.get("diff_cmd") or variant.get("cmd")
    if not cmd_tmpl:
        return False, b"", None, f"variant {variant.get('label')!r} missing 'diff_cmd' or 'cmd'"
    tokens = _cmd_tokens(cmd_tmpl)

    with tempfile.TemporaryDirectory(prefix="cuda_xray_diff_") as tmpdir:
        tmp = Path(tmpdir)
        in_paths: dict[str, Path] = {}
        for name, data in inputs_map.items():
            p = tmp / f"in_{name}.bin"
            p.write_bytes(data)
            in_paths[name] = p
        out_path = tmp / "out_guarded.bin"
        out_path.write_bytes(guarded_output)

        subs = {
            "variant": str(variant.get("label", "")),
            "binary": str(variant.get("binary") or variant.get("cubin") or variant.get("source") or ""),
            "kernel": str(variant.get("function_name") or variant.get("kernel") or ""),
            "inputs_dir": str(tmp),
            "output_file": str(out_path),
            "canary_bytes": str(canary_bytes),
            "output_bytes": str(output_bytes),
            "shape_json": json.dumps(case_shape, sort_keys=True, separators=(",", ":")),
        }
        for k, v in case_shape.items():
            subs[str(k)] = str(v)
        for k, p in in_paths.items():
            subs[f"input_{k}"] = str(p)

        cmd = []
        for tok in tokens:
            r = tok
            for k, v in subs.items():
                r = r.replace("{" + k + "}", v)
            cmd.append(r)

        # Execute the EXACT canonical resolved argv[0] that was hashed in canonical_manifest!
        try:
            cmd[0] = str(resolve_argv0_executable(cmd[0]))
        except (ValueError, FileNotFoundError) as exc:
            return False, b"", None, str(exc)

        child_env = os.environ.copy()
        child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False, env=child_env)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, b"", None, str(exc)
        if proc.returncode != 0:
            return False, b"", None, (proc.stderr or proc.stdout).strip()[:300] or f"runner rc={proc.returncode}"

        # REQUIRE affirmative JSON verification metadata from subprocess diff runners (reject silent runners!)
        obj: dict[str, Any] | None = None
        for ln in reversed((proc.stdout or "").splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, dict):
                        obj = parsed
                        break
                except ValueError:
                    continue
        if obj is None:
            return False, b"", None, "diff runner produced no JSON verification receipt on stdout (silent runner refused)"

        if obj.get("ok") is not True:
            return False, b"", None, f"diff runner did not affirmatively report ok=true: {obj.get('error') or obj}"
        if str(obj.get("mode") or "").strip().lower() != "diff":
            return False, b"", None, f"diff runner missing or mismatched mode (expected 'diff', got {obj.get('mode')!r})"

        rep_var = obj.get("variant")
        expected_lbl = str(variant.get("label", ""))
        if rep_var is None or str(rep_var) != expected_lbl:
            return False, b"", None, f"diff runner reported missing/mismatched variant {rep_var!r} (expected {expected_lbl!r})"

        if obj.get("inputs_immutable") is not True:
            return False, b"", None, f"diff runner did not affirmatively confirm inputs_immutable=true (got {obj.get('inputs_immutable')!r})"

        if expected_device:
            exp_sm = expected_device.get("sm_arch")
            if exp_sm:
                got_sm = obj.get("sm_arch")
                if not got_sm:
                    return False, b"", None, f"diff runner omitted required sm_arch (expected {exp_sm!r})"
                try:
                    norm_exp = normalize_arch(str(exp_sm))
                    norm_got = normalize_arch(str(got_sm))
                except ValueError as exc:
                    return False, b"", None, f"diff runner reported invalid sm_arch {got_sm!r}: {exc}"
                if base_arch(norm_got) != base_arch(norm_exp):
                    return False, b"", None, f"diff runner sm_arch mismatch: got {norm_got!r}, expected {norm_exp!r}"
                if norm_got.endswith("a") and norm_exp.endswith("a") and norm_got != norm_exp:
                    return False, b"", None, f"diff runner sm_arch mismatch: got {norm_got!r}, expected {norm_exp!r}"

            got_dev, dev_err = validate_device_name(obj.get("device"), "device")
            if dev_err is not None or got_dev is None:
                return False, b"", None, f"diff runner invalid/missing {dev_err}"
            if "device_index" not in obj:
                return False, b"", None, "diff runner missing required 'device_index'"
            got_dev_idx, idx_err = reconcile_device_index(obj, keys=("device_index", "index"), required=True)
            if idx_err is not None or got_dev_idx is None:
                return False, b"", None, f"diff runner invalid/missing device_index: {idx_err}"
            if "device_uuid" not in obj:
                return False, b"", None, "diff runner missing required 'device_uuid'"
            got_dev_uuid, uuid_err = reconcile_device_uuid(obj, keys=("device_uuid", "uuid"), required=True)
            if uuid_err is not None or got_dev_uuid is None:
                return False, b"", None, f"diff runner invalid/missing device_uuid: {uuid_err}"

            exp_dev = str(expected_device.get("name") or "").strip()
            if exp_dev and exp_dev != "unknown-device" and got_dev != exp_dev:
                return False, b"", None, f"diff runner device mismatch: got {got_dev!r}, expected {exp_dev!r}"
            exp_idx, exp_idx_err = reconcile_device_index(
                expected_device, keys=("device_index", "index"), required=False, prefix="spec.device."
            )
            if exp_idx_err is not None:
                return False, b"", None, f"diff spec invalid {exp_idx_err}"
            if exp_idx is not None and got_dev_idx != exp_idx:
                return False, b"", None, f"diff runner device_index mismatch: got {got_dev_idx!r}, expected {exp_idx!r}"
            exp_uuid, exp_uuid_err = reconcile_device_uuid(
                expected_device, keys=("device_uuid", "uuid"), required=False, prefix="spec.device."
            )
            if exp_uuid_err is not None:
                return False, b"", None, f"diff spec invalid {exp_uuid_err}"
            if exp_uuid is not None and got_dev_uuid != exp_uuid:
                return False, b"", None, f"diff runner device_uuid mismatch: got {got_dev_uuid!r}, expected {exp_uuid!r}"

            if observed_bindings is not None:
                host = normalize_host_isa(obj.get("host_isa", platform.machine()))
                chip = obj.get("chip", expected_device.get("chip"))
                observed_bindings.append((host, chip))
            dev_sig = (got_dev, got_dev_idx, got_dev_uuid)
            if observed_devices is not None:
                if observed_devices and observed_devices[0] != dev_sig:
                    return False, b"", None, (
                        f"diff runner reported inconsistent device identity {dev_sig!r} vs earlier {observed_devices[0]!r}"
                    )
                observed_devices.append(dev_sig)

        if expected_dtype:
            got_dtype = str(obj.get("dtype") or "").strip().lower()
            if not got_dtype or got_dtype != expected_dtype.lower():
                return False, b"", None, f"diff runner dtype mismatch: got {got_dtype!r}, expected {expected_dtype!r}"

        if expected_output_elements is not None:
            present_counts = [
                (ck, obj[ck])
                for ck in ("output_elements", "elements", "n")
                if ck in obj and obj[ck] is not None
            ]
            if not present_counts:
                return False, b"", None, f"diff runner omitted required element count (expected {expected_output_elements})"
            for ck, cv in present_counts:
                got_c, c_err = require_strict_int(cv, ck, min_val=1)
                if c_err is not None or got_c is None:
                    return False, b"", None, f"diff runner invalid {c_err}"
                if got_c != int(expected_output_elements):
                    return False, b"", None, f"diff runner {ck} mismatch: got {got_c}, expected {expected_output_elements}"

        if "output_bytes" in obj and obj["output_bytes"] is not None:
            got_ob, ob_err = require_strict_int(obj["output_bytes"], "output_bytes", min_val=1)
            if ob_err is not None or got_ob != int(output_bytes):
                return False, b"", None, f"diff runner output_bytes mismatch: got {obj['output_bytes']!r}, expected {output_bytes}"
        if "canary_bytes" in obj and obj["canary_bytes"] is not None:
            got_cb, cb_err = require_strict_int(obj["canary_bytes"], "canary_bytes", min_val=0)
            if cb_err is not None or got_cb != int(canary_bytes):
                return False, b"", None, f"diff runner canary_bytes mismatch: got {obj['canary_bytes']!r}, expected {canary_bytes}"

        # Capture optional verified runner binary_sha256 & tensor byte hashes (weights, prequant_x, quantized_xq, raw inputs)
        if "binary_sha256" in obj and obj["binary_sha256"] is not None:
            got_bsha = str(obj["binary_sha256"]).strip().lower()
            if not _SHA256_HEX_RE.fullmatch(got_bsha):
                return False, b"", None, f"diff runner invalid binary_sha256={obj['binary_sha256']!r}"
            vbin = str(variant.get("binary") or "").strip()
            if vbin and Path(vbin).is_file():
                exp_bsha = _sha256_file(vbin)
                if got_bsha != exp_bsha:
                    return False, b"", None, f"diff runner binary_sha256={got_bsha!r} conflicts with on-disk {exp_bsha!r}"
        th_rec: dict[str, str] = {}
        for tk in TENSOR_HASH_KEYS:
            if tk in obj and obj[tk] is not None:
                tv = str(obj[tk]).strip().lower()
                if not _SHA256_HEX_RE.fullmatch(tv):
                    return False, b"", None, f"diff runner invalid {tk}={obj[tk]!r} (expected 64-hex sha256)"
                th_rec[tk] = tv
        if observed_tensor_hashes_out is not None:
            observed_tensor_hashes_out.append(th_rec)

        if not out_path.is_file():
            return False, b"", None, "runner deleted or failed to write output_file"
        out_after = out_path.read_bytes()

        # Require EVERY read-only input file to still exist after execution!
        in_after: dict[str, bytes] = {}
        for k, p in in_paths.items():
            if not p.is_file():
                return False, out_after, None, f"read-only input file {k!r} missing/deleted after runner execution"
            in_after[k] = p.read_bytes()
        return True, out_after, in_after, ""


def _eval_element_expr(expr: str | int, shape: dict[str, Any]) -> int:
    if isinstance(expr, int) and not isinstance(expr, bool):
        return expr
    s = str(expr).strip()
    if s.isdigit():
        return int(s)
    env = {k: int(v) for k, v in shape.items() if isinstance(v, int) and not isinstance(v, bool)}
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid element expression: {expr!r}") from exc

    def _eval_node(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Unknown shape dimension {node.id!r} in expression {expr!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval_node(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise ValueError(f"Division by zero in expression {expr!r}")
                return left // right
        raise ValueError(f"Unsafe or unsupported syntax in element expression: {expr!r}")

    return _eval_node(tree)


# --------------------------------------------------------------------------- Main Differential Test Engine

@functools.lru_cache(maxsize=64)
def _expected_case_input_hashes(
    shape_json: str,
    inputs_json: str,
    seed_base: int,
    c_idx: int,
) -> dict[str, str]:
    """Deterministically re-derive exact manifest input SHA-256 hashes for case `c_idx`."""
    shape = json.loads(shape_json)
    input_specs = json.loads(inputs_json)
    out: dict[str, str] = {}
    for i_idx, ispec in enumerate(input_specs):
        iname = str(ispec["name"])
        idtype = str(ispec["dtype"])
        ielems = _eval_element_expr(ispec["elements"], shape)
        buf = generate_deterministic_buffer(
            ielems,
            idtype,
            seed=int(seed_base) + int(c_idx) * 97 + i_idx * 13,
            init=str(ispec["init"]),
        )
        out[iname] = _sha256_bytes(buf)
    return out


_GENERIC_INTERPRETER_BASENAMES: frozenset[str] = frozenset({
    "python",
    "python3",
    "sh",
    "bash",
    "dash",
    "zsh",
    "env",
})

_HOST_ADAPTER_IGNORED_DEVICE_CODES: frozenset[str] = frozenset({
    "NO_CUDA_IMAGE",
    "CUOBJDUMP_UNAVAILABLE",
    "IMAGE_INVENTORY_INCOMPLETE",
})


def _is_generic_interpreter(path: Path) -> bool:
    name = path.name.lower()
    if name in _GENERIC_INTERPRETER_BASENAMES:
        return True
    return bool(re.match(r"^python3(?:\.\d+)*$", name))


def _resolve_expanded_argv0_paths(
    cmd_spec: Any,
    variant: dict[str, Any],
    case_shapes: Sequence[dict[str, Any]],
) -> tuple[list[tuple[str, Path | None]], list[str]]:
    """Expand argv[0] across all shapes using the exact same rules as hashing & execution.

    Uses ``resolve_argv0_executable`` (POSIX PATH lookup for bare names; never silently
    substituting CWD files when no path separator is present).
    """
    tokens = _cmd_tokens(cmd_spec)
    if not tokens:
        return [], []
    raw0 = tokens[0]
    shapes = list(case_shapes) or [{}]
    resolved_list: list[tuple[str, Path | None]] = []
    seen: set[str] = set()
    resolve_errors: list[str] = []
    for shp in shapes:
        expanded = _expand_static_token(raw0, variant, shp) if ("{" in raw0 or "}" in raw0) else raw0
        if "{" in expanded or "}" in expanded:
            resolve_errors.append(f"unresolved executable placeholder in command: {raw0!r} -> {expanded!r}")
            continue
        if expanded in seen:
            continue
        seen.add(expanded)
        try:
            exe = resolve_argv0_executable(expanded)
            resolved_list.append((expanded, exe))
        except (ValueError, FileNotFoundError):
            resolved_list.append((expanded, None))
    return resolved_list, resolve_errors


def _check_artifact_portability_errors(
    path: Path,
    *,
    sm_arch: str,
    target_host_isa: str | None,
    function_name: str,
    is_device_artifact: bool,
    fallback_ptx_path: Path | None = None,
    fallback_cu_path: Path | None = None,
    cuobjdump_path: Path | str | None = None,
    metadata_sources_out: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return list of ``(out_code, message)`` for all ERROR-severity compatibility findings.

    - Never blocks on WARN-only findings (e.g., CUBIN_MINOR_MISMATCH_RECOMPILE warning when
      another compatible PTX/cubin image covers the requested symbol).
    - Enforces explicit ``entry=function_name`` on device artifacts so missing device entries
      fail closed with ``ENTRY_NOT_FOUND`` before launching any runner.
    - Distinguishes uninspectable CUDA device artifacts from plain host adapters without device code.
    """
    eff_entry = (function_name or None) if is_device_artifact else None

    port_kwargs: dict[str, Any] = {
        "input_path": path,
        "entry": eff_entry,
        "target_arch": sm_arch,
        "target_host_isa": target_host_isa,
    }
    if fallback_ptx_path is not None:
        port_kwargs["fallback_ptx_path"] = fallback_ptx_path
    if fallback_cu_path is not None:
        port_kwargs["fallback_cu_path"] = fallback_cu_path
    if cuobjdump_path is not None:
        port_kwargs["cuobjdump_path"] = cuobjdump_path

    port = check_arch_portability(**port_kwargs)
    if metadata_sources_out is not None and port.get("metadata_source"):
        metadata_sources_out.append(str(port["metadata_source"]))
    blocking: list[tuple[str, str]] = []
    for fnd in port.get("findings") or []:
        if str(fnd.get("severity") or "").upper() != "ERROR":
            continue
        fcode = str(fnd.get("code") or "")
        if not is_device_artifact and fcode in _HOST_ADAPTER_IGNORED_DEVICE_CODES:
            continue
        out_code = "HOST_ISA_MISMATCH" if fcode == "HOST_ISA_MISMATCH" else "ARCH_COMPAT_BLOCKED"
        blocking.append((out_code, f"({fcode}): {fnd.get('message')}"))
    return blocking


def _validate_toolchain_sm_arch(
    tc_obj: Any,
    sm_arch: str,
    *,
    label: str,
    add_fn: Callable[[str, str], None],
) -> None:
    if not isinstance(tc_obj, dict):
        return
    raw_tc_arch = tc_obj.get("sm_arch")
    if not raw_tc_arch:
        return
    try:
        tc_arch = normalize_arch(str(raw_tc_arch))
    except ValueError as exc:
        add_fn("ARCH_COMPAT_BLOCKED", f"{label} has invalid toolchain.sm_arch {raw_tc_arch!r}: {exc}")
        return
    reason = _arch_image_incompatible({"kind": "cubin", "target": tc_arch}, sm_arch)
    if reason is not None:
        add_fn(
            "ARCH_COMPAT_BLOCKED",
            f"{label} toolchain.sm_arch ({tc_arch}) is incompatible with device.sm_arch ({sm_arch}): {reason}",
        )


def _pre_exec_validate_diff_test(
    variants: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    exec_fn: VariantExecFn | None,
    expected_host_isa: str | None,
    expected_chip: str | None,
    cuobjdump_path: Path | str | None = None,
    metadata_sources_out: list[str] | None = None,
) -> tuple[list[str], str]:
    """Validate host ISA, chip/arch/toolchain bindings, commands, and local ELF/CUDA artifacts BEFORE any subprocess runs.

    Returns ``(errors, primary_bug_category)``. Empty ``errors`` means pre-exec checks passed.
    """
    errors: list[str] = []
    primary_code = "NONE"

    def _add(code: str, msg: str) -> None:
        nonlocal primary_code
        entry = msg if msg.startswith(f"{code}:") else f"{code}: {msg}"
        if entry not in errors:
            errors.append(entry)
        if primary_code == "NONE":
            primary_code = code

    dev = manifest["device"]
    sm_arch = str(dev["sm_arch"])
    host_platform = normalize_host_isa(platform.machine())

    if "arch" in dev and dev["arch"] != sm_arch:
        _add("CHIP_MISMATCH", f"conflicting device.arch ({dev['arch']}) and device.sm_arch ({sm_arch})")

    # Validate explicit top-level toolchain.sm_arch against device.sm_arch
    _validate_toolchain_sm_arch(manifest.get("toolchain"), sm_arch, label="spec", add_fn=_add)

    # Validate explicit/declared host ISA and chip bindings before launching any binary
    dev_host = dev.get("host_isa")
    dev_chip = dev.get("chip")
    norm_exp_host = normalize_host_isa(expected_host_isa) if expected_host_isa is not None else None
    if dev_host is not None or dev_chip is not None:
        for issue in binding_errors(
            host_platform,
            dev_chip,
            sm_arch,
            expected_host_isa=dev_host,
            expected_chip=dev_chip,
        ):
            code = issue.split(":", 1)[0].strip() or "BINDING_MISMATCH"
            _add(code, issue)

    if norm_exp_host is not None:
        for issue in binding_errors(
            host_platform,
            dev_chip,
            sm_arch,
            expected_host_isa=norm_exp_host,
            expected_chip=None,
        ):
            code = issue.split(":", 1)[0].strip() or "HOST_ISA_MISMATCH"
            _add(code, issue)
        if dev_host is not None and dev_host != norm_exp_host:
            _add("HOST_ISA_MISMATCH", f"expected_host_isa {norm_exp_host} conflicts with device.host_isa {dev_host}")

    if expected_chip is not None:
        if dev_chip is not None:
            for issue in binding_errors(
                host_platform,
                dev_chip,
                sm_arch,
                expected_host_isa=None,
                expected_chip=expected_chip,
            ):
                code = issue.split(":", 1)[0].strip() or "CHIP_MISMATCH"
                _add(code, issue)
        else:
            try:
                exp_prof = resolve_chip_profile(expected_chip)
                exp_arch = normalize_arch(exp_prof.arch)
                if exp_arch != sm_arch and base_arch(exp_arch) != base_arch(sm_arch):
                    _add("CHIP_MISMATCH", f"expected_chip {expected_chip} ({exp_arch}) does not match {sm_arch}")
            except ValueError as exc:
                _add("CHIP_MISMATCH", str(exc))

    target_host_isa = norm_exp_host or dev_host or host_platform
    case_shapes = [c["shape"] for c in manifest["cases"]]
    manifest_variants = list(manifest["variants"])

    # Inspect EVERY canonical resolved artifact and EVERY expanded executable for baseline & candidate
    checked_paths: set[tuple[str, str, bool]] = set()
    for v, mv in zip(variants, manifest_variants):
        vlabel = str(mv.get("label") or v.get("label") or mv.get("role") or "variant")
        fn_name = str(mv.get("function_name") or "")
        # Validate per-variant explicit toolchain.sm_arch binding
        _validate_toolchain_sm_arch(mv.get("toolchain"), sm_arch, label=f"variant {vlabel!r}", add_fn=_add)

        # Canonical resolved artifact path covers binary / binary_path / cubin / ptx / source aliases uniformly
        bin_path = Path(str(mv["binary_path"])).resolve() if mv.get("binary_path") else None
        # Optional PTX / CU fallback paths for hosts without `cuobjdump`
        variant_fallback_ptx: Path | None = None
        variant_fallback_cu: Path | None = None
        raw_ptx = v.get("ptx")
        if raw_ptx:
            p_cand = Path(str(raw_ptx)).resolve()
            if p_cand.is_file():
                variant_fallback_ptx = p_cand
        raw_src = v.get("source")
        if raw_src:
            s_cand = Path(str(raw_src)).resolve()
            if s_cand.is_file():
                if s_cand.suffix.lower() == ".ptx" and variant_fallback_ptx is None:
                    variant_fallback_ptx = s_cand
                elif s_cand.suffix.lower() == ".cu":
                    variant_fallback_cu = s_cand
        # Track declared separate device artifacts so external cubin/PTX runners don't require linking fn_name into diff_cmd[0]
        separate_device_paths: set[str] = set()
        for kind_key in ("binary", "cubin", "ptx", "source"):
            raw_art = v.get(kind_key)
            if not raw_art:
                continue
            ap_cand = Path(str(raw_art)).resolve()
            if ap_cand.is_file():
                ap_suf = ap_cand.suffix.lower()
                ap_elf = inspect_host_elf(ap_cand)
                if (
                    kind_key in ("cubin", "ptx")
                    or ap_suf in (".ptx", ".cubin", ".fatbin")
                    or is_fatbin_magic(ap_cand)
                    or (ap_elf["is_elf"] and ap_elf["ok"] and (ap_elf["e_machine"] == 190 or elf_has_cuda_device_sections(ap_cand)))
                ):
                    separate_device_paths.add(str(ap_cand))
        if bin_path is not None and bin_path.is_file():
            bp_suf = bin_path.suffix.lower()
            bp_elf = inspect_host_elf(bin_path)
            if (
                bp_suf in (".ptx", ".cubin", ".fatbin")
                or is_fatbin_magic(bin_path)
                or (bp_elf["is_elf"] and bp_elf["ok"] and (bp_elf["e_machine"] == 190 or elf_has_cuda_device_sections(bin_path)))
            ):
                separate_device_paths.add(str(bin_path))
        cmd_raw = v.get("diff_cmd") if v.get("diff_cmd") is not None else v.get("cmd")

        if exec_fn is None:
            if not cmd_raw:
                _add("MISSING_DIFF_CMD", f"variant {vlabel!r} missing required 'diff_cmd' or 'cmd'")
            else:
                v_for_expand = dict(v)
                if bin_path is not None and not v_for_expand.get("binary"):
                    v_for_expand["binary"] = str(bin_path)
                resolved_exes, expand_errs = _resolve_expanded_argv0_paths(cmd_raw, v_for_expand, case_shapes)
                for e_msg in expand_errs:
                    _add("BINARY_NOT_FOUND", f"variant {vlabel!r}: {e_msg}")
                if not resolved_exes and not expand_errs:
                    _add("MISSING_DIFF_CMD", f"variant {vlabel!r} command argv is empty")
                for argv0, exe_path in resolved_exes:
                    if exe_path is None or not exe_path.is_file():
                        _add("BINARY_NOT_FOUND", f"variant {vlabel!r} executable not found: {argv0!r}")
                        continue
                    exe_resolved = exe_path.resolve()
                    exe_ok = True
                    if not os.access(exe_resolved, os.X_OK):
                        _add("BINARY_NOT_EXECUTABLE", f"variant {vlabel!r} executable lacks execute permission: {exe_resolved}")
                        exe_ok = False
                    key = (vlabel, str(exe_resolved), True)
                    if key not in checked_paths:
                        checked_paths.add(key)
                        elf = inspect_host_elf(exe_resolved)
                        if elf["is_elf"]:
                            if not elf["ok"]:
                                _add("HOST_ELF_UNVERIFIED", f"variant {vlabel!r} executable has invalid ELF header: {exe_resolved}")
                                exe_ok = False
                            elif elf["e_machine"] == 190:
                                _add("HOST_ISA_MISMATCH", f"variant {vlabel!r} executable is a raw CUDA cubin, not a host executable: {exe_resolved}")
                                exe_ok = False
                            else:
                                exe_isa = normalize_host_isa(elf.get("host_isa"))
                                if host_platform and exe_isa != host_platform:
                                    _add(
                                        "HOST_ISA_MISMATCH",
                                        f"variant {vlabel!r} executable ISA {exe_isa} does not match host {host_platform}: {exe_resolved}",
                                    )
                                    exe_ok = False
                                elif target_host_isa and exe_isa != target_host_isa:
                                    _add(
                                        "HOST_ISA_MISMATCH",
                                        f"variant {vlabel!r} executable ISA {exe_isa} does not match target {target_host_isa}: {exe_resolved}",
                                    )
                                    exe_ok = False
                                if exe_ok and not _is_generic_interpreter(exe_resolved):
                                    exe_has_cuda = elf_has_cuda_device_sections(exe_resolved)
                                    has_other_device_art = any(p != str(exe_resolved) for p in separate_device_paths)
                                    exe_fn_name = "" if has_other_device_art else fn_name
                                    for out_code, msg in _check_artifact_portability_errors(
                                        exe_resolved,
                                        sm_arch=sm_arch,
                                        target_host_isa=target_host_isa,
                                        function_name=exe_fn_name,
                                        is_device_artifact=exe_has_cuda,
                                        fallback_ptx_path=variant_fallback_ptx,
                                        fallback_cu_path=variant_fallback_cu,
                                        cuobjdump_path=cuobjdump_path,
                                        metadata_sources_out=metadata_sources_out,
                                    ):
                                        _add(out_code, f"variant {vlabel!r} {msg}")

            # Also inspect any other ELF runner files hashed in manifest diff_runner_hashes
            for rh in mv.get("diff_runner_hashes") or []:
                rp = Path(str(rh.get("path") or "")).resolve()
                if not rp.is_file() or _is_generic_interpreter(rp):
                    continue
                key = (vlabel, str(rp), True)
                if key in checked_paths:
                    continue
                checked_paths.add(key)
                elf = inspect_host_elf(rp)
                if not elf["is_elf"]:
                    continue
                if not elf["ok"]:
                    _add("HOST_ELF_UNVERIFIED", f"variant {vlabel!r} runner artifact has invalid ELF header: {rp}")
                    continue
                is_raw_cubin = elf["e_machine"] == 190
                is_dev_art = is_raw_cubin or elf_has_cuda_device_sections(rp)
                if not is_raw_cubin:
                    rp_isa = normalize_host_isa(elf.get("host_isa"))
                    if host_platform and rp_isa != host_platform:
                        _add("HOST_ISA_MISMATCH", f"variant {vlabel!r} runner ELF ISA {rp_isa} does not match host {host_platform}: {rp}")
                        continue
                    if target_host_isa and rp_isa != target_host_isa:
                        _add("HOST_ISA_MISMATCH", f"variant {vlabel!r} runner ELF ISA {rp_isa} does not match target {target_host_isa}: {rp}")
                        continue
                has_other_device_art = any(p != str(rp) for p in separate_device_paths)
                rp_fn_name = "" if (not is_raw_cubin and has_other_device_art) else fn_name
                for out_code, msg in _check_artifact_portability_errors(
                    rp,
                    sm_arch=sm_arch,
                    target_host_isa=(None if is_raw_cubin else target_host_isa),
                    function_name=rp_fn_name,
                    is_device_artifact=is_dev_art,
                    fallback_ptx_path=variant_fallback_ptx,
                    fallback_cu_path=variant_fallback_cu,
                    cuobjdump_path=cuobjdump_path,
                    metadata_sources_out=metadata_sources_out,
                ):
                    _add(out_code, f"variant {vlabel!r} {msg}")

        # Inspect ALL declared variant binary/cubin/source artifacts, merging requirements by resolved path
        # so a generic `binary` field NEVER erases a stricter `cubin` declaration for the same path.
        merged_artifacts: dict[str, tuple[Path, set[str]]] = {}
        for kind_key in ("binary", "cubin", "ptx", "source"):
            raw_art = v.get(kind_key)
            if not raw_art:
                continue
            ap = Path(str(raw_art)).resolve()
            if not ap.is_file():
                _add("BINARY_NOT_FOUND", f"variant {vlabel!r} declared {kind_key!r} artifact not found on disk: {ap}")
                continue
            s_ap = str(ap)
            if s_ap not in merged_artifacts:
                merged_artifacts[s_ap] = (ap, {kind_key})
            else:
                merged_artifacts[s_ap][1].add(kind_key)
        if bin_path is not None and bin_path.is_file():
            s_bp = str(bin_path)
            if s_bp not in merged_artifacts:
                merged_artifacts[s_bp] = (bin_path, {"binary"})
            else:
                merged_artifacts[s_bp][1].add("binary")

        for s_ap, (art_path, declared_kinds) in merged_artifacts.items():
            explicit_cubin = "cubin" in declared_kinds
            suf_l = art_path.suffix.lower()
            key = (vlabel, s_ap, explicit_cubin)
            if key in checked_paths:
                continue
            checked_paths.add(key)
            elf = inspect_host_elf(art_path)
            if elf["is_elf"]:
                if not elf["ok"]:
                    _add("HOST_ELF_UNVERIFIED", f"variant {vlabel!r} binary has invalid ELF header: {art_path}")
                else:
                    is_raw_cubin = elf["e_machine"] == 190
                    is_dev_art = (
                        is_raw_cubin
                        or explicit_cubin
                        or (suf_l == ".cubin")
                        or elf_has_cuda_device_sections(art_path)
                    )
                    isa_ok = True
                    if not is_raw_cubin:
                        bin_isa = normalize_host_isa(elf.get("host_isa"))
                        if target_host_isa and bin_isa != target_host_isa:
                            _add(
                                "HOST_ISA_MISMATCH",
                                f"variant {vlabel!r} ELF binary ISA {bin_isa} does not match target {target_host_isa}: {art_path}",
                            )
                            isa_ok = False
                        elif exec_fn is None and host_platform and bin_isa != host_platform:
                            _add(
                                "HOST_ISA_MISMATCH",
                                f"variant {vlabel!r} ELF binary ISA {bin_isa} does not match host {host_platform}: {art_path}",
                            )
                            isa_ok = False
                    if isa_ok:
                        for out_code, msg in _check_artifact_portability_errors(
                            art_path,
                            sm_arch=sm_arch,
                            target_host_isa=(None if is_raw_cubin else target_host_isa),
                            function_name=fn_name,
                            is_device_artifact=is_dev_art,
                            fallback_ptx_path=variant_fallback_ptx,
                            fallback_cu_path=variant_fallback_cu,
                            cuobjdump_path=cuobjdump_path,
                            metadata_sources_out=metadata_sources_out,
                        ):
                            _add(out_code, f"variant {vlabel!r} {msg}")
            elif is_ar_archive(art_path):
                ar_has_cuda = ar_archive_has_cuda_device_sections(art_path)
                is_dev_art = explicit_cubin or ar_has_cuda
                for out_code, msg in _check_artifact_portability_errors(
                    art_path,
                    sm_arch=sm_arch,
                    target_host_isa=None,
                    function_name=fn_name,
                    is_device_artifact=is_dev_art,
                    fallback_ptx_path=variant_fallback_ptx,
                    fallback_cu_path=variant_fallback_cu,
                    cuobjdump_path=cuobjdump_path,
                    metadata_sources_out=metadata_sources_out,
                ):
                    _add(out_code, f"variant {vlabel!r} {msg}")
            else:
                if explicit_cubin or suf_l in (".ptx", ".cubin", ".fatbin") or is_fatbin_magic(art_path):
                    for out_code, msg in _check_artifact_portability_errors(
                        art_path,
                        sm_arch=sm_arch,
                        target_host_isa=None,
                        function_name=fn_name,
                        is_device_artifact=True,
                        fallback_ptx_path=variant_fallback_ptx,
                        fallback_cu_path=variant_fallback_cu,
                        cuobjdump_path=cuobjdump_path,
                        metadata_sources_out=metadata_sources_out,
                    ):
                        _add(out_code, f"variant {vlabel!r} {msg}")

    return errors, primary_code


def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    """Compute unkeyed canonical SHA-256 over the ENTIRE receipt payload (excluding digest keys)."""
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "receipt_digest")}
    return _canonical_digest(body)


def run_diff_test(
    spec: dict[str, Any],
    *,
    exec_fn: VariantExecFn | None = None,
    out_path: Path | str | None = None,
    expected_host_isa: str | None = None,
    expected_chip: str | None = None,
    cuobjdump_path: Path | str | None = None,
    parity_mode: str | None = None,
    max_kl: float | None = None,
    speedup_pct: float | None = None,
    e2e_speedup_pct: float | None = None,
    salvage_standalone_pct: float = DEFAULT_SALVAGE_STANDALONE_PCT,
    salvage_e2e_pct: float = DEFAULT_SALVAGE_E2E_PCT,
) -> dict[str, Any]:
    """Run mandatory deployment + aligned + odd-tail differential tests with dual-side output poison canaries."""
    eff_spec = dict(spec)
    if parity_mode is not None:
        eff_spec["parity_mode"] = parity_mode
    if max_kl is not None:
        eff_spec["max_kl"] = float(max_kl)
    manifest = build_canonical_spec_manifest(eff_spec)
    manifest_sha256 = _canonical_digest(manifest)

    variants = list(eff_spec["variants"])
    baseline = variants[0]
    candidates = variants[1:]
    dtype = manifest["output_dtype"]
    esize, _ = DTYPE_INFO[dtype]
    atol = manifest["tolerance"]["atol"]
    rtol = manifest["tolerance"]["rtol"]
    eff_max_kl = float(manifest["tolerance"].get("max_kl", DEFAULT_MAX_KL))
    allow_nonfinite = manifest["tolerance"]["allow_nonfinite"]
    parity_mode = manifest["parity_mode"]
    canary_bytes = manifest["canary_bytes"]
    seed_base = manifest["seed"]
    cases = manifest["cases"]
    output_expr = manifest["output_elements"]
    input_specs = manifest["inputs"]

    # P0 Safety Gate: inspect host ISA, chip/arch bindings, and local ELF/CUDA executables
    # BEFORE calling subprocess.run (or exec_fn) on either baseline or candidate.
    pre_exec_meta_sources: list[str] = []
    pre_exec_errors, pre_exec_bug = _pre_exec_validate_diff_test(
        variants,
        manifest,
        exec_fn=exec_fn,
        expected_host_isa=expected_host_isa,
        expected_chip=expected_chip,
        cuobjdump_path=cuobjdump_path,
        metadata_sources_out=pre_exec_meta_sources,
    )
    resolved_metadata_source = (
        "ptx_fallback"
        if "ptx_fallback" in pre_exec_meta_sources
        else (
            "ptx_direct"
            if "ptx_direct" in pre_exec_meta_sources
            else ("cuobjdump" if "cuobjdump" in pre_exec_meta_sources else None)
        )
    )
    if pre_exec_errors:
        dev = manifest["device"]
        host_platform = normalize_host_isa(platform.machine())
        binaries_map = {
            v["label"]: {
                "label": v["label"],
                "role": v["role"],
                "binary": v["binary_path"],
                "function_name": v["function_name"],
                "binary_sha256": v["binary_sha256"],
            }
            for v in manifest["variants"]
        }
        blocked_variants = [
            {
                "baseline_label": str(baseline["label"]),
                "candidate_label": str(cand["label"]),
                "ok": False,
                "aligned_ok": False,
                "odd_tail_ok": False,
                "bug_category": pre_exec_bug,
                "cases": [],
            }
            for cand in candidates
        ]
        receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "spec_id": manifest["spec_id"],
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ok": False,
            "parity_passed": False,
            "eligible_for_pick": False,
            "pre_exec_blocked": True,
            "parity_mode": parity_mode,
            "all_bitwise_equal": False,
            "bug_category": pre_exec_bug,
            "cases_attempted": 0,
            "cases_executed": 0,
            "cases_total": 0,
            "cases_passed": 0,
            "tolerance": manifest["tolerance"],
            "canary_bytes_each_side": canary_bytes,
            "device": dev,
            "observed_device_name": None,
            "observed_device_index": None,
            "observed_device_uuid": None,
            "observed_host_isa": None,
            "device_digest": _canonical_digest(dev),
            "workload_digest": manifest["workload_digest"],
            "shapes_digest": _canonical_digest(manifest["cases"]),
            "cases_tested": [],
            "errors": pre_exec_errors,
            "error": "; ".join(pre_exec_errors),
            "has_aligned_case": any(c["kind"] == "aligned" for c in manifest["cases"]),
            "has_odd_tail_case": any(c["kind"] == "odd_tail" for c in manifest["cases"]),
            "binaries": binaries_map,
            "canonical_manifest": manifest,
            "manifest_sha256": manifest_sha256,
            "variants": blocked_variants,
        }
        digest = compute_receipt_sha256(receipt)
        receipt["receipt_sha256"] = digest
        receipt["receipt_digest"] = digest
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
            tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, p)
        return receipt

    observed_devices: list[tuple[str, int, str]] = []
    observed_bindings: list[tuple[str | None, str | None]] = []
    last_tensor_hashes: list[dict[str, str]] = []
    deployment_tensor_hashes: dict[str, str] | None = None

    def _invoke(
        v: dict[str, Any],
        shp: dict[str, Any],
        ins: dict[str, bytes],
        guarded: bytes,
        cbytes: int,
        obytes: int,
        oelems: int,
    ) -> tuple[bool, bytes, dict[str, bytes] | None, str]:
        last_tensor_hashes.clear()
        if exec_fn is not None:
            return exec_fn(v, shp, ins, guarded, cbytes, obytes)
        return _subprocess_variant_exec(
            v,
            shp,
            ins,
            guarded,
            cbytes,
            obytes,
            expected_device=manifest["device"],
            expected_dtype=dtype,
            expected_output_elements=oelems,
            observed_devices=observed_devices,
            observed_bindings=observed_bindings,
            observed_tensor_hashes_out=last_tensor_hashes,
        )

    def _check_inputs_immutable(
        b_after: dict[str, bytes] | None,
        c_after: dict[str, bytes] | None,
        in_hashes: dict[str, str],
        pass_tag: str = "",
    ) -> tuple[bool, str, str]:
        prefix = f"{pass_tag} " if pass_tag else ""
        for side_name, after_map in (("baseline", b_after), ("candidate", c_after)):
            if after_map is None:
                return False, "INPUT_POST_IMAGE_MISSING", f"{prefix}{side_name} did not return read-only input post-images for immutability check."
            for k_in, pre_hash in in_hashes.items():
                if k_in not in after_map:
                    return False, "INPUT_MISSING_OR_DELETED", f"{prefix}{side_name} omitted or deleted read-only input {k_in!r}."
                if _sha256_bytes(after_map[k_in]) != pre_hash:
                    return False, "INPUT_CORRUPTION", f"{prefix}{side_name} mutated read-only input buffer {k_in!r}."
        return True, "NONE", ""

    eff_atol = 0.0 if parity_mode == "bit_exact" else atol
    eff_rtol = 0.0 if parity_mode == "bit_exact" else rtol

    variant_reports: list[dict[str, Any]] = []
    overall_ok = True
    all_bitwise = True
    top_bug_category = "NONE"
    # Enforce ONE deterministic reference baseline output per case across EVERY candidate arm and repeat!
    ref_baseline_sha_by_case: dict[int, str] = {}

    for cand in candidates:
        cand_label = str(cand["label"])
        case_results: list[dict[str, Any]] = []
        aligned_ok = True
        odd_ok = True
        cand_ok = True
        cand_bug = "NONE"

        for c_idx, case in enumerate(cases):
            shape = case["shape"]
            out_elems = _eval_element_expr(output_expr, shape)
            out_bytes = out_elems * esize

            inputs_map: dict[str, bytes] = {}
            input_hashes: dict[str, str] = {}
            for i_idx, ispec in enumerate(input_specs):
                iname = ispec["name"]
                idtype = ispec["dtype"]
                ielems = _eval_element_expr(ispec["elements"], shape)
                buf = generate_deterministic_buffer(
                    ielems,
                    idtype,
                    seed=seed_base + c_idx * 97 + i_idx * 13,
                    init=ispec["init"],
                )
                inputs_map[iname] = buf
                input_hashes[iname] = _sha256_bytes(buf)

            base_guarded_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes, alt_poison=False)
            b_ok, b_guarded_out, b_in_after, b_err = _invoke(
                baseline, shape, dict(inputs_map), base_guarded_in, canary_bytes, out_bytes, out_elems
            )
            b_tensor_hashes = dict(last_tensor_hashes[-1]) if last_tensor_hashes else {}
            cand_guarded_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes, alt_poison=False)
            c_ok, c_guarded_out, c_in_after, c_err = _invoke(
                cand, shape, dict(inputs_map), cand_guarded_in, canary_bytes, out_bytes, out_elems
            )
            c_tensor_hashes = dict(last_tensor_hashes[-1]) if last_tensor_hashes else {}

            case_ok = True
            err_code = "NONE"
            err_msg = "PASS"
            comp: dict[str, Any] = {}
            b_canary: dict[str, Any] = {}
            c_canary: dict[str, Any] = {}
            inputs_immutable = True
            case_tensor_hashes: dict[str, str] = {}

            if not b_ok:
                case_ok = False
                err_code = "BASELINE_EXEC_ERROR"
                err_msg = f"Baseline execution failed: {b_err}"
            elif not c_ok:
                case_ok = False
                err_code = "CANDIDATE_EXEC_ERROR"
                err_msg = f"Candidate execution failed: {c_err}"
            else:
                if b_tensor_hashes or c_tensor_hashes:
                    if b_tensor_hashes != c_tensor_hashes:
                        case_ok = False
                        err_code = "TENSOR_HASH_MISMATCH"
                        err_msg = (
                            f"Baseline and candidate reported conflicting tensor byte hashes: "
                            f"base={b_tensor_hashes!r} vs cand={c_tensor_hashes!r}"
                        )
                    else:
                        case_tensor_hashes = dict(b_tensor_hashes)
                        if shape == manifest["base_shape"]:
                            if deployment_tensor_hashes is None:
                                deployment_tensor_hashes = dict(case_tensor_hashes)
                            elif deployment_tensor_hashes != case_tensor_hashes:
                                case_ok = False
                                err_code = "TENSOR_HASH_MISMATCH"
                                err_msg = (
                                    f"Inconsistent deployment_tensor_hashes across arms: "
                                    f"{deployment_tensor_hashes!r} vs {case_tensor_hashes!r}"
                                )
                if case_ok:
                    # Strictly require EVERY read-only input post-image to be present AND unchanged!
                    im_ok, im_code, im_msg = _check_inputs_immutable(b_in_after, c_in_after, input_hashes)
                    if not im_ok:
                        inputs_immutable = False
                        case_ok = False
                        err_code = im_code
                        err_msg = im_msg

            if case_ok:
                b_canary = verify_guarded_output(b_guarded_out, output_bytes=out_bytes, dtype=dtype, canary_bytes=canary_bytes)
                c_canary = verify_guarded_output(c_guarded_out, output_bytes=out_bytes, dtype=dtype, canary_bytes=canary_bytes)
                if not b_canary["ok"]:
                    case_ok = False
                    err_code = b_canary["error_code"]
                    err_msg = f"Baseline {b_canary['message']}"
                elif not c_canary["ok"]:
                    case_ok = False
                    err_code = c_canary["error_code"]
                    err_msg = f"Candidate {c_canary['message']}"
                else:
                    # For integer dtypes, if any element matches primary poison byte (0xA5), disambiguate
                    # legitimate 0xA5 outputs vs genuinely unwritten bytes using secondary poison (0x5A)
                    # AND strictly validate execution, canaries, input immutability, AND output consistency on the rerun!
                    poison_mask: set[int] | None = None
                    if dtype in INT_DTYPES:
                        p_a = make_interior_poison(out_bytes, dtype, alt=False)
                        sus_b = {
                            i for i in range(out_elems)
                            if b_canary["payload"][i * esize : (i + 1) * esize] == p_a[i * esize : (i + 1) * esize]
                        }
                        sus_c = {
                            i for i in range(out_elems)
                            if c_canary["payload"][i * esize : (i + 1) * esize] == p_a[i * esize : (i + 1) * esize]
                        }
                        if sus_b or sus_c:
                            p_b = make_interior_poison(out_bytes, dtype, alt=True)
                            b2_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes, alt_poison=True)
                            c2_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes, alt_poison=True)
                            b2_ok, b2_out, b2_in_after, b2_err = _invoke(
                                baseline, shape, dict(inputs_map), b2_in, canary_bytes, out_bytes, out_elems
                            )
                            c2_ok, c2_out, c2_in_after, c2_err = _invoke(
                                cand, shape, dict(inputs_map), c2_in, canary_bytes, out_bytes, out_elems
                            )
                            if not b2_ok:
                                case_ok = False
                                err_code = "ALT_POISON_BASELINE_EXEC_ERROR"
                                err_msg = f"Alternate-poison baseline rerun failed: {b2_err}"
                            elif not c2_ok:
                                case_ok = False
                                err_code = "ALT_POISON_CANDIDATE_EXEC_ERROR"
                                err_msg = f"Alternate-poison candidate rerun failed: {c2_err}"
                            else:
                                im2_ok, im2_code, im2_msg = _check_inputs_immutable(
                                    b2_in_after, c2_in_after, input_hashes, pass_tag="alternate-poison"
                                )
                                if not im2_ok:
                                    inputs_immutable = False
                                    case_ok = False
                                    err_code = im2_code
                                    err_msg = im2_msg
                                else:
                                    b2_v = verify_guarded_output(b2_out, output_bytes=out_bytes, dtype=dtype, canary_bytes=canary_bytes)
                                    c2_v = verify_guarded_output(c2_out, output_bytes=out_bytes, dtype=dtype, canary_bytes=canary_bytes)
                                    if not b2_v["ok"]:
                                        case_ok = False
                                        err_code = b2_v["error_code"]
                                        err_msg = f"Alternate-poison baseline {b2_v['message']}"
                                    elif not c2_v["ok"]:
                                        case_ok = False
                                        err_code = c2_v["error_code"]
                                        err_msg = f"Alternate-poison candidate {c2_v['message']}"
                                    else:
                                        confirmed_unwritten: set[int] = set()
                                        for i in sus_b:
                                            if b2_v["payload"][i * esize : (i + 1) * esize] == p_b[i * esize : (i + 1) * esize]:
                                                confirmed_unwritten.add(i)
                                        for i in sus_c:
                                            if c2_v["payload"][i * esize : (i + 1) * esize] == p_b[i * esize : (i + 1) * esize]:
                                                confirmed_unwritten.add(i)
                                        poison_mask = confirmed_unwritten
                                        # If no unwritten poison survived, rerun outputs MUST match primary outputs deterministically!
                                        if not confirmed_unwritten:
                                            if b2_v["payload"] != b_canary["payload"]:
                                                case_ok = False
                                                err_code = "ALT_POISON_OUTPUT_MISMATCH"
                                                err_msg = "Baseline output changed between primary (0xA5) and alternate (0x5A) poison passes."
                                            elif c2_v["payload"] != c_canary["payload"]:
                                                case_ok = False
                                                err_code = "ALT_POISON_OUTPUT_MISMATCH"
                                                err_msg = "Candidate output changed between primary (0xA5) and alternate (0x5A) poison passes."

                    if case_ok:
                        comp = compare_outputs(
                            b_canary["payload"],
                            c_canary["payload"],
                            dtype=dtype,
                            atol=eff_atol,
                            rtol=eff_rtol,
                            parity_mode=parity_mode,
                            max_kl=eff_max_kl,
                            allow_nonfinite=allow_nonfinite,
                            poison_mask_indices=poison_mask,
                        )
                        if not comp.get("bitwise_equal", False):
                            all_bitwise = False
                        b_out_sha = str(comp.get("baseline_output_sha256") or "")
                        if c_idx in ref_baseline_sha_by_case and b_out_sha != ref_baseline_sha_by_case[c_idx]:
                            case_ok = False
                            err_code = "BASELINE_NONDETERMINISTIC"
                            err_msg = (
                                f"Baseline output hash changed across candidates for case {case['label']!r}: "
                                f"{b_out_sha} != initial reference {ref_baseline_sha_by_case[c_idx]}"
                            )
                        else:
                            ref_baseline_sha_by_case.setdefault(c_idx, b_out_sha)
                        if case_ok and not comp["ok"]:
                            case_ok = False
                            err_code = comp["error_code"]
                            err_msg = comp["message"]

            if not case_ok:
                cand_ok = False
                if case["kind"] == "aligned":
                    aligned_ok = False
                else:
                    odd_ok = False
                if cand_bug == "NONE":
                    cand_bug = err_code

            case_rec: dict[str, Any] = {
                "label": case["label"],
                "kind": case["kind"],
                "shape": shape,
                "ok": case_ok,
                "comparison_executed": bool(b_ok and c_ok),
                "error_code": err_code,
                "message": err_msg,
                "input_hashes": input_hashes,
                "inputs_immutable": inputs_immutable,
                "canary_bytes_each_side": canary_bytes,
                "baseline_canaries": {
                    "leading_ok": b_canary.get("leading_canary_ok"),
                    "trailing_ok": b_canary.get("trailing_canary_ok"),
                },
                "candidate_canaries": {
                    "leading_ok": c_canary.get("leading_canary_ok"),
                    "trailing_ok": c_canary.get("trailing_canary_ok"),
                },
                "comparison": comp,
            }
            if case_tensor_hashes:
                case_rec["tensor_hashes"] = case_tensor_hashes
            case_results.append(case_rec)

        if aligned_ok and not odd_ok and cand_bug in ("VALUE_OR_LAYOUT_MISMATCH", "BITWISE_MISMATCH", "KL_TOLERANCE_EXCEEDED", "UNWRITTEN_OUTPUT_POISON"):
            cand_bug = "TAIL_BOUNDS_MASK_BUG"
        if not cand_ok:
            overall_ok = False
            if top_bug_category == "NONE":
                top_bug_category = cand_bug

        variant_reports.append({
            "baseline_label": str(baseline["label"]),
            "candidate_label": cand_label,
            "ok": cand_ok,
            "aligned_ok": aligned_ok,
            "odd_tail_ok": odd_ok,
            "bug_category": cand_bug,
            "cases": case_results,
        })

    # Resolve observed device identity: ALWAYS from subprocess runner when exec_fn is None;
    # for in-process Python exec_fn unit stubs, only if spec.device supplies complete valid (name, index, uuid).
    obs_dev_name: str | None = observed_devices[0][0] if observed_devices else None
    obs_dev_idx: int | None = observed_devices[0][1] if observed_devices else None
    obs_dev_uuid: str | None = observed_devices[0][2] if observed_devices else None
    if exec_fn is not None and not observed_devices:
        sdev = manifest["device"]
        sname, sname_err = validate_device_name(sdev.get("name"), "device.name")
        sidx, sidx_err = reconcile_device_index(sdev, keys=("device_index", "index"), required=True, prefix="device.")
        suuid, suuid_err = reconcile_device_uuid(sdev, keys=("device_uuid", "uuid"), required=True, prefix="device.")
        if sname_err is None and sname is not None and sidx_err is None and suuid_err is None:
            obs_dev_name, obs_dev_idx, obs_dev_uuid = sname, sidx, suuid

    has_complete_device_id = bool(
        obs_dev_name and obs_dev_name != "unknown-device"
        and obs_dev_idx is not None
        and obs_dev_uuid is not None
    )

    cases_attempted = sum(len(vr.get("cases") or []) for vr in variant_reports)
    cases_executed = sum(
        1
        for vr in variant_reports
        for c in (vr.get("cases") or [])
        if isinstance(c, dict) and c.get("comparison_executed") is True
    )
    cases_total = cases_executed
    cases_passed = sum(
        1
        for vr in variant_reports
        for c in (vr.get("cases") or [])
        if isinstance(c, dict) and c.get("ok") is True
    )

    dev = manifest["device"]
    # Keep declared vs measured bindings distinct: NEVER fabricate observed_chip or observed_host_isa
    # from declared manifest metadata when runners failed before reporting any telemetry.
    if observed_bindings:
        host, chip = observed_bindings[0]
    elif exec_fn is not None and cases_executed > 0:
        host, chip = normalize_host_isa(platform.machine()), dev.get("chip")
    else:
        host, chip = None, None

    binding_issues: list[str] = []
    if observed_bindings or (exec_fn is not None and cases_executed > 0) or overall_ok:
        binding_issues = binding_errors(
            host,
            chip,
            dev["sm_arch"],
            expected_host_isa=dev.get("host_isa"),
            expected_chip=dev.get("chip"),
        )
        if expected_host_isa is not None or expected_chip is not None:
            binding_issues.extend(binding_errors(
                host,
                chip,
                dev["sm_arch"],
                expected_host_isa=expected_host_isa,
                expected_chip=expected_chip,
            ))
            binding_issues = list(dict.fromkeys(binding_issues))
        if not host or any(h != host for h, _ in observed_bindings):
            binding_issues.append("HOST_ISA_MISMATCH: inconsistent runner host_isa")
        if any(c != chip for _, c in observed_bindings) or ("chip" in dev and not chip):
            binding_issues.append("CHIP_MISMATCH: inconsistent runner chip")
    if "arch" in dev and dev["arch"] != dev["sm_arch"]:
        binding_issues.append("CHIP_MISMATCH: conflicting device.arch and device.sm_arch")
    if binding_issues:
        overall_ok = False

    # Pre-pick eligibility:
    # - `bit_exact`: requires bitwise equality, zero non-finites, and complete validated device identity.
    # - `kl_tol`: requires passing KL + finite tolerance parity, zero non-finites, and complete validated device identity
    #   (bitwise_equal is informative telemetry, NOT a hard reject).
    # - legacy `tolerance`: preserves historical behavior (ineligible unless bitwise_equal or allow_tolerance_parity=True).
    eligible_for_pick = bool(
        overall_ok
        and (not allow_nonfinite)
        and has_complete_device_id
        and (all_bitwise or parity_mode == "kl_tol")
    )

    # Aggregate informative numerical telemetry across executed cases
    max_abs_telemetry: float = 0.0
    max_rel_telemetry: float = 0.0
    max_kl_telemetry: float = 0.0
    any_nonfinite_telemetry = False
    all_top1_match = True
    for vr in variant_reports:
        for crep in vr.get("cases") or []:
            cobj = crep.get("comparison") if isinstance(crep, dict) else None
            if not isinstance(cobj, dict):
                continue
            for key, acc_name in (("max_abs_err", "abs"), ("max_rel_err", "rel"), ("kl_delta", "kl")):
                v = cobj.get(key)
                if v == "inf":
                    any_nonfinite_telemetry = True
                elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                    if acc_name == "abs":
                        max_abs_telemetry = max(max_abs_telemetry, float(v))
                    elif acc_name == "rel":
                        max_rel_telemetry = max(max_rel_telemetry, float(v))
                    else:
                        max_kl_telemetry = max(max_kl_telemetry, float(v))
            if cobj.get("top1_match") is False:
                all_top1_match = False

    eff_speedup_pct = speedup_pct if speedup_pct is not None else eff_spec.get("speedup_pct")
    eff_e2e_speedup_pct = e2e_speedup_pct if e2e_speedup_pct is not None else eff_spec.get("e2e_speedup_pct")
    salvage = evaluate_salvage_candidate(
        speedup_pct=float(eff_speedup_pct) if eff_speedup_pct is not None else None,
        e2e_speedup_pct=float(eff_e2e_speedup_pct) if eff_e2e_speedup_pct is not None else None,
        parity_ok=overall_ok,
        kl_ok=(top_bug_category != "KL_TOLERANCE_EXCEEDED"),
        bug_category=top_bug_category,
        failure_summary=f"diff-test failed ({top_bug_category}) under parity_mode={parity_mode}",
        standalone_threshold_pct=salvage_standalone_pct,
        e2e_threshold_pct=salvage_e2e_pct,
        candidate_label=str(candidates[0]["label"]) if candidates else None,
    )
    if overall_ok:
        diff_verdict = "PASS"
    elif salvage["is_salvage_candidate"]:
        diff_verdict = "SALVAGE_CANDIDATE"
    else:
        diff_verdict = "FAIL"

    binaries_map = {
        v["label"]: {
            "label": v["label"],
            "role": v["role"],
            "binary": v["binary_path"],
            "function_name": v["function_name"],
            "binary_sha256": v["binary_sha256"],
        }
        for v in manifest["variants"]
    }

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "spec_id": manifest["spec_id"],
        "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": overall_ok,
        "verdict": diff_verdict,
        "parity_passed": overall_ok,
        "eligible_for_pick": eligible_for_pick,
        "parity_mode": parity_mode,
        "all_bitwise_equal": all_bitwise,
        "bitwise_match": all_bitwise,
        "kl_delta": "inf" if any_nonfinite_telemetry else round(max_kl_telemetry, 10),
        "max_abs_diff": "inf" if any_nonfinite_telemetry else round(max_abs_telemetry, 10),
        "max_rel_diff": "inf" if any_nonfinite_telemetry else round(max_rel_telemetry, 10),
        "top1_match": all_top1_match,
        "bug_category": top_bug_category,
        "cases_attempted": cases_attempted,
        "cases_executed": cases_executed,
        "cases_total": cases_total,
        "cases_passed": cases_passed,
        "tolerance": manifest["tolerance"],
        "canary_bytes_each_side": canary_bytes,
        "device": manifest["device"],
        "observed_device_name": obs_dev_name,
        "observed_device_index": obs_dev_idx,
        "observed_device_uuid": obs_dev_uuid,
        "device_digest": _canonical_digest(manifest["device"]),
        "workload_digest": manifest["workload_digest"],
        "shapes_digest": _canonical_digest(manifest["cases"]),
        "cases_tested": manifest["cases"],
    }
    if salvage["is_salvage_candidate"]:
        receipt["preserve_branch"] = True
        receipt["branch_metadata"] = salvage["branch_metadata"]
        receipt["salvage_guidance"] = salvage["salvage_guidance"]
    receipt["observed_host_isa"] = host
    if chip is not None:
        receipt["observed_chip"] = chip
    if resolved_metadata_source is not None:
        receipt["metadata_source"] = resolved_metadata_source
    if binding_issues:
        receipt["errors"] = binding_issues
        receipt["error"] = "; ".join(binding_issues)
    if deployment_tensor_hashes:
        receipt["deployment_tensor_hashes"] = deployment_tensor_hashes
    receipt.update({
        "has_aligned_case": any(c["kind"] == "aligned" for c in manifest["cases"]),
        "has_odd_tail_case": any(c["kind"] == "odd_tail" for c in manifest["cases"]),
        "binaries": binaries_map,
        "canonical_manifest": manifest,
        "manifest_sha256": manifest_sha256,
        "variants": variant_reports,
    })
    digest = compute_receipt_sha256(receipt)
    receipt["receipt_sha256"] = digest
    receipt["receipt_digest"] = digest  # Compatibility alias

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    return receipt


def verify_diff_receipt(
    receipt: dict[str, Any],
    *,
    spec: dict[str, Any],
    device: dict[str, Any] | None = None,
    require_pick_eligible: bool = True,
    allow_tolerance_parity: bool = False,
    expected_host_isa: str | None = None,
    expected_chip: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify full receipt integrity and exact canonical manifest agreement (rehashes all on-disk files)."""
    try:
        current_manifest = build_canonical_spec_manifest(spec, device=device)
    except (ValueError, FileNotFoundError) as exc:
        return False, [f"current spec invalid or artifact unreadable: {exc}"]
    return _verify_diff_evidence(
        receipt, current_manifest=current_manifest, require_pick_eligible=require_pick_eligible,
        allow_tolerance_parity=allow_tolerance_parity, expected_host_isa=expected_host_isa,
        expected_chip=expected_chip,
    )


def _verify_diff_evidence(
    receipt: dict[str, Any],
    *,
    current_manifest: dict[str, Any],
    require_pick_eligible: bool = True,
    allow_tolerance_parity: bool = False,
    expected_host_isa: str | None = None,
    expected_chip: str | None = None,
) -> tuple[bool, list[str]]:
    """Check case evidence against a manifest without opening paths named by a receipt."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["diff receipt must be a JSON object"]
    if receipt.get("schema") != SCHEMA:
        errors.append(f"unexpected diff receipt schema: {receipt.get('schema')!r}")

    # Full-payload unkeyed integrity checksum check (catches edits to ANY receipt field!)
    expected_rsha = compute_receipt_sha256(receipt)
    if receipt.get("receipt_sha256") != expected_rsha or receipt.get("receipt_digest") != expected_rsha:
        errors.append("diff receipt integrity checksum mismatch (receipt modified or corrupted)")

    if not (receipt.get("ok") is True and receipt.get("parity_passed") is True):
        errors.append(f"diff-test did not pass (bug_category={receipt.get('bug_category')!r})")
    rec_tol = receipt.get("tolerance") if isinstance(receipt.get("tolerance"), dict) else {}
    rec_atol = rec_tol.get("atol")
    rec_rtol = rec_tol.get("rtol")
    has_explicit_tol_bounds = (
        isinstance(rec_atol, (int, float))
        and not isinstance(rec_atol, bool)
        and math.isfinite(float(rec_atol))
        and float(rec_atol) >= 0.0
        and isinstance(rec_rtol, (int, float))
        and not isinstance(rec_rtol, bool)
        and math.isfinite(float(rec_rtol))
        and float(rec_rtol) >= 0.0
        and (float(rec_atol) > 0.0 or float(rec_rtol) > 0.0)
    )
    kl_tol_authorized = bool(
        receipt.get("parity_mode") == "kl_tol"
        and receipt.get("ok") is True
        and receipt.get("parity_passed") is True
        and receipt.get("eligible_for_pick") is True
        and not bool(rec_tol.get("allow_nonfinite", False))
    )
    tol_authorized = bool(
        allow_tolerance_parity
        and receipt.get("parity_mode") == "tolerance"
        and receipt.get("ok") is True
        and receipt.get("parity_passed") is True
        and has_explicit_tol_bounds
        and not bool(rec_tol.get("allow_nonfinite", False))
    )
    if require_pick_eligible and not kl_tol_authorized and not tol_authorized and (receipt.get("eligible_for_pick") is not True or receipt.get("all_bitwise_equal") is not True):
        errors.append("diff receipt is not eligible_for_pick (requires kl_tol parity pass or bitwise equality with zero non-finite outputs; pass --allow-tolerance-parity for legacy tolerance-mode receipts)")
    if not receipt.get("has_aligned_case") or not receipt.get("has_odd_tail_case"):
        errors.append("diff receipt missing required aligned and/or odd-tail cases")

    # Require complete validated observed device identity (name, CUDA ordinal, valid CUDA UUID) on pick-eligible receipts!
    r_dname: str | None = None
    r_didx: int | None = None
    r_duuid: str | None = None
    if require_pick_eligible:
        r_dname, r_dname_err = validate_device_name(receipt.get("observed_device_name"), "observed_device_name")
        if r_dname_err is not None or r_dname is None:
            errors.append(f"diff receipt invalid/missing {r_dname_err}")
        r_didx, r_didx_err = require_strict_int(receipt.get("observed_device_index"), "observed_device_index", min_val=0)
        if r_didx_err is not None or r_didx is None:
            errors.append(f"diff receipt invalid/missing {r_didx_err}")
        r_duuid, r_duuid_err = validate_cuda_uuid(receipt.get("observed_device_uuid"), "observed_device_uuid")
        if r_duuid_err is not None or r_duuid is None:
            errors.append(f"diff receipt invalid/missing {r_duuid_err}")

    current_msha = _canonical_digest(current_manifest)
    if receipt.get("manifest_sha256") != current_msha or receipt.get("canonical_manifest") != current_manifest:
        rec_m = receipt.get("canonical_manifest") if isinstance(receipt.get("canonical_manifest"), dict) else {}
        diff_keys = sorted(
            k for k in set(current_manifest) | set(rec_m)
            if current_manifest.get(k) != rec_m.get(k)
        )
        errors.append(
            f"diff receipt canonical manifest mismatch (changed fields: {', '.join(diff_keys) or 'digest'})"
        )

    # Reconcile ALL redundant top-level receipt fields & digests against canonical_manifest BEFORE any calls!
    expected_dev = current_manifest["device"]
    for host, chip in ((expected_host_isa, expected_chip),
                       (expected_dev.get("host_isa"), expected_dev.get("chip"))):
        errors.extend(binding_errors(receipt.get("observed_host_isa"), receipt.get("observed_chip"),
                                     expected_dev["sm_arch"], expected_host_isa=host, expected_chip=chip))
    if receipt.get("device") != expected_dev:
        errors.append("diff receipt top-level 'device' does not match canonical_manifest['device']")
    if receipt.get("device_digest") != _canonical_digest(expected_dev):
        errors.append("diff receipt 'device_digest' does not match canonical_manifest['device'] digest")
    if isinstance(receipt.get("device"), dict):
        _, rdev_idx_err = reconcile_device_index(
            receipt["device"], keys=("device_index", "index"), required=False, prefix="receipt.device."
        )
        if rdev_idx_err is not None:
            errors.append(f"diff receipt invalid {rdev_idx_err}")
        _, rdev_uuid_err = reconcile_device_uuid(
            receipt["device"], keys=("device_uuid", "uuid"), required=False, prefix="receipt.device."
        )
        if rdev_uuid_err is not None:
            errors.append(f"diff receipt invalid {rdev_uuid_err}")

    if receipt.get("spec_id") != current_manifest["spec_id"]:
        errors.append(
            f"diff receipt spec_id={receipt.get('spec_id')!r} conflicts with manifest {current_manifest['spec_id']!r}"
        )
    if receipt.get("workload_digest") != current_manifest["workload_digest"]:
        errors.append("diff receipt workload_digest does not match canonical_manifest['workload_digest']")
    if receipt.get("cases_tested") != current_manifest["cases"]:
        errors.append("diff receipt cases_tested does not match canonical_manifest['cases']")
    if receipt.get("shapes_digest") != _canonical_digest(current_manifest["cases"]):
        errors.append("diff receipt shapes_digest does not match canonical_manifest['cases'] digest")
    if receipt.get("parity_mode") != current_manifest["parity_mode"]:
        errors.append(
            f"diff receipt parity_mode={receipt.get('parity_mode')!r} conflicts with manifest {current_manifest['parity_mode']!r}"
        )
    if receipt.get("tolerance") != current_manifest["tolerance"]:
        errors.append("diff receipt tolerance does not match canonical_manifest['tolerance']")
    if receipt.get("canary_bytes_each_side") != current_manifest["canary_bytes"]:
        errors.append("diff receipt canary_bytes_each_side does not match canonical_manifest['canary_bytes']")
    expected_binaries_map = {
        v["label"]: {
            "label": v["label"],
            "role": v["role"],
            "binary": v["binary_path"],
            "function_name": v["function_name"],
            "binary_sha256": v["binary_sha256"],
        }
        for v in current_manifest["variants"]
    }
    if receipt.get("binaries") != expected_binaries_map:
        errors.append("diff receipt top-level 'binaries' does not match canonical_manifest['variants']")

    # Reconcile ALL observed device fields against EVERY explicit field (and synonym) in current_manifest["device"] BEFORE warmup!
    has_complete_device_id = False
    if require_pick_eligible:
        has_complete_device_id = bool(
            r_dname is not None and r_dname != "unknown-device"
            and r_didx is not None
            and r_duuid is not None
        )
        m_dev = current_manifest.get("device") or {}
        m_name = m_dev.get("name")
        if isinstance(m_name, str) and m_name.strip() and m_name.strip() != "unknown-device":
            if r_dname is not None and r_dname != m_name.strip():
                errors.append(
                    f"diff receipt observed_device_name={r_dname!r} conflicts with manifest device.name={m_name!r}"
                )
        m_idx, m_idx_err = reconcile_device_index(m_dev, keys=("device_index", "index"), required=False, prefix="manifest.device.")
        if m_idx_err is not None:
            errors.append(f"diff receipt invalid {m_idx_err}")
        elif m_idx is not None and r_didx is not None and r_didx != m_idx:
            errors.append(
                f"diff receipt observed_device_index={r_didx!r} conflicts with manifest device_index={m_idx!r}"
            )
        m_uuid, m_uuid_err = reconcile_device_uuid(m_dev, keys=("device_uuid", "uuid"), required=False, prefix="manifest.device.")
        if m_uuid_err is not None:
            errors.append(f"diff receipt invalid {m_uuid_err}")
        elif m_uuid is not None and r_duuid is not None and r_duuid != m_uuid:
            errors.append(
                f"diff receipt observed_device_uuid={r_duuid!r} conflicts with manifest device_uuid={m_uuid!r}"
            )

    # Validate FULL variant & case evidence against current_manifest and derive eligibility from case results BEFORE any runner calls!
    manifest_variants = current_manifest["variants"]
    manifest_cases = current_manifest["cases"]
    expected_baseline_label = manifest_variants[0]["label"]
    expected_cand_labels = [v["label"] for v in manifest_variants[1:]]
    expected_dtype = current_manifest["output_dtype"]
    expected_esize, _ = DTYPE_INFO[expected_dtype]
    expected_canary_bytes = current_manifest["canary_bytes"]
    expected_input_names = {inp["name"] for inp in current_manifest["inputs"]}
    expected_output_expr = current_manifest["output_elements"]
    manifest_allow_nonfinite = bool((current_manifest.get("tolerance") or {}).get("allow_nonfinite", False))

    derived_has_aligned = any(c["kind"] == "aligned" for c in manifest_cases)
    derived_has_odd_tail = any(c["kind"] == "odd_tail" for c in manifest_cases)
    if receipt.get("has_aligned_case") is not derived_has_aligned or not derived_has_aligned:
        errors.append("diff receipt has_aligned_case inconsistent with manifest cases")
    if receipt.get("has_odd_tail_case") is not derived_has_odd_tail or not derived_has_odd_tail:
        errors.append("diff receipt has_odd_tail_case inconsistent with manifest cases")

    rec_variants = receipt.get("variants")
    derived_overall_ok = False
    derived_all_bitwise = True
    derived_max_kl = 0.0
    derived_any_nonfinite = False
    inputs_canon_json = json.dumps(current_manifest["inputs"], sort_keys=True, separators=(",", ":"))
    manifest_seed = int(current_manifest["seed"])
    expected_hashes_by_case: dict[int, dict[str, str]] = {
        c_idx: _expected_case_input_hashes(
            json.dumps(mc["shape"], sort_keys=True, separators=(",", ":")),
            inputs_canon_json,
            manifest_seed,
            c_idx,
        )
        for c_idx, mc in enumerate(manifest_cases)
    }
    case_baseline_sha_ref: dict[int, str] = {}

    if not isinstance(rec_variants, list) or len(rec_variants) != len(expected_cand_labels):
        errors.append(
            f"diff receipt 'variants' must contain exactly {len(expected_cand_labels)} candidate report(s), "
            f"got {len(rec_variants) if isinstance(rec_variants, list) else type(rec_variants).__name__}"
        )
    else:
        all_v_ok = True
        for v_idx, (exp_cand, vr) in enumerate(zip(expected_cand_labels, rec_variants)):
            vtag = f"variants[{v_idx}]({exp_cand})"
            if not isinstance(vr, dict):
                errors.append(f"diff receipt {vtag} must be an object")
                all_v_ok = False
                continue
            if vr.get("baseline_label") != expected_baseline_label:
                errors.append(
                    f"diff receipt {vtag} baseline_label={vr.get('baseline_label')!r} != expected {expected_baseline_label!r}"
                )
                all_v_ok = False
            if vr.get("candidate_label") != exp_cand:
                errors.append(
                    f"diff receipt {vtag} candidate_label={vr.get('candidate_label')!r} != expected {exp_cand!r}"
                )
                all_v_ok = False

            vr_cases = vr.get("cases")
            if not isinstance(vr_cases, list) or len(vr_cases) != len(manifest_cases):
                errors.append(
                    f"diff receipt {vtag} cases count mismatch: expected {len(manifest_cases)}, "
                    f"got {len(vr_cases) if isinstance(vr_cases, list) else type(vr_cases).__name__}"
                )
                all_v_ok = False
                continue

            v_cases_ok = True
            v_aligned_ok = True
            v_odd_ok = True
            for c_idx, (mc, rc) in enumerate(zip(manifest_cases, vr_cases)):
                ctag = f"{vtag}.cases[{c_idx}]({mc['label']})"
                if not isinstance(rc, dict):
                    errors.append(f"diff receipt {ctag} must be an object")
                    v_cases_ok = False
                    continue
                c_ok = True
                if rc.get("label") != mc["label"] or rc.get("kind") != mc["kind"] or rc.get("shape") != mc["shape"]:
                    errors.append(
                        f"diff receipt {ctag} shape/label/kind mismatch: got "
                        f"({rc.get('label')!r}, {rc.get('kind')!r}, {rc.get('shape')!r}) != "
                        f"({mc['label']!r}, {mc['kind']!r}, {mc['shape']!r})"
                    )
                    c_ok = False
                if rc.get("ok") is not True or rc.get("error_code") != "NONE":
                    errors.append(f"diff receipt {ctag} did not pass (ok={rc.get('ok')!r}, error_code={rc.get('error_code')!r})")
                    c_ok = False
                if rc.get("inputs_immutable") is not True:
                    errors.append(f"diff receipt {ctag} inputs_immutable is not true ({rc.get('inputs_immutable')!r})")
                    c_ok = False

                in_h = rc.get("input_hashes")
                exp_in_h = expected_hashes_by_case[c_idx]
                if not isinstance(in_h, dict) or set(in_h.keys()) != expected_input_names:
                    errors.append(f"diff receipt {ctag} input_hashes keys mismatch (expected {sorted(expected_input_names)})")
                    c_ok = False
                else:
                    bad_in_h = [k for k, hv in in_h.items() if not isinstance(hv, str) or not _RE_SHA256_HEX.match(hv)]
                    if bad_in_h:
                        errors.append(f"diff receipt {ctag} invalid SHA-256 in input_hashes for {sorted(bad_in_h)}")
                        c_ok = False
                    elif in_h != exp_in_h:
                        errors.append(
                            f"diff receipt {ctag} input_hashes do not match deterministic manifest generation (seed={manifest_seed})"
                        )
                        c_ok = False

                if rc.get("canary_bytes_each_side") != expected_canary_bytes:
                    errors.append(
                        f"diff receipt {ctag} canary_bytes_each_side={rc.get('canary_bytes_each_side')!r} != {expected_canary_bytes}"
                    )
                    c_ok = False
                for side_k in ("baseline_canaries", "candidate_canaries"):
                    side_c = rc.get(side_k)
                    if not isinstance(side_c, dict) or side_c.get("leading_ok") is not True or side_c.get("trailing_ok") is not True:
                        errors.append(f"diff receipt {ctag} {side_k} failed or incomplete ({side_c!r})")
                        c_ok = False

                comp = rc.get("comparison")
                if not isinstance(comp, dict):
                    errors.append(f"diff receipt {ctag} missing comparison object")
                    c_ok = False
                    derived_all_bitwise = False
                else:
                    if comp.get("ok") is not True or comp.get("error_code") != "NONE" or comp.get("first_mismatch") is not None:
                        errors.append(
                            f"diff receipt {ctag} comparison failed (ok={comp.get('ok')!r}, error_code={comp.get('error_code')!r}, first_mismatch={comp.get('first_mismatch')!r})"
                        )
                        c_ok = False
                    exp_elems = _eval_element_expr(expected_output_expr, mc["shape"])
                    if comp.get("dtype") != expected_dtype:
                        errors.append(f"diff receipt {ctag} comparison dtype={comp.get('dtype')!r} != {expected_dtype!r}")
                        c_ok = False
                    if comp.get("elements") != exp_elems or comp.get("output_bytes") != exp_elems * expected_esize:
                        errors.append(
                            f"diff receipt {ctag} comparison elements/output_bytes mismatch "
                            f"(got {comp.get('elements')!r}/{comp.get('output_bytes')!r}, expected {exp_elems}/{exp_elems * expected_esize})"
                        )
                        c_ok = False
                    for zk in ("poison_untouched_baseline", "poison_untouched_candidate", "mismatched_elements"):
                        zv, zerr = require_strict_int(comp.get(zk), f"{ctag}.comparison.{zk}", min_val=0)
                        if zerr is not None or zv != 0:
                            errors.append(f"diff receipt {ctag} comparison {zk}={comp.get(zk)!r} must be 0")
                            c_ok = False
                    for nfk in ("nan_count_baseline", "nan_count_candidate", "inf_count_baseline", "inf_count_candidate"):
                        nfv, nferr = require_strict_int(comp.get(nfk), f"{ctag}.comparison.{nfk}", min_val=0)
                        if nferr is not None or nfv is None:
                            errors.append(f"diff receipt {ctag} comparison invalid {nfk}={comp.get(nfk)!r}")
                            c_ok = False
                        elif nfv > 0:
                            derived_any_nonfinite = True
                    b_sha = comp.get("baseline_output_sha256")
                    c_sha = comp.get("candidate_output_sha256")
                    if not (isinstance(b_sha, str) and _RE_SHA256_HEX.match(b_sha) and isinstance(c_sha, str) and _RE_SHA256_HEX.match(c_sha)):
                        errors.append(f"diff receipt {ctag} comparison missing valid output SHA-256 hashes")
                        c_ok = False
                        derived_all_bitwise = False
                    else:
                        if c_idx in case_baseline_sha_ref and case_baseline_sha_ref[c_idx] != b_sha:
                            errors.append(
                                f"diff receipt {ctag} baseline_output_sha256={b_sha} disagrees with earlier candidate "
                                f"reference {case_baseline_sha_ref[c_idx]} (nondeterministic baseline)"
                            )
                            c_ok = False
                        else:
                            case_baseline_sha_ref.setdefault(c_idx, b_sha)
                        hashes_eq = b_sha == c_sha
                        if comp.get("bitwise_equal") is not hashes_eq:
                            errors.append(
                                f"diff receipt {ctag} comparison bitwise_equal={comp.get('bitwise_equal')!r} conflicts with output SHA-256 hashes"
                            )
                            c_ok = False
                        if not hashes_eq:
                            derived_all_bitwise = False

                    if kl_tol_authorized:
                        delta = comp.get("kl_delta")
                        limit = current_manifest["tolerance"].get("max_kl")
                        if (comp.get("parity_mode") != "kl_tol" or comp.get("max_kl") != limit
                                or type(limit) not in (int, float) or not 0 <= limit < math.inf
                                or type(delta) not in (int, float) or not 0 <= delta <= limit):
                            errors.append(f"diff receipt {ctag} invalid KL telemetry or cap")
                            c_ok = False
                        else:
                            derived_max_kl = max(derived_max_kl, delta)

                    # Require finite nonnegative error maxima, and exact 0.0 for bit-exact comparisons!
                    for err_k in ("max_abs_err", "max_rel_err"):
                        ev = comp.get(err_k)
                        if isinstance(ev, bool) or not isinstance(ev, (int, float)) or not math.isfinite(float(ev)) or float(ev) < 0.0:
                            errors.append(f"diff receipt {ctag} comparison invalid non-finite/negative {err_k}={ev!r}")
                            c_ok = False
                        elif comp.get("bitwise_equal") is True and float(ev) != 0.0:
                            errors.append(
                                f"diff receipt {ctag} comparison {err_k}={ev!r} must be 0.0 for bitwise_equal=true"
                            )
                            c_ok = False

                    if not c_ok:
                        v_cases_ok = False
                    # Validate deployment_tensor_hashes consistency whenever present on receipt or deployment case
                    if mc["shape"] == current_manifest["base_shape"]:
                        dep_th = receipt.get("deployment_tensor_hashes")
                        case_th = rc.get("tensor_hashes")
                        if dep_th is not None or case_th is not None:
                            if not isinstance(dep_th, dict) or not dep_th or not isinstance(case_th, dict) or case_th != dep_th:
                                errors.append(
                                    f"diff receipt {ctag} tensor_hashes={case_th!r} conflicts with top-level deployment_tensor_hashes={dep_th!r}"
                                )
                                c_ok = False
                            else:
                                for tk, tv in dep_th.items():
                                    if tk not in TENSOR_HASH_KEYS or not isinstance(tv, str) or not _RE_SHA256_HEX.match(tv):
                                        errors.append(f"diff receipt {ctag} invalid deployment_tensor_hashes[{tk!r}]={tv!r}")
                                        c_ok = False

                if not c_ok:
                    v_cases_ok = False
                    if mc["kind"] == "aligned":
                        v_aligned_ok = False
                    else:
                        v_odd_ok = False

            if vr.get("ok") is not True or not v_cases_ok:
                errors.append(f"diff receipt {vtag} ok={vr.get('ok')!r} inconsistent with case results (derived={v_cases_ok})")
                all_v_ok = False
            if vr.get("aligned_ok") is not v_aligned_ok or not v_aligned_ok:
                errors.append(f"diff receipt {vtag} aligned_ok={vr.get('aligned_ok')!r} inconsistent with derived={v_aligned_ok}")
                all_v_ok = False
            if vr.get("odd_tail_ok") is not v_odd_ok or not v_odd_ok:
                errors.append(f"diff receipt {vtag} odd_tail_ok={vr.get('odd_tail_ok')!r} inconsistent with derived={v_odd_ok}")
                all_v_ok = False
            if vr.get("bug_category") != "NONE":
                errors.append(f"diff receipt {vtag} bug_category={vr.get('bug_category')!r} must be 'NONE'")
                all_v_ok = False

        derived_overall_ok = all_v_ok and len(rec_variants) > 0

    if receipt.get("bug_category") != "NONE":
        errors.append(f"diff receipt bug_category={receipt.get('bug_category')!r} must be 'NONE'")
    if kl_tol_authorized and receipt.get("kl_delta") != derived_max_kl:
        errors.append("diff receipt aggregate KL does not match cases")
    if receipt.get("all_bitwise_equal") is not derived_all_bitwise:
        errors.append(
            f"diff receipt all_bitwise_equal={receipt.get('all_bitwise_equal')!r} conflicts with case evidence (derived={derived_all_bitwise})"
        )
    if receipt.get("ok") is not derived_overall_ok or receipt.get("parity_passed") is not derived_overall_ok:
        errors.append(
            f"diff receipt ok/parity_passed conflicts with validated variant/case evidence (derived_ok={derived_overall_ok})"
        )
    if require_pick_eligible:
        derived_bit_exact_eligible = bool(
            derived_overall_ok
            and (not manifest_allow_nonfinite)
            and (not derived_any_nonfinite)
            and derived_all_bitwise
            and has_complete_device_id
        )
        derived_tol_eligible = bool(
            (tol_authorized or kl_tol_authorized)
            and derived_overall_ok
            and (not manifest_allow_nonfinite)
            and (not derived_any_nonfinite)
            and has_complete_device_id
        )
        if derived_tol_eligible:
            pass
        elif not derived_bit_exact_eligible or receipt.get("eligible_for_pick") is not True:
            errors.append(
                f"diff receipt derived pick eligibility is False (derived_ok={derived_overall_ok}, "
                f"derived_all_bitwise={derived_all_bitwise}, any_nonfinite={derived_any_nonfinite}, "
                f"allow_nonfinite={manifest_allow_nonfinite}, complete_device={has_complete_device_id})"
            )

    return len(errors) == 0, errors
