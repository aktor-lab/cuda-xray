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
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from .chip_profiles import normalize_arch

SCHEMA = "cuda-xray-diff-receipt/2"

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

def _int_dims(shape: dict[str, Any]) -> dict[str, int]:
    return {k: int(v) for k, v in shape.items() if isinstance(v, int) and not isinstance(v, bool) and int(v) > 0}


def is_odd_tail_shape(shape: dict[str, Any]) -> bool:
    """True iff at least one integer dimension has a non-zero vector residue (mod 4 != 0) AND mod 32 != 0."""
    dims = list(_int_dims(shape).values())
    if not dims:
        return False
    return any((d % 4 != 0) and (d % 32 != 0) for d in dims)


def _odd_value_for(val: int, residue: int) -> int:
    """Choose a compact positive integer with `(x % 4) == residue` (1, 2, or 3) and `(x % 32) != 0`."""
    # Map residue 1->37 (1 mod 4, 5 mod 32), 2->38 (2 mod 4, 6 mod 32), 3->39 (3 mod 4, 7 mod 32)
    # Keep small if base dim is small, preserving exact vector residue.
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
      1. The exact deployment/timed `base_shape` is tested (never silently collapsed!)
      2. At least one warp/vector-aligned case (all int dims divisible by 32)
      3. Real odd/vector-residue tail coverage across dimensions (mod 4 in {1, 2, 3} AND mod 32 != 0)
      4. Never emits duplicate identical shapes under contradictory aligned/odd labels.
    """
    normalized: list[dict[str, Any]] = []
    seen_shapes: set[str] = set()

    def _add(label: str, shape: dict[str, Any], force_kind: str | None = None) -> None:
        sig = _canonical_digest(shape)
        if sig in seen_shapes:
            return
        seen_shapes.add(sig)
        kind = force_kind or ("odd_tail" if is_odd_tail_shape(shape) else "aligned")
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
    if not _int_dims(ref_shape):
        raise ValueError(f"base_shape must contain at least one positive integer dimension, got {ref_shape!r}")

    # Always include the exact deployment/timed base_shape!
    _add("deployment", ref_shape)

    # Guarantee an aligned case (all positive int dims multiples of 32)
    if not any(c["kind"] == "aligned" for c in normalized):
        aligned = {}
        for k, v in ref_shape.items():
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                aligned[k] = max(32, ((min(v, 256) + 31) // 32) * 32)
            else:
                aligned[k] = v
        _add("aligned", aligned, force_kind="aligned")

    # Guarantee real odd/vector-residue tail shapes (covering mod 4 residues 1, 2, 3 across int dims!)
    if not any(c["kind"] == "odd_tail" for c in normalized):
        int_keys = sorted(_int_dims(ref_shape).keys())
        # Primary combined odd tail with distinct residues per dimension (handles GEMM M/N/K and 1D N/size)
        odd_all = dict(ref_shape)
        for idx, k in enumerate(int_keys):
            odd_all[k] = _odd_value_for(int(ref_shape[k]), (idx % 3) + 1)
        _add("odd_tail_r1", odd_all, force_kind="odd_tail")
        # For single-dim or vector workloads, also ensure mod-4 residues 2 and 3 are covered
        if len(int_keys) == 1:
            k0 = int_keys[0]
            for r_idx, res in ((2, 2), (3, 3)):
                odd_r = dict(ref_shape)
                odd_r[k0] = _odd_value_for(int(ref_shape[k0]), res)
                _add(f"odd_tail_r{r_idx}", odd_r, force_kind="odd_tail")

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


def compare_outputs(
    base_payload: bytes,
    cand_payload: bytes,
    *,
    dtype: str,
    atol: float = 0.0,
    rtol: float = 0.0,
    allow_nonfinite: bool = False,
    check_poison: bool = True,
    poison_mask_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Compare baseline and candidate output payloads for poison, NaN/Inf, bitwise, and max abs/rel error.

    Enforces finite nonnegative tolerances and strict non-finite matching even in diagnostic mode
    (finite vs Inf or finite vs NaN ALWAYS fails).
    """
    eff_atol, eff_rtol = _validate_tolerances(atol, rtol)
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
    elif eff_atol == 0.0 and eff_rtol == 0.0 and not bitwise_equal:
        ok = False
        error_code = "BITWISE_MISMATCH"
        message = f"Strict bitwise check (atol=0, rtol=0) failed: max_abs={max_abs:g}, mismatches={mismatches}."
    elif mismatches > 0:
        ok = False
        error_code = "VALUE_OR_LAYOUT_MISMATCH"
        message = f"{mismatches}/{n_elems} elements exceeded tolerance (atol={eff_atol}, rtol={eff_rtol}); max_abs={max_abs:g}, max_rel={max_rel:g}."

    return {
        "ok": ok,
        "error_code": error_code,
        "message": message,
        "elements": n_elems,
        "output_bytes": len(base_payload),
        "dtype": dtype,
        "bitwise_equal": bitwise_equal,
        "baseline_output_sha256": _sha256_bytes(base_payload),
        "candidate_output_sha256": _sha256_bytes(cand_payload),
        "poison_untouched_baseline": poison_base_count,
        "poison_untouched_candidate": poison_cand_count,
        "nan_count_baseline": nan_base,
        "nan_count_candidate": nan_cand,
        "inf_count_baseline": inf_base,
        "inf_count_candidate": inf_cand,
        "max_abs_err": round(max_abs, 10) if math.isfinite(max_abs) else "inf",
        "max_rel_err": round(max_rel, 10) if math.isfinite(max_rel) else "inf",
        "mismatched_elements": mismatches,
        "first_mismatch": first_mismatch,
    }


# --------------------------------------------------------------------------- Subprocess Runner Adapter & Artifact Hashing

def _cmd_tokens(raw_cmd: Any) -> list[str]:
    if raw_cmd is None:
        return []
    if isinstance(raw_cmd, str):
        return raw_cmd.split()
    return [str(t) for t in raw_cmd]


def _hash_invoked_files(cmd_tokens: Sequence[str]) -> list[dict[str, str]]:
    """Hash executable/script files referenced in a command argv so runner edits invalidate receipts."""
    hashed: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, tok in enumerate(cmd_tokens):
        if "{" in tok or tok.startswith("-"):
            continue
        cand: Path | None = None
        p = Path(tok)
        if p.is_file():
            cand = p.resolve()
        elif idx == 0:
            w = shutil.which(tok)
            if w and Path(w).is_file():
                cand = Path(w).resolve()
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
    parity_mode = str(spec.get("parity_mode") or ("bit_exact" if (atol == 0.0 and rtol == 0.0) else "tolerance")).lower()
    if parity_mode not in ("bit_exact", "tolerance"):
        raise ValueError(f"Invalid parity_mode {parity_mode!r}; expected 'bit_exact' or 'tolerance'")
    canary_bytes = int(spec.get("canary_bytes", DEFAULT_CANARY_BYTES))
    if canary_bytes < 32 or canary_bytes % 16 != 0:
        raise ValueError(f"canary_bytes must be >= 32 and 16-byte aligned, got {canary_bytes}")
    seed = int(spec.get("seed", 1337))

    dev = dict(device if device is not None else (spec.get("device") or {}))
    if not dev.get("sm_arch"):
        raise ValueError("spec must specify device.sm_arch")
    dev["sm_arch"] = normalize_arch(dev["sm_arch"])
    dev.setdefault("name", "unknown-device")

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
            "diff_runner_hashes": _hash_invoked_files(diff_argv),
            "bench_cmd": bench_argv,
            "bench_runner_hashes": _hash_invoked_files(bench_argv),
            "toolchain": v.get("toolchain"),
        })

    manifest = {
        "spec_id": str(spec.get("id") or "").strip() or "unnamed-spec",
        "device": dev,
        "toolchain": spec.get("toolchain"),
        "output_dtype": dtype,
        "output_elements": output_elements,
        "parity_mode": parity_mode,
        "tolerance": {"atol": atol, "rtol": rtol, "allow_nonfinite": allow_nonfinite},
        "canary_bytes": canary_bytes,
        "seed": seed,
        "base_shape": base_shape,
        "workload_digest": _canonical_digest({
            "base_shape": base_shape,
            "output_dtype": dtype,
            "output_elements": output_elements,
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
) -> tuple[bool, bytes, dict[str, bytes] | None, str]:
    """Execute an external diff-runner command, strictly checking exit code, JSON status, variant, and ALL input post-images."""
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
            "binary": str(variant.get("binary") or ""),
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

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, b"", None, str(exc)
        if proc.returncode != 0:
            return False, b"", None, (proc.stderr or proc.stdout).strip()[:300] or f"runner rc={proc.returncode}"

        # Parse JSON status line if emitted by runner: reject ok=false or wrong variant!
        for ln in reversed((proc.stdout or "").splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        if obj.get("ok") is False:
                            return False, b"", None, f"runner reported ok=false: {obj.get('error') or obj}"
                        rep_var = obj.get("variant")
                        if rep_var is not None and str(rep_var) not in (
                            str(variant.get("label", "")),
                            str(variant.get("function_name") or variant.get("kernel") or ""),
                        ):
                            return False, b"", None, f"runner reported mismatched variant {rep_var!r} (expected {variant.get('label')!r})"
                        if obj.get("inputs_immutable") is False:
                            return False, b"", None, "runner reported device mutation of read-only input buffer"
                        break
                except ValueError:
                    continue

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

def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    """Compute unkeyed canonical SHA-256 over the ENTIRE receipt payload (excluding digest keys)."""
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "receipt_digest")}
    return _canonical_digest(body)


def run_diff_test(
    spec: dict[str, Any],
    *,
    exec_fn: VariantExecFn | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run mandatory deployment + aligned + odd-tail differential tests with dual-side output poison canaries."""
    manifest = build_canonical_spec_manifest(spec)
    manifest_sha256 = _canonical_digest(manifest)

    variants = list(spec["variants"])
    baseline = variants[0]
    candidates = variants[1:]
    dtype = manifest["output_dtype"]
    esize, _ = DTYPE_INFO[dtype]
    atol = manifest["tolerance"]["atol"]
    rtol = manifest["tolerance"]["rtol"]
    allow_nonfinite = manifest["tolerance"]["allow_nonfinite"]
    parity_mode = manifest["parity_mode"]
    canary_bytes = manifest["canary_bytes"]
    seed_base = manifest["seed"]
    cases = manifest["cases"]
    output_expr = manifest["output_elements"]
    input_specs = manifest["inputs"]

    run_variant = exec_fn or _subprocess_variant_exec
    variant_reports: list[dict[str, Any]] = []
    overall_ok = True
    all_bitwise = True
    top_bug_category = "NONE"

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
            b_ok, b_guarded_out, b_in_after, b_err = run_variant(
                baseline, shape, dict(inputs_map), base_guarded_in, canary_bytes, out_bytes
            )
            cand_guarded_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes, alt_poison=False)
            c_ok, c_guarded_out, c_in_after, c_err = run_variant(
                cand, shape, dict(inputs_map), cand_guarded_in, canary_bytes, out_bytes
            )

            case_ok = True
            err_code = "NONE"
            err_msg = "PASS"
            comp: dict[str, Any] = {}
            b_canary: dict[str, Any] = {}
            c_canary: dict[str, Any] = {}
            inputs_immutable = True

            if not b_ok:
                case_ok = False
                err_code = "BASELINE_EXEC_ERROR"
                err_msg = f"Baseline execution failed: {b_err}"
            elif not c_ok:
                case_ok = False
                err_code = "CANDIDATE_EXEC_ERROR"
                err_msg = f"Candidate execution failed: {c_err}"
            else:
                # Strictly require EVERY read-only input post-image to be present AND unchanged!
                for side_name, after_map in (("baseline", b_in_after), ("candidate", c_in_after)):
                    if after_map is None:
                        inputs_immutable = False
                        case_ok = False
                        err_code = "INPUT_POST_IMAGE_MISSING"
                        err_msg = f"{side_name} did not return read-only input post-images for immutability check."
                        break
                    for k_in, pre_hash in input_hashes.items():
                        if k_in not in after_map:
                            inputs_immutable = False
                            case_ok = False
                            err_code = "INPUT_MISSING_OR_DELETED"
                            err_msg = f"{side_name} omitted or deleted read-only input {k_in!r}."
                            break
                        if _sha256_bytes(after_map[k_in]) != pre_hash:
                            inputs_immutable = False
                            case_ok = False
                            err_code = "INPUT_CORRUPTION"
                            err_msg = f"{side_name} mutated read-only input buffer {k_in!r}."
                            break
                    if not case_ok:
                        break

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
                    # legitimate 0xA5 outputs vs genuinely unwritten bytes using secondary poison (0x5A)!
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
                            b2_ok, b2_out, _, _ = run_variant(baseline, shape, dict(inputs_map), b2_in, canary_bytes, out_bytes)
                            c2_ok, c2_out, _, _ = run_variant(cand, shape, dict(inputs_map), c2_in, canary_bytes, out_bytes)
                            if b2_ok and c2_ok:
                                b2_v = verify_guarded_output(b2_out, output_bytes=out_bytes, dtype=dtype, canary_bytes=canary_bytes)
                                c2_v = verify_guarded_output(c2_out, output_bytes=out_bytes, dtype=dtype, canary_bytes=canary_bytes)
                                if b2_v["ok"] and c2_v["ok"]:
                                    confirmed_unwritten: set[int] = set()
                                    for i in sus_b:
                                        if b2_v["payload"][i * esize : (i + 1) * esize] == p_b[i * esize : (i + 1) * esize]:
                                            confirmed_unwritten.add(i)
                                    for i in sus_c:
                                        if c2_v["payload"][i * esize : (i + 1) * esize] == p_b[i * esize : (i + 1) * esize]:
                                            confirmed_unwritten.add(i)
                                    poison_mask = confirmed_unwritten

                    comp = compare_outputs(
                        b_canary["payload"],
                        c_canary["payload"],
                        dtype=dtype,
                        atol=atol,
                        rtol=rtol,
                        allow_nonfinite=allow_nonfinite,
                        poison_mask_indices=poison_mask,
                    )
                    if not comp.get("bitwise_equal", False):
                        all_bitwise = False
                    if not comp["ok"]:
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

            case_results.append({
                "label": case["label"],
                "kind": case["kind"],
                "shape": shape,
                "ok": case_ok,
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
            })

        if aligned_ok and not odd_ok and cand_bug in ("VALUE_OR_LAYOUT_MISMATCH", "BITWISE_MISMATCH", "UNWRITTEN_OUTPUT_POISON"):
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

    # Pre-pick eligibility: never allow nonfinites; require bit-exact when parity_mode == "bit_exact"
    eligible_for_pick = bool(
        overall_ok
        and (not allow_nonfinite)
        and (all_bitwise if parity_mode == "bit_exact" else True)
    )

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
        "parity_passed": overall_ok,
        "eligible_for_pick": eligible_for_pick,
        "parity_mode": parity_mode,
        "all_bitwise_equal": all_bitwise,
        "bug_category": top_bug_category,
        "tolerance": manifest["tolerance"],
        "canary_bytes_each_side": canary_bytes,
        "device": manifest["device"],
        "device_digest": _canonical_digest(manifest["device"]),
        "workload_digest": manifest["workload_digest"],
        "shapes_digest": _canonical_digest(manifest["cases"]),
        "cases_tested": manifest["cases"],
        "has_aligned_case": any(c["kind"] == "aligned" for c in manifest["cases"]),
        "has_odd_tail_case": any(c["kind"] == "odd_tail" for c in manifest["cases"]),
        "binaries": binaries_map,
        "canonical_manifest": manifest,
        "manifest_sha256": manifest_sha256,
        "variants": variant_reports,
    }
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
) -> tuple[bool, list[str]]:
    """Verify full receipt integrity and exact canonical manifest agreement (rehashes all on-disk files)."""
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
    if require_pick_eligible and receipt.get("eligible_for_pick") is not True:
        errors.append("diff receipt is not eligible_for_pick (e.g., diagnostic non-finite or non-bit-exact mode)")
    if not receipt.get("has_aligned_case") or not receipt.get("has_odd_tail_case"):
        errors.append("diff receipt missing required aligned and/or odd-tail cases")

    # Rebuild canonical manifest from CURRENT spec and rehash ALL on-disk binaries & runner scripts!
    try:
        current_manifest = build_canonical_spec_manifest(spec, device=device)
    except (ValueError, FileNotFoundError) as exc:
        errors.append(f"current spec invalid or artifact unreadable: {exc}")
        return False, errors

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

    return len(errors) == 0, errors
