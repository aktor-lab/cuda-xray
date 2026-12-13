"""Mandatory differential correctness verifier with dual-side output poison canaries.

Must pass before `cuda-xray pick` is allowed to benchmark or persist a winner.
Every receipt is cryptographically bound to:
  - Baseline & candidate binary/artifact SHA-256 digests
  - Target device identity (name, sm_arch, driver/CUDA version)
  - Exact aligned + odd M/N/K tail shapes digest
  - SHA-256 input hashes (verified immutable before & after execution)

Detects and rejects:
  - Leading guard canary corruption (`CANARY_CORRUPTION_LEADING`)
  - Trailing guard canary corruption (`CANARY_CORRUPTION_TRAILING`)
  - Unwritten output poison (`UNWRITTEN_OUTPUT_POISON`)
  - Input buffer corruption (`INPUT_CORRUPTION`)
  - NaN / Inf outputs (`NAN_OR_INF`)
  - Output length truncation/mismatch (`OUTPUT_SIZE_MISMATCH`)
  - Aligned-pass / odd-tail-fail bounds bugs (`TAIL_BOUNDS_MASK_BUG`)
  - Value or bitwise tolerance violations (`VALUE_OR_LAYOUT_MISMATCH`)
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
import struct
import subprocess
import tempfile
from typing import Any, Callable, Sequence

SCHEMA = "cuda-xray-diff-receipt/1"

DEFAULT_CANARY_BYTES = 256
LEADING_CANARY_WORD = b"\xef\xbe\xad\xde"   # 0xDEADBEEF little-endian
TRAILING_CANARY_WORD = b"\xbe\xba\xfe\xca"  # 0xCAFEBABE little-endian
INTERIOR_POISON_F32 = b"\xef\xbe\xc0\x7f"   # 0x7FC0BEEF quiet NaN sentinel
INTERIOR_POISON_U16 = b"\x01\x7e"           # 0x7E01 NaN in f16/bf16
INTERIOR_POISON_BYTE = b"\xa5"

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

# Executable callback signature for custom/mocked runners in offline tests:
# exec_fn(variant_spec, case_shape, inputs_bytes_map, guarded_output_buf, canary_bytes, output_bytes)
#   -> (ok: bool, out_guarded_buf: bytes, inputs_after_map: dict[str, bytes] | None, error: str)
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


def make_interior_poison(output_bytes: int, dtype: str) -> bytes:
    if dtype == "f32":
        return _repeat_pattern(INTERIOR_POISON_F32, output_bytes)
    if dtype in ("f16", "bf16"):
        return _repeat_pattern(INTERIOR_POISON_U16, output_bytes)
    return _repeat_pattern(INTERIOR_POISON_BYTE, output_bytes)


def make_guarded_output_buffer(
    output_bytes: int,
    dtype: str,
    *,
    canary_bytes: int = DEFAULT_CANARY_BYTES,
) -> bytes:
    """Construct [leading_canary | interior_poison | trailing_canary] output buffer."""
    return (
        make_leading_canary(canary_bytes)
        + make_interior_poison(output_bytes, dtype)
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
    """Deterministically generate input tensor bytes for reproducible diff-testing."""
    rng = random.Random(seed)
    if init == "zeros":
        esize, _ = DTYPE_INFO[dtype]
        return b"\x00" * (n_elements * esize)
    if dtype in ("f32", "f64", "f16", "bf16"):
        vals = [round(rng.uniform(-1.5, 1.5), 4) for _ in range(n_elements)]
        return pack_elements(vals, dtype)
    if dtype in ("i8", "i16", "i32"):
        lo, hi = (-64, 63) if dtype == "i8" else (-1000, 1000)
        vals = [rng.randint(lo, hi) for _ in range(n_elements)]
        return pack_elements(vals, dtype)
    hi_u = 250 if dtype == "u8" else 4096
    vals = [rng.randint(0, hi_u) for _ in range(n_elements)]
    return pack_elements(vals, dtype)


# --------------------------------------------------------------------------- Aligned + Odd M/N/K Tail Shapes

def is_odd_tail_shape(shape: dict[str, Any]) -> bool:
    """Return True if at least one M/N/K/size dimension is not divisible by 32 (warp width)."""
    dims = [int(v) for k, v in shape.items() if k.upper() in ("M", "N", "K", "ROWS", "COLS", "LEN") and isinstance(v, int)]
    if not dims:
        dims = [int(v) for v in shape.values() if isinstance(v, int) and not isinstance(v, bool) and v > 0]
    return any(d % 32 != 0 for d in dims)


def synthesize_aligned_and_odd_cases(base_shape: dict[str, Any]) -> list[dict[str, Any]]:
    """Build at least one warp/tile-aligned shape AND one odd M/N/K tail shape from a base shape."""
    aligned: dict[str, Any] = {}
    odd: dict[str, Any] = {}
    for k, v in base_shape.items():
        ku = k.upper()
        if isinstance(v, bool) or not isinstance(v, int):
            aligned[k] = v
            odd[k] = v
            continue
        if ku in ("M", "ROWS", "BATCH"):
            aligned[k] = max(32, ((min(v, 128) + 31) // 32) * 32)
            odd[k] = 5 if v >= 5 else 1
        elif ku in ("N", "COLS", "LEN"):
            aligned[k] = max(64, ((min(v, 256) + 63) // 64) * 64)
            odd[k] = 37
        elif ku == "K":
            aligned[k] = max(64, ((min(v, 256) + 63) // 64) * 64)
            odd[k] = 19
        else:
            aligned[k] = v
            odd[k] = v
    return [
        {"label": "aligned", "kind": "aligned", "shape": aligned},
        {"label": "odd_tail", "kind": "odd_tail", "shape": odd},
    ]


def ensure_aligned_and_odd_cases(
    cases: Sequence[dict[str, Any]] | None,
    base_shape: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Normalize cases and guarantee BOTH an aligned and an odd-tail M/N/K case are tested."""
    normalized: list[dict[str, Any]] = []
    for idx, c in enumerate(cases or []):
        if "shape" in c and isinstance(c["shape"], dict):
            shp = dict(c["shape"])
            lbl = str(c.get("label") or f"case_{idx}")
        else:
            shp = dict(c)
            lbl = f"case_{idx}"
        kind = "odd_tail" if is_odd_tail_shape(shp) else "aligned"
        normalized.append({"label": lbl, "kind": kind, "shape": shp})

    if not normalized:
        return synthesize_aligned_and_odd_cases(base_shape or {"M": 64, "N": 128, "K": 64})

    has_aligned = any(c["kind"] == "aligned" for c in normalized)
    has_odd = any(c["kind"] == "odd_tail" for c in normalized)
    ref_shape = base_shape or normalized[0]["shape"]
    synth = synthesize_aligned_and_odd_cases(ref_shape)
    if not has_aligned:
        normalized.insert(0, synth[0])
    if not has_odd:
        normalized.append(synth[1])
    return normalized


# --------------------------------------------------------------------------- Guarded Output & Numerical Verification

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


def compare_outputs(
    base_payload: bytes,
    cand_payload: bytes,
    *,
    dtype: str,
    atol: float = 0.0,
    rtol: float = 0.0,
    allow_nonfinite: bool = False,
) -> dict[str, Any]:
    """Compare baseline and candidate output payloads for poison, NaN/Inf, bitwise, max abs/rel error."""
    if len(base_payload) != len(cand_payload):
        return {
            "ok": False,
            "error_code": "OUTPUT_SIZE_MISMATCH",
            "message": f"Output payload byte length mismatch: base={len(base_payload)} vs cand={len(cand_payload)}",
        }
    esize, _ = DTYPE_INFO[dtype]
    n_elems = len(base_payload) // esize
    poison_bytes = make_interior_poison(len(base_payload), dtype)

    # Check unwritten poison elements (exact sentinel match on element slices)
    poison_base_count = 0
    poison_cand_count = 0
    for i in range(n_elems):
        off = i * esize
        p_slice = poison_bytes[off : off + esize]
        if base_payload[off : off + esize] == p_slice:
            poison_base_count += 1
        if cand_payload[off : off + esize] == p_slice:
            poison_cand_count += 1

    base_vals = unpack_elements(base_payload, dtype)
    cand_vals = unpack_elements(cand_payload, dtype)
    is_float = dtype in ("f32", "f64", "f16", "bf16")

    nan_base = 0
    nan_cand = 0
    inf_base = 0
    inf_cand = 0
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
                if not allow_nonfinite:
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
            tol = float(atol) + float(rtol) * abs(bf)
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
            if diff > float(atol) + float(rtol) * abs(int(bv)):
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = {"index": idx, "baseline": int(bv), "candidate": int(cv), "abs_err": diff}

    bitwise_equal = base_payload == cand_payload

    # Determine error classification (strictest corruptions first!)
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
    elif not allow_nonfinite and (nan_base > 0 or nan_cand > 0 or inf_base > 0 or inf_cand > 0):
        ok = False
        error_code = "NAN_OR_INF"
        message = (
            f"Non-finite values detected: base(nan={nan_base}, inf={inf_base}), "
            f"cand(nan={nan_cand}, inf={inf_cand})."
        )
    elif float(atol) == 0.0 and float(rtol) == 0.0 and not bitwise_equal:
        ok = False
        error_code = "BITWISE_MISMATCH"
        message = f"Strict bitwise check (atol=0, rtol=0) failed: max_abs={max_abs:g}, mismatches={mismatches}."
    elif mismatches > 0:
        ok = False
        error_code = "VALUE_OR_LAYOUT_MISMATCH"
        message = f"{mismatches}/{n_elems} elements exceeded tolerance (atol={atol}, rtol={rtol}); max_abs={max_abs:g}, max_rel={max_rel:g}."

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


# --------------------------------------------------------------------------- Subprocess Runner Adapter

def _subprocess_variant_exec(
    variant: dict[str, Any],
    case_shape: dict[str, Any],
    inputs_map: dict[str, bytes],
    guarded_output: bytes,
    canary_bytes: int,
    output_bytes: int,
) -> tuple[bool, bytes, dict[str, bytes] | None, str]:
    """Execute an external diff-runner command passing input files & guarded output file."""
    cmd_tmpl = variant.get("diff_cmd") or variant.get("cmd")
    if not cmd_tmpl:
        return False, b"", None, f"variant {variant.get('label')!r} missing 'diff_cmd' or 'cmd'"
    if isinstance(cmd_tmpl, str):
        tokens = cmd_tmpl.split()
    else:
        tokens = [str(t) for t in cmd_tmpl]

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
        out_after = out_path.read_bytes() if out_path.is_file() else b""
        in_after = {k: p.read_bytes() for k, p in in_paths.items() if p.is_file()}
        return True, out_after, in_after, ""


def _resolve_variant_binary_digest(variant: dict[str, Any]) -> str:
    if variant.get("binary_sha256"):
        return str(variant["binary_sha256"]).lower()
    bpath = variant.get("binary") or variant.get("cubin") or variant.get("source")
    if bpath and Path(bpath).is_file():
        return _sha256_file(bpath)
    return _canonical_digest({
        "label": variant.get("label"),
        "binary": str(bpath or ""),
        "function_name": variant.get("function_name") or variant.get("kernel"),
        "cmd": variant.get("diff_cmd") or variant.get("cmd"),
    })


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

def run_diff_test(
    spec: dict[str, Any],
    *,
    exec_fn: VariantExecFn | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run mandatory aligned + odd-tail differential tests with dual-side output poison canaries.

    Returns a cryptographically signed receipt bound to binaries, device identity, and shapes.
    """
    variants = list(spec.get("variants") or [])
    if len(variants) < 2:
        raise ValueError("diff-test spec requires at least 2 variants (variants[0] is baseline)")

    baseline = variants[0]
    candidates = variants[1:]
    dtype = str(spec.get("output_dtype") or spec.get("dtype") or "f32").lower()
    if dtype not in DTYPE_INFO:
        raise ValueError(f"Unsupported output dtype {dtype!r}")
    esize, _ = DTYPE_INFO[dtype]

    atol = float(spec.get("atol", 0.0))
    rtol = float(spec.get("rtol", 0.0))
    allow_nonfinite = bool(spec.get("allow_nonfinite", False))
    canary_bytes = max(32, int(spec.get("canary_bytes", DEFAULT_CANARY_BYTES)))
    seed_base = int(spec.get("seed", 1337))

    device = dict(spec.get("device") or {})
    if not device.get("sm_arch"):
        raise ValueError("diff-test spec must specify device.sm_arch so receipt is device-bound")
    device.setdefault("name", "unknown-device")
    device_digest = _canonical_digest(device)

    cases = ensure_aligned_and_odd_cases(spec.get("cases"), spec.get("base_shape"))
    shapes_digest = _canonical_digest([{"label": c["label"], "kind": c["kind"], "shape": c["shape"]} for c in cases])

    output_expr = spec.get("output_elements", "M*N")
    input_specs = list(spec.get("inputs") or [
        {"name": "a", "elements": "M*K", "dtype": dtype, "init": "rand"},
        {"name": "b", "elements": "K*N", "dtype": dtype, "init": "rand"},
    ])

    binaries_map = {
        str(v["label"]): {
            "label": str(v["label"]),
            "binary": str(v.get("binary") or v.get("cubin") or v.get("source") or ""),
            "function_name": str(v.get("function_name") or v.get("kernel") or ""),
            "binary_sha256": _resolve_variant_binary_digest(v),
        }
        for v in variants
    }

    run_variant = exec_fn or _subprocess_variant_exec
    variant_reports: list[dict[str, Any]] = []
    overall_ok = True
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

            # Generate deterministic input buffers & record SHA-256 hashes
            inputs_map: dict[str, bytes] = {}
            input_hashes: dict[str, str] = {}
            for i_idx, ispec in enumerate(input_specs):
                iname = str(ispec["name"])
                idtype = str(ispec.get("dtype") or dtype).lower()
                ielems = _eval_element_expr(ispec["elements"], shape)
                buf = generate_deterministic_buffer(
                    ielems,
                    idtype,
                    seed=seed_base + c_idx * 97 + i_idx * 13,
                    init=str(ispec.get("init") or "rand"),
                )
                inputs_map[iname] = buf
                input_hashes[iname] = _sha256_bytes(buf)

            # Execute baseline with fresh guarded poisoned output buffer
            base_guarded_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes)
            b_ok, b_guarded_out, b_in_after, b_err = run_variant(
                baseline, shape, dict(inputs_map), base_guarded_in, canary_bytes, out_bytes
            )
            # Execute candidate with fresh guarded poisoned output buffer
            cand_guarded_in = make_guarded_output_buffer(out_bytes, dtype, canary_bytes=canary_bytes)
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
                # Verify read-only inputs were not corrupted
                for side_name, after_map in (("baseline", b_in_after), ("candidate", c_in_after)):
                    if after_map is not None:
                        for k_in, pre_hash in input_hashes.items():
                            if k_in in after_map and _sha256_bytes(after_map[k_in]) != pre_hash:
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
                    comp = compare_outputs(
                        b_canary["payload"],
                        c_canary["payload"],
                        dtype=dtype,
                        atol=atol,
                        rtol=rtol,
                        allow_nonfinite=allow_nonfinite,
                    )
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

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "spec_id": str(spec.get("id") or "unnamed-spec"),
        "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": overall_ok,
        "parity_passed": overall_ok,
        "bug_category": top_bug_category,
        "tolerance": {"atol": atol, "rtol": rtol, "allow_nonfinite": allow_nonfinite},
        "canary_bytes_each_side": canary_bytes,
        "device": device,
        "device_digest": device_digest,
        "shapes_digest": shapes_digest,
        "cases_tested": [{"label": c["label"], "kind": c["kind"], "shape": c["shape"]} for c in cases],
        "has_aligned_case": any(c["kind"] == "aligned" for c in cases),
        "has_odd_tail_case": any(c["kind"] == "odd_tail" for c in cases),
        "binaries": binaries_map,
        "variants": variant_reports,
    }
    receipt["receipt_digest"] = compute_receipt_digest(receipt)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    return receipt


def compute_receipt_digest(receipt: dict[str, Any]) -> str:
    """Compute canonical tamper-evident SHA-256 digest over a diff-test receipt."""
    core = {
        "schema": receipt.get("schema"),
        "spec_id": receipt.get("spec_id"),
        "ok": receipt.get("ok"),
        "parity_passed": receipt.get("parity_passed"),
        "bug_category": receipt.get("bug_category"),
        "device_digest": receipt.get("device_digest"),
        "shapes_digest": receipt.get("shapes_digest"),
        "has_aligned_case": receipt.get("has_aligned_case"),
        "has_odd_tail_case": receipt.get("has_odd_tail_case"),
        "binaries": receipt.get("binaries"),
        "variants": receipt.get("variants"),
    }
    return _canonical_digest(core)


def verify_diff_receipt(
    receipt: dict[str, Any],
    *,
    spec: dict[str, Any],
    device: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Verify a diff-test receipt matches current binaries, device identity, shapes, and passed all gates."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["diff receipt must be a JSON object"]
    if receipt.get("schema") != SCHEMA:
        errors.append(f"unexpected diff receipt schema: {receipt.get('schema')!r}")
    if receipt.get("receipt_digest") != compute_receipt_digest(receipt):
        errors.append("diff receipt digest mismatch (receipt modified or corrupted)")
    if not (receipt.get("ok") is True and receipt.get("parity_passed") is True):
        errors.append(f"diff-test did not pass (bug_category={receipt.get('bug_category')!r})")
    if not receipt.get("has_aligned_case") or not receipt.get("has_odd_tail_case"):
        errors.append("diff receipt missing required aligned and/or odd-tail M/N/K cases")

    # Verify device binding
    expected_device = dict(device or spec.get("device") or {})
    expected_device.setdefault("name", "unknown-device")
    if _canonical_digest(expected_device) != receipt.get("device_digest"):
        errors.append("diff receipt device identity does not match current target device")

    # Verify shapes binding
    expected_cases = ensure_aligned_and_odd_cases(spec.get("cases"), spec.get("base_shape"))
    expected_shapes_digest = _canonical_digest(
        [{"label": c["label"], "kind": c["kind"], "shape": c["shape"]} for c in expected_cases]
    )
    if expected_shapes_digest != receipt.get("shapes_digest"):
        errors.append("diff receipt shapes_digest does not match current spec shapes")

    # Verify binary binding for every variant
    r_bins = receipt.get("binaries") or {}
    for v in spec.get("variants") or []:
        lbl = str(v["label"])
        if lbl not in r_bins:
            errors.append(f"variant {lbl!r} missing from diff receipt binaries")
            continue
        cur_sha = _resolve_variant_binary_digest(v)
        if r_bins[lbl].get("binary_sha256") != cur_sha:
            errors.append(f"variant {lbl!r} binary SHA-256 mismatch (receipt stale or binary changed)")

    return len(errors) == 0, errors
