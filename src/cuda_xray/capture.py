"""Engine-independent CUDA shape capture and replay hooks.

Supports arbitrary CUDA engines via:
  1. LD_PRELOAD interceptor (`native/cuda_xray_capture_hook.c`) capturing dynamically linked
     `cudaLaunchKernel` (pre-CUDA 13.1 `--cudart=shared` or explicit `cudaLaunchKernel` calls)
     and `cuLaunchKernel` into JSONL (note: CUDA 13.1+ `nvcc --cudart=shared` `<<<...>>>` lowers
     to versioned internal `__cudaLaunchKernel@libcudart.so.13` taking opaque `cudaKernel_t` and
     is UNSUPPORTED by LD_PRELOAD; static `cudart_static` also binds locally outside LD_PRELOAD;
     use Nsight Systems `--from-nsys` / `profile --nsys-sqlite` or `native/cuda_xray_hook.h`)
  2. Header-only C++/CUDA macro (`native/cuda_xray_hook.h`) emitting semantic tensor shapes
     (`M, N, K`, dtypes, grid/block/smem) to `CUDA_XRAY_CAPTURE_OUT`
  3. Direct ingestion of capture JSONL (`--from-jsonl`) OR Nsight Systems `cuda_gpu_trace` CSV
     (`--from-nsys`) into a deduplicated, portable `cuda-xray-capture/1` manifest
  4. Validated arbitrary-engine replay (`replay_capture`) verifying manifest schema/digest,
     rejecting unresolved `{placeholder}` tokens before execution, and distinguishing exit-zero
     command runs from JSON-verified replays.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
from typing import Any, Callable, Optional, Sequence

from .analyzer import demangle_short_name
from .dossier import canonical_kernel_id
from .toolchain import detect_wsl2, discover_nsys, nsys_no_kernel_remediation

CAPTURE_SCHEMA = "cuda-xray-capture/1"
REPLAY_SCHEMA = "cuda-xray-replay/1"
NATIVE_DIR = Path(__file__).resolve().parent / "native"

_RE_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
RunnerFn = Callable[[list[str], Optional[dict[str, str]]], "tuple[int, str, str]"]


def _default_run(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", str(exc)


DYNAMIC_SMEM_KEYS: tuple[str, ...] = (
    "shared_mem_bytes",
    "dynamic_shared_mem_bytes",
    "dynamic_smem_bytes",
    "smem_bytes",
    "dyn_smem_bytes",
    "smem",
    "dyn_smem",
)


def _require_strict_capture_int(val: Any, field: str, *, min_val: int = 0) -> int:
    if val is None or isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"capture record field {field!r} must be an exact integer (got {val!r})")
    if val < min_val:
        raise ValueError(f"capture record field {field!r}={val} must be >= {min_val}")
    return val


def _require_explicit_dim3(raw: Any, field: str) -> list[int]:
    """Strictly parse explicit 3-axis CUDA launch geometry with NO defaults, padding, or float truncation."""
    if isinstance(raw, (list, tuple)):
        if len(raw) != 3:
            raise ValueError(f"capture record {field!r} must have exactly 3 positive integer axes (got {raw!r})")
        return [_require_strict_capture_int(x, f"{field}[{i}]", min_val=1) for i, x in enumerate(raw)]
    if isinstance(raw, dict):
        if not all(k in raw for k in ("x", "y", "z")):
            raise ValueError(f"capture record {field!r} object must specify all 3 keys 'x', 'y', 'z' (got {raw!r})")
        return [_require_strict_capture_int(raw[k], f"{field}.{k}", min_val=1) for k in ("x", "y", "z")]
    raise ValueError(f"capture record missing or invalid explicit 3-axis {field!r}: {raw!r}")


def _reconcile_dynamic_smem(raw: dict[str, Any]) -> int:
    """Require at least one explicit exact-integer dynamic SMEM field and reconcile ALL present aliases."""
    present = [(k, raw[k]) for k in DYNAMIC_SMEM_KEYS if k in raw]
    if not present:
        raise ValueError(
            "capture record missing required explicit dynamic shared memory bytes (e.g. 'shared_mem_bytes')"
        )
    vals: list[tuple[str, int]] = []
    for k, v in present:
        vals.append((k, _require_strict_capture_int(v, k, min_val=0)))
    first_k, first_v = vals[0]
    for k, v in vals[1:]:
        if v != first_v:
            raise ValueError(
                f"capture record conflicting dynamic shared memory aliases: {first_k}={first_v} vs {k}={v}"
            )
    return first_v


def _shape_signature(rec: dict[str, Any]) -> str:
    payload = {
        "kernel": rec["kernel"],
        "grid": rec["grid"],
        "block": rec["block"],
        "shared_mem_bytes": rec["shared_mem_bytes"],
        "shapes": rec.get("shapes") or {},
        "tensors": rec.get("tensors") or [],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def compute_capture_digest(entries: Sequence[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(
            [
                {
                    "shape_id": e.get("shape_id"),
                    "kernel": e.get("kernel"),
                    "grid": e.get("grid"),
                    "block": e.get("block"),
                    "shared_mem_bytes": e.get("shared_mem_bytes"),
                    "shapes": e.get("shapes") or {},
                    "tensors": e.get("tensors") or [],
                }
                for e in entries
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def normalize_launch_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate and normalize a single captured kernel launch record (zero invented geometry or SMEM)."""
    if not isinstance(raw, dict):
        raise ValueError("capture record must be a JSON object")
    raw_k = raw.get("kernel")
    if raw_k is None:
        raw_k = raw.get("name")
    if raw_k is None:
        raw_k = raw.get("function")
    if not isinstance(raw_k, str) or not raw_k.strip():
        raise ValueError("capture record missing non-empty string 'kernel' name")
    kernel = raw_k.strip()

    grid = _require_explicit_dim3(raw.get("grid"), "grid")
    block_present = [(bk, raw[bk]) for bk in ("block", "threads") if bk in raw]
    if not block_present:
        raise ValueError("capture record missing required explicit 3-axis 'block' geometry")
    parsed_blocks = [(bk, _require_explicit_dim3(bv, bk)) for bk, bv in block_present]
    block = parsed_blocks[0][1]
    for bk, bv in parsed_blocks[1:]:
        if bv != block:
            raise ValueError(f"capture record conflicting {parsed_blocks[0][0]}={block} vs {bk}={bv}")

    smem = _reconcile_dynamic_smem(raw)
    raw_shapes = raw.get("shapes")
    if raw_shapes is not None and not isinstance(raw_shapes, dict):
        raise ValueError(f"capture record 'shapes' must be an object (got {type(raw_shapes).__name__})")
    shapes = dict(raw_shapes or {})
    raw_tensors = raw.get("tensors")
    if raw_tensors is not None and not isinstance(raw_tensors, list):
        raise ValueError(f"capture record 'tensors' must be a list (got {type(raw_tensors).__name__})")
    tensors = list(raw_tensors or [])
    rec = {
        "kernel": kernel,
        "short_name": demangle_short_name(kernel),
        "grid": grid,
        "block": block,
        "shared_mem_bytes": smem,
        "static_shared_mem_bytes": raw.get("static_shared_mem_bytes"),
        "dynamic_shared_mem_bytes": smem,
        "static_shared_mem_unit_raw": raw.get("static_shared_mem_unit_raw"),
        "dynamic_shared_mem_unit_raw": raw.get("dynamic_shared_mem_unit_raw"),
        "shapes": shapes,
        "tensors": tensors,
        "stream": raw.get("stream"),
        "device": raw.get("device"),
        "symbol_resolved": raw.get("symbol_resolved", True),
        "semantic_shapes_available": bool(shapes) or bool(raw.get("semantic_shapes_available", False)),
        "in_cuda_graph": raw.get("in_cuda_graph"),
        "duration_us": float(raw["duration_us"]) if raw.get("duration_us") is not None else None,
    }
    rec["shape_id"] = _shape_signature(rec)
    return rec


def parse_capture_jsonl(text: str, *, kernel_filter: str | None = None) -> list[dict[str, Any]]:
    """Strictly parse JSONL output emitted by `cuda_xray_capture_hook.c` or `cuda_xray_hook.h`."""
    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate((text or "").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            obj = json.loads(s)
        except ValueError as exc:
            raise ValueError(f"capture JSONL line {line_no}: malformed JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"capture JSONL line {line_no}: expected JSON object, got {type(obj).__name__}")
        try:
            rec = normalize_launch_record(obj)
        except ValueError as exc:
            raise ValueError(f"capture JSONL line {line_no}: {exc}") from exc
        if rx and not (rx.search(rec["kernel"]) or rx.search(rec["short_name"])):
            continue
        records.append(rec)
    return records


_CSV_SMEM_UNITS: tuple[tuple[str, float, str], ...] = (
    ("(mb)", 1_000_000.0, "MB"),
    ("(mib)", 1024.0 * 1024.0, "MiB"),
    ("(kb)", 1_000.0, "KB"),
    ("(kib)", 1024.0, "KiB"),
    ("(b)", 1.0, "B"),
    ("(bytes)", 1.0, "B"),
)


def parse_nsys_capture_csv(text: str, *, kernel_filter: str | None = None) -> list[dict[str, Any]]:
    """Strictly ingest `nsys stats --report cuda_gpu_trace --format csv` rows without inventing missing dimensions.

    Uses `csv.reader` (never overwriting duplicate headers) and reconciles EVERY recognized launch dimension
    and dynamic/static SMEM column across all supported unit suffixes after unit conversion.
    """
    lines = [ln for ln in (text or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    start_idx: int | None = None
    for idx, ln in enumerate(lines):
        if "," in ln and "start (ns)" in ln.lower() and "name" in ln.lower():
            start_idx = idx
            break
    if start_idx is None:
        return []
    rows_iter = csv.reader(io.StringIO("\n".join(lines[start_idx:])))
    try:
        raw_headers = next(rows_iter)
    except StopIteration:
        return []
    headers = [h.strip() for h in raw_headers]
    col_indices: dict[str, list[int]] = {}
    for c_idx, h in enumerate(headers):
        if h:
            col_indices.setdefault(re.sub(r"\s+", " ", h.lower()), []).append(c_idx)

    req_dim_cols = ("grdx", "grdy", "grdz", "blkx", "blky", "blkz")
    missing_cols = [c for c in req_dim_cols if c not in col_indices]
    if missing_cols:
        raise ValueError(
            f"Nsight Systems CSV missing required explicit launch geometry columns: {', '.join(missing_cols)}"
        )

    def _find_smem_columns(prefixes: Sequence[str]) -> list[tuple[int, str, float, str]]:
        matched: list[tuple[int, str, float, str]] = []
        for c_idx, h in enumerate(headers):
            low = re.sub(r"\s+", " ", h.lower()).strip()
            if not low:
                continue
            for prefix in prefixes:
                if low == prefix or low.startswith(prefix + " ") or low.startswith(prefix + "("):
                    found_unit = False
                    for suffix, scale, unit_lbl in _CSV_SMEM_UNITS:
                        if low == f"{prefix} {suffix}" or low == f"{prefix}{suffix}":
                            matched.append((c_idx, h, scale, unit_lbl))
                            found_unit = True
                            break
                    if not found_unit:
                        raise ValueError(f"Nsight Systems CSV unrecognized SMEM unit column {h!r}")
                    break
        return matched

    stc_cols = _find_smem_columns(("stcsmem",))
    dyn_cols = _find_smem_columns(("dymsmem", "dynsmem"))

    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    records: list[dict[str, Any]] = []

    def _cell(row: Sequence[str], idx: int) -> str:
        return row[idx].strip() if idx < len(row) else ""

    def _first_nonempty(row: Sequence[str], key: str) -> str:
        for idx in col_indices.get(key, []):
            v = _cell(row, idx)
            if v:
                return v
        return ""

    def _strict_csv_pos_int(row: Sequence[str], key: str, row_no: int) -> int:
        idxs = col_indices[key]
        vals: list[tuple[str, int]] = []
        for idx in idxs:
            col = headers[idx]
            raw = _cell(row, idx)
            if not re.fullmatch(r"\d+", raw):
                raise ValueError(
                    f"Nsight Systems CSV row {row_no}: column {col!r} must be an exact positive integer (got {raw!r})"
                )
            val = int(raw)
            if val < 1:
                raise ValueError(f"Nsight Systems CSV row {row_no}: column {col!r}={val} must be >= 1")
            vals.append((col, val))
        first_col, first_val = vals[0]
        for col, val in vals[1:]:
            if val != first_val:
                raise ValueError(
                    f"Nsight Systems CSV row {row_no}: conflicting values for dimension column {key!r}: "
                    f"{first_col}={first_val} vs {col}={val}"
                )
        return first_val

    def _float(row: Sequence[str], key: str) -> float | None:
        raw = _first_nonempty(row, key)
        if not raw:
            return None
        try:
            v = float(raw)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    def _reconcile_csv_smem(
        row: Sequence[str],
        cols: Sequence[tuple[int, str, float, str]],
        *,
        required: bool,
        kind_label: str,
        row_no: int,
    ) -> tuple[int | None, dict[str, Any] | None]:
        if not cols:
            if required:
                raise ValueError(
                    f"Nsight Systems CSV row {row_no}: missing required dynamic shared memory column (DymSMem/DynSMem)"
                )
            return None, None
        parsed: list[tuple[str, int, float, str, str]] = []
        empty_cols: list[str] = []
        for c_idx, col_name, scale, unit_lbl in cols:
            raw_s = _cell(row, c_idx)
            if not raw_s:
                if required:
                    raise ValueError(f"Nsight Systems CSV row {row_no}: empty required column {col_name!r}")
                empty_cols.append(col_name)
                continue
            try:
                val = float(raw_s)
            except ValueError as exc:
                raise ValueError(
                    f"Nsight Systems CSV row {row_no}: invalid numeric value {raw_s!r} in {col_name!r}"
                ) from exc
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Nsight Systems CSV row {row_no}: negative or non-finite SMEM {val!r} in {col_name!r}")
            scaled = val * scale
            if abs(scaled - round(scaled)) > 1e-6:
                raise ValueError(
                    f"Nsight Systems CSV row {row_no}: fractional SMEM byte count {scaled} from {raw_s} {unit_lbl} in {col_name!r}"
                )
            parsed.append((col_name, int(round(scaled)), val, unit_lbl, raw_s))
        if not parsed:
            return None, None
        if empty_cols:
            raise ValueError(
                f"Nsight Systems CSV row {row_no}: conflicting {kind_label} columns "
                f"({parsed[0][0]}={parsed[0][1]} B vs empty {empty_cols[0]!r})"
            )
        first_col, first_b, first_val, first_unit, first_raw = parsed[0]
        for col_name, b_val, _, unit_lbl, raw_s in parsed[1:]:
            if b_val != first_b:
                raise ValueError(
                    f"Nsight Systems CSV row {row_no}: conflicting {kind_label} columns after unit conversion: "
                    f"{first_col}={first_b} B ({first_raw} {first_unit}) vs {col_name}={b_val} B ({raw_s} {unit_lbl})"
                )
        return first_b, {"value": first_val, "unit": first_unit}

    for row_no, row in enumerate(rows_iter, start=1):
        if not any(cell.strip() for cell in row):
            continue
        name = _first_nonempty(row, "name")
        if not name:
            continue
        src_m = _first_nonempty(row, "srcmemkd")
        dst_m = _first_nonempty(row, "dstmemkd")
        if src_m or dst_m or name.lower().startswith(("[cuda memcpy", "[cuda memset")):
            continue
        stc_bytes, stc_raw = _reconcile_csv_smem(
            row, stc_cols, required=False, kind_label="static SMEM", row_no=row_no
        )
        dyn_bytes, dyn_raw = _reconcile_csv_smem(
            row, dyn_cols, required=True, kind_label="dynamic SMEM", row_no=row_no
        )
        assert dyn_bytes is not None
        dur_ns = _float(row, "duration (ns)")
        rec = normalize_launch_record({
            "kernel": name,
            "grid": [
                _strict_csv_pos_int(row, "grdx", row_no),
                _strict_csv_pos_int(row, "grdy", row_no),
                _strict_csv_pos_int(row, "grdz", row_no),
            ],
            "block": [
                _strict_csv_pos_int(row, "blkx", row_no),
                _strict_csv_pos_int(row, "blky", row_no),
                _strict_csv_pos_int(row, "blkz", row_no),
            ],
            # Dynamic launch SMEM is the CUDA launch parameter; static SMEM is retained separately!
            "shared_mem_bytes": dyn_bytes,
            "static_shared_mem_bytes": stc_bytes,
            "dynamic_shared_mem_bytes": dyn_bytes,
            "static_shared_mem_unit_raw": stc_raw,
            "dynamic_shared_mem_unit_raw": dyn_raw,
            "stream": _first_nonempty(row, "strm") or None,
            "device": _first_nonempty(row, "device") or None,
            "duration_us": round(dur_ns / 1000.0, 3) if dur_ns is not None else None,
            "semantic_shapes_available": False,
        })
        if rx and not (rx.search(rec["kernel"]) or rx.search(rec["short_name"])):
            continue
        records.append(rec)
    return records


def aggregate_captures(
    records: Sequence[dict[str, Any]],
    *,
    engine: str = "arbitrary",
    source: str = "hook_jsonl",
) -> dict[str, Any]:
    """Deduplicate raw launch records into a portable `cuda-xray-capture/1` manifest."""
    grouped: dict[str, dict[str, Any]] = {}
    for rec in records:
        sid = rec["shape_id"]
        if sid not in grouped:
            entry_obj: dict[str, Any] = {
                "shape_id": sid,
                "kernel": rec["kernel"],
                "short_name": rec["short_name"],
                "grid": list(rec["grid"]),
                "block": list(rec["block"]),
                "shared_mem_bytes": rec["shared_mem_bytes"],
                "shapes": dict(rec.get("shapes") or {}),
                "tensors": list(rec.get("tensors") or []),
                "symbol_resolved": bool(rec.get("symbol_resolved", True)),
                "semantic_shapes_available": bool(rec.get("semantic_shapes_available", False)),
                "call_count": 0,
                "graph_call_count": 0,
                "total_duration_us": 0.0,
                "has_duration": False,
            }
            if rec.get("static_shared_mem_bytes") is not None:
                entry_obj["static_shared_mem_bytes"] = rec["static_shared_mem_bytes"]
            if rec.get("dynamic_shared_mem_bytes") is not None:
                entry_obj["dynamic_shared_mem_bytes"] = rec["dynamic_shared_mem_bytes"]
            if rec.get("static_shared_mem_unit_raw") is not None:
                entry_obj["static_shared_mem_unit_raw"] = rec["static_shared_mem_unit_raw"]
            if rec.get("dynamic_shared_mem_unit_raw") is not None:
                entry_obj["dynamic_shared_mem_unit_raw"] = rec["dynamic_shared_mem_unit_raw"]
            grouped[sid] = entry_obj
        entry = grouped[sid]
        entry["call_count"] += 1
        if rec.get("in_cuda_graph") is True:
            entry["graph_call_count"] += 1
        if rec.get("duration_us") is not None:
            entry["total_duration_us"] += float(rec["duration_us"])
            entry["has_duration"] = True

    entries = sorted(grouped.values(), key=lambda e: (e["total_duration_us"], e["call_count"]), reverse=True)
    for e in entries:
        e["total_duration_us"] = round(e["total_duration_us"], 3) if e.pop("has_duration") else None

    return {
        "schema": CAPTURE_SCHEMA,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": engine,
        "source": source,
        "total_launches": len(records),
        "unique_shapes": len(entries),
        "shapes_digest": compute_capture_digest(entries),
        "entries": entries,
    }


def capture_from_command(
    cmd: Sequence[str],
    *,
    engine: str = "arbitrary",
    kernel_filter: str | None = None,
    ld_preload: str | Path | None = None,
    capture_jsonl_path: Path | str | None = None,
    out_path: Path | str | None = None,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Run an arbitrary engine command with `CUDA_XRAY_CAPTURE_OUT` (and optional `LD_PRELOAD`) to capture launch shapes.

    Regex filtering (`kernel_filter`) is applied once in Python rather than via literal `strstr` in C.
    """
    run_fn = runner or _default_run
    with tempfile.TemporaryDirectory(prefix="cuda_xray_cap_") as tmpdir:
        # Always isolate capture output to a fresh per-invocation temp file so reused paths
        # can NEVER credit stale launches from earlier runs to an empty command!
        isolated_jsonl = Path(tmpdir) / "launches.jsonl"
        env = dict(os.environ)
        env["CUDA_XRAY_CAPTURE_OUT"] = str(isolated_jsonl)
        env.pop("CUDA_XRAY_CAPTURE_FILTER", None)  # Apply regex filtering once in Python
        if ld_preload:
            prev = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{ld_preload}:{prev}".strip(":")

        rc, stdout, stderr = run_fn(list(cmd), env)
        text = isolated_jsonl.read_text(encoding="utf-8", errors="replace") if isolated_jsonl.is_file() else ""
        if not text.strip():
            extracted = [
                ln.split("CUDA_XRAY_CAPTURE:", 1)[1].strip()
                for ln in (stdout or "").splitlines()
                if "CUDA_XRAY_CAPTURE:" in ln
            ]
            text = "\n".join(extracted)
        if capture_jsonl_path is not None:
            dest = Path(capture_jsonl_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
            tmp_dest.write_text(text, encoding="utf-8")
            os.replace(tmp_dest, dest)

    parse_err: str | None = None
    try:
        records = parse_capture_jsonl(text, kernel_filter=kernel_filter)
    except ValueError as exc:
        records = []
        parse_err = str(exc)
    manifest = aggregate_captures(records, engine=engine, source="command_hook")
    manifest["ok"] = rc == 0 and parse_err is None and len(records) > 0
    if parse_err is not None:
        manifest["shapes_digest"] = None
    manifest["command"] = list(cmd)
    manifest["returncode"] = rc
    manifest["nsys_discovered"] = discover_nsys()
    if ld_preload:
        manifest["interposition_limitations"] = (
            "LD_PRELOAD intercepts dynamically linked cudaLaunchKernel and cuLaunchKernel ONLY; "
            "CUDA 13.1+ shared-runtime `<<<...>>>` launches (`nvcc --cudart=shared`) lower to symbol-versioned "
            "`__cudaLaunchKernel@libcudart.so.13` taking opaque `cudaKernel_t` and are UNSUPPORTED by LD_PRELOAD "
            "(static cudart_static binaries also bypass dynamic interposition). Use Nsight Systems "
            "(`cuda-xray capture --from-nsys` / `cuda-xray profile --nsys-sqlite`) or compile-time "
            "`native/cuda_xray_hook.h` for CUDA 13.1+ and semantic tensor shapes."
        )
    if parse_err is not None:
        manifest["error"] = parse_err
    elif rc != 0:
        manifest["error"] = (stderr or stdout).strip()[-400:]
    elif not records:
        if ld_preload:
            manifest["error"] = (
                "Command succeeded but zero matching kernel launches were captured via LD_PRELOAD. "
                "Note: CUDA 13.1+ shared-runtime `<<<...>>>` (`__cudaLaunchKernel@libcudart.so.13`) and static "
                "`cudart_static` binaries are unsupported by LD_PRELOAD; use Nsight Systems (`--from-nsys` / "
                "`profile --nsys-sqlite`) or `native/cuda_xray_hook.h`."
            )
        else:
            manifest["error"] = "Command succeeded but zero matching kernel launches were captured."
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def capture_from_jsonl_file(
    jsonl_path: Path | str,
    *,
    engine: str = "arbitrary",
    kernel_filter: str | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    p = Path(jsonl_path)
    parse_err: str | None = None
    try:
        records = parse_capture_jsonl(p.read_text(encoding="utf-8", errors="replace"), kernel_filter=kernel_filter)
    except ValueError as exc:
        records = []
        parse_err = str(exc)
    manifest = aggregate_captures(records, engine=engine, source=str(p))
    manifest["ok"] = parse_err is None and len(records) > 0
    if parse_err is not None:
        manifest["shapes_digest"] = None
        manifest["error"] = parse_err
    elif not records:
        manifest["error"] = "Zero matching valid kernel launches found in JSONL capture."
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def capture_from_nsys_csv(
    nsys_csv_path: Path | str,
    *,
    engine: str = "arbitrary",
    kernel_filter: str | None = None,
    out_path: Path | str | None = None,
    is_wsl2: bool | None = None,
) -> dict[str, Any]:
    """Ingest an Nsight Systems `cuda_gpu_trace` CSV export into a `cuda-xray-capture/1` manifest."""
    eff_wsl2 = detect_wsl2()["is_wsl2"] if is_wsl2 is None else bool(is_wsl2)
    p = Path(nsys_csv_path)
    parse_err: str | None = None
    raw_text = p.read_text(encoding="utf-8", errors="replace")
    try:
        records = parse_nsys_capture_csv(raw_text, kernel_filter=kernel_filter)
    except ValueError as exc:
        records = []
        parse_err = str(exc)
    manifest = aggregate_captures(records, engine=engine, source=f"nsys_csv:{p}")
    manifest["ok"] = parse_err is None and len(records) > 0
    if parse_err is not None:
        manifest["shapes_digest"] = None
        manifest["error"] = parse_err
    elif not records:
        unfiltered_empty = True
        if kernel_filter:
            try:
                unfiltered_empty = len(parse_nsys_capture_csv(raw_text, kernel_filter=None)) == 0
            except ValueError:
                unfiltered_empty = True
        if unfiltered_empty:
            manifest["diagnostic_code"] = "nsys_no_kernel_activity"
            manifest["is_wsl2"] = eff_wsl2
            manifest["remediation"] = nsys_no_kernel_remediation(is_wsl2=eff_wsl2)
            manifest["error"] = (
                "No compute kernel launches found in Nsight Systems CSV (nsys_no_kernel_activity)."
                + (" Under WSL2, verify host driver R525+/R545+, /usr/lib/wsl/lib, and CuptiUseRawGpuTimestamps=false, or use native/cuda_xray_hook.h (`CUDA_XRAY_TIME_LAUNCH`) + `capture --from-jsonl`." if eff_wsl2 else "")
            )
        else:
            manifest["error"] = "No matching compute kernel launches found in Nsight Systems CSV."
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_nsys_capture_sqlite(
    sqlite_path: Path | str,
    *,
    kernel_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Read-only Nsight Systems SQLite capture parser joining `CUPTI_ACTIVITY_KIND_KERNEL` with `StringIds`.

    Works on CUDA 13.1+ shared-runtime (`__cudaLaunchKernel@libcudart.so.13`) and statically linked
    `cudart_static` binaries where `LD_PRELOAD` cannot intercept launch symbols. Strictly requires explicit
    3-axis grid/block geometry and `dynamicSharedMemory` (never invents missing dimensions).
    """
    p = Path(sqlite_path).resolve()
    if not p.is_file():
        raise ValueError(f"Nsight Systems SQLite file not found: {p}")

    uri = f"file:{p}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
            raise ValueError(
                f"Nsight Systems SQLite file {p} lacks required CUPTI_ACTIVITY_KIND_KERNEL or StringIds tables."
            )

        k_cols = {r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()}
        req_cols = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ", "dynamicSharedMemory")
        missing_cols = [c for c in req_cols if c not in k_cols]
        if missing_cols:
            raise ValueError(
                f"Nsight Systems SQLite CUPTI_ACTIVITY_KIND_KERNEL missing required columns: {', '.join(missing_cols)}"
            )

        has_mangled = "mangledName" in k_cols
        has_demangled = "demangledName" in k_cols
        has_short = "shortName" in k_cols
        if not (has_mangled or has_demangled or has_short):
            raise ValueError(
                "Nsight Systems SQLite CUPTI_ACTIVITY_KIND_KERNEL lacks mangledName/demangledName/shortName columns."
            )

        sel_m = "s_m.value" if has_mangled else "NULL"
        sel_d = "s_d.value" if has_demangled else "NULL"
        sel_s = "s_s.value" if has_short else "NULL"
        sel_start = "k.start" if "start" in k_cols else "NULL"
        sel_end = 'k."end"' if "end" in k_cols else "NULL"
        sel_stc = "k.staticSharedMemory" if "staticSharedMemory" in k_cols else "NULL"
        sel_strm = "k.streamId" if "streamId" in k_cols else "NULL"
        sel_dev = "k.deviceId" if "deviceId" in k_cols else "NULL"
        has_graph = "graphId" in k_cols
        has_gnode = "graphNodeId" in k_cols
        sel_gid = "k.graphId" if has_graph else "NULL"
        sel_gnode = "k.graphNodeId" if has_gnode else "NULL"

        join_m = "LEFT JOIN StringIds s_m ON k.mangledName = s_m.id" if has_mangled else ""
        join_d = "LEFT JOIN StringIds s_d ON k.demangledName = s_d.id" if has_demangled else ""
        join_s = "LEFT JOIN StringIds s_s ON k.shortName = s_s.id" if has_short else ""
        order_by = "ORDER BY k.start ASC" if "start" in k_cols else ""

        rows = cur.execute(
            f"""
            SELECT {sel_m}, {sel_d}, {sel_s},
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.dynamicSharedMemory, {sel_stc},
                   {sel_start}, {sel_end}, {sel_strm}, {sel_dev},
                   {sel_gid}, {sel_gnode}
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            {join_m}
            {join_d}
            {join_s}
            {order_by}
            """
        ).fetchall()
    finally:
        con.close()

    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    records: list[dict[str, Any]] = []
    for row_no, r in enumerate(rows, start=1):
        mangled = str(r[0] or "").strip()
        demangled = str(r[1] or "").strip()
        short_n = str(r[2] or "").strip()
        kname = mangled or demangled or short_n
        if not kname:
            raise ValueError(f"Nsight Systems SQLite row {row_no}: unresolved empty kernel symbol name.")

        gx, gy, gz = r[3], r[4], r[5]
        bx, by, bz = r[6], r[7], r[8]
        dyn_smem = r[9]
        stc_smem = r[10]
        st_ns, en_ns = r[11], r[12]
        strm = r[13]
        dev = r[14]
        gid, gnode = r[15], r[16]

        dur_us: float | None = None
        if st_ns is not None and en_ns is not None and int(en_ns) > int(st_ns):
            dur_us = round((int(en_ns) - int(st_ns)) / 1000.0, 3)

        in_graph: bool | None = None
        if has_graph or has_gnode:
            in_graph = bool((gid is not None and int(gid) > 0) or (gnode is not None and int(gnode) > 0))

        rec = normalize_launch_record({
            "kernel": kname,
            "grid": [gx, gy, gz],
            "block": [bx, by, bz],
            "shared_mem_bytes": dyn_smem,
            "dynamic_shared_mem_bytes": dyn_smem,
            "static_shared_mem_bytes": int(stc_smem) if stc_smem is not None else None,
            "stream": str(strm) if strm is not None else None,
            "device": str(dev) if dev is not None else None,
            "in_cuda_graph": in_graph,
            "duration_us": dur_us,
            "symbol_resolved": True,
            "semantic_shapes_available": False,
        })
        if mangled:
            rec["mangled_name"] = mangled
        if demangled:
            rec["demangled_name"] = demangled

        if rx and not (
            rx.search(rec["kernel"])
            or rx.search(rec["short_name"])
            or (demangled and rx.search(demangled))
        ):
            continue
        records.append(rec)
    return records


def capture_from_nsys_sqlite(
    sqlite_path: Path | str,
    *,
    engine: str = "arbitrary",
    kernel_filter: str | None = None,
    out_path: Path | str | None = None,
    is_wsl2: bool | None = None,
) -> dict[str, Any]:
    """Ingest an Nsight Systems exported `.sqlite` database into a portable `cuda-xray-capture/1` manifest.

    Preferred over `LD_PRELOAD` for CUDA 13.1+ shared runtime and static `cudart_static` binaries.
    Explicitly marks `capture_scope="shape_only"` and `buffer_digests_captured=False`.
    """
    eff_wsl2 = detect_wsl2()["is_wsl2"] if is_wsl2 is None else bool(is_wsl2)
    p = Path(sqlite_path)
    parse_err: str | None = None
    try:
        records = parse_nsys_capture_sqlite(p, kernel_filter=kernel_filter)
    except (ValueError, sqlite3.Error) as exc:
        records = []
        parse_err = str(exc)

    manifest = aggregate_captures(records, engine=engine, source=f"nsys_sqlite:{p}")
    manifest["ok"] = parse_err is None and len(records) > 0
    manifest["capture_scope"] = "shape_only"
    manifest["buffer_digests_captured"] = False
    manifest["scope_note"] = (
        "Shape-only launch geometry capture from Nsight Systems SQLite (grid, block, shared_mem_bytes, "
        "and lossless mangled kernel identity; works on CUDA 13.1+ and static cudart without LD_PRELOAD). "
        "Does NOT snapshot GPU device buffers or compute tensor buffer digests."
    )
    # Preserve optional mangled/demangled metadata on deduplicated entries without affecting shapes_digest
    if records:
        meta_by_sid: dict[str, tuple[str | None, str | None]] = {}
        for rec in records:
            sid = rec["shape_id"]
            if sid not in meta_by_sid:
                meta_by_sid[sid] = (rec.get("mangled_name"), rec.get("demangled_name"))
        for ent in manifest["entries"]:
            mn, dn = meta_by_sid.get(ent["shape_id"], (None, None))
            if mn:
                ent["mangled_name"] = mn
            if dn:
                ent["demangled_name"] = dn

    if parse_err is not None:
        manifest["shapes_digest"] = None
        manifest["error"] = parse_err
        if "CUPTI_ACTIVITY_KIND_KERNEL" in parse_err and "lacks required" in parse_err:
            manifest["diagnostic_code"] = "nsys_no_kernel_activity"
            manifest["is_wsl2"] = eff_wsl2
            manifest["remediation"] = nsys_no_kernel_remediation(is_wsl2=eff_wsl2)
    elif not records:
        unfiltered_empty = True
        if kernel_filter:
            try:
                unfiltered_empty = len(parse_nsys_capture_sqlite(p, kernel_filter=None)) == 0
            except (ValueError, sqlite3.Error):
                unfiltered_empty = True
        if unfiltered_empty:
            manifest["diagnostic_code"] = "nsys_no_kernel_activity"
            manifest["is_wsl2"] = eff_wsl2
            manifest["remediation"] = nsys_no_kernel_remediation(is_wsl2=eff_wsl2)
            manifest["error"] = (
                "No compute kernel launches found in Nsight Systems SQLite (CUPTI_ACTIVITY_KIND_KERNEL had 0 rows; nsys_no_kernel_activity)."
                + (" Under WSL2, verify Windows host driver R525+/R545+, /usr/lib/wsl/lib, and CuptiUseRawGpuTimestamps=false, or use native/cuda_xray_hook.h (`CUDA_XRAY_TIME_LAUNCH`) + `capture --from-jsonl`." if eff_wsl2 else "")
            )
        else:
            manifest["error"] = "No matching compute kernel launches found in Nsight Systems SQLite."

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_capture_manifest(manifest: Any) -> list[str]:
    """Validate `cuda-xray-capture/1` manifest integrity before replay."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["capture manifest must be a JSON object"]
    if manifest.get("schema") != CAPTURE_SCHEMA:
        errors.append(f"invalid capture schema: expected {CAPTURE_SCHEMA!r}, got {manifest.get('schema')!r}")
    if manifest.get("ok") is False:
        errors.append("capture manifest has ok=false; refusing replay of failed capture")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        errors.append("capture manifest has empty or missing 'entries'")
    else:
        for idx, ent in enumerate(entries):
            if not isinstance(ent, dict) or not str(ent.get("kernel") or "").strip():
                errors.append(f"capture entry[{idx}] must be an object with non-empty 'kernel'")
                continue
            for dim_k in ("grid", "block"):
                dv = ent.get(dim_k)
                if not isinstance(dv, list) or len(dv) != 3 or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in dv):
                    errors.append(f"capture entry[{idx}] invalid explicit 3-axis {dim_k}={dv!r}")
            if "threads" in ent:
                try:
                    thr_v = _require_explicit_dim3(ent["threads"], "threads")
                except ValueError as exc:
                    errors.append(f"capture entry[{idx}] {exc}")
                else:
                    if ent.get("block") != thr_v:
                        errors.append(f"capture entry[{idx}] conflicting block={ent.get('block')!r} vs threads={thr_v!r}")
            smem_v = ent.get("shared_mem_bytes")
            if isinstance(smem_v, bool) or not isinstance(smem_v, int) or smem_v < 0:
                errors.append(f"capture entry[{idx}] invalid shared_mem_bytes={smem_v!r}")
            else:
                # Reconcile all dynamic SMEM aliases present on manifest entry
                for dk in DYNAMIC_SMEM_KEYS:
                    if dk in ent:
                        av = ent[dk]
                        if isinstance(av, bool) or not isinstance(av, int) or av != smem_v:
                            errors.append(f"capture entry[{idx}] conflicting {dk}={av!r} vs shared_mem_bytes={smem_v}")
                try:
                    recomputed_sid = _shape_signature(ent)
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(f"capture entry[{idx}] unable to recompute shape_id: {exc}")
                else:
                    if str(ent.get("shape_id") or "") != recomputed_sid:
                        errors.append(
                            f"capture entry[{idx}] shape_id={ent.get('shape_id')!r} does not match "
                            f"recomputed tensor-inclusive signature {recomputed_sid!r}"
                        )
        expected_digest = compute_capture_digest(entries)
        if manifest.get("shapes_digest") != expected_digest:
            errors.append("capture manifest shapes_digest mismatch (manifest modified or incomplete)")
    return errors


def replay_capture(
    capture_manifest: dict[str, Any] | Path | str,
    *,
    replay_cmd_template: Sequence[str],
    kernel_filter: str | None = None,
    shape_id_filter: str | None = None,
    smem_filter: int | None = None,
    max_shapes: int | None = None,
    require_json_verification: bool = True,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Replay validated captured shapes through an arbitrary engine command template.

    Refuses invalid/failed manifests, refuses unresolved `{placeholder}` tokens before spawning
    any subprocess, and separates `command_exited_zero` from `verified` JSON replay receipts.
    """
    if isinstance(capture_manifest, (str, Path)):
        manifest = json.loads(Path(capture_manifest).read_text(encoding="utf-8"))
    else:
        manifest = dict(capture_manifest)

    manifest_errors = validate_capture_manifest(manifest)
    if manifest_errors:
        return {
            "schema": REPLAY_SCHEMA,
            "ok": False,
            "verified": False,
            "error": "; ".join(manifest_errors),
            "errors": manifest_errors,
            "engine": manifest.get("engine", "arbitrary") if isinstance(manifest, dict) else "arbitrary",
            "shapes_digest": manifest.get("shapes_digest") if isinstance(manifest, dict) else None,
            "replayed_count": 0,
            "passed_count": 0,
            "verified_count": 0,
            "results": [],
        }

    entries = list(manifest.get("entries") or [])
    if kernel_filter:
        rx = re.compile(kernel_filter, re.IGNORECASE)
        entries = [e for e in entries if rx.search(str(e.get("kernel", ""))) or rx.search(str(e.get("short_name", "")))]
    if shape_id_filter is not None:
        sid_target = str(shape_id_filter).strip()
        entries = [e for e in entries if str(e.get("shape_id") or "") == sid_target]
    if smem_filter is not None:
        entries = [e for e in entries if int(e.get("shared_mem_bytes") or 0) == int(smem_filter)]
    if max_shapes is not None:
        entries = entries[: max(0, int(max_shapes))]

    run_fn = runner or _default_run
    results: list[dict[str, Any]] = []
    all_ok = bool(entries)
    all_verified = bool(entries)

    for entry in entries:
        grid = _require_explicit_dim3(entry.get("grid"), "grid")
        block = _require_explicit_dim3(entry.get("block"), "block")
        shapes = dict(entry.get("shapes") or {})
        subs: dict[str, str] = {
            "kernel": str(entry["kernel"]),
            "short_name": str(entry.get("short_name") or demangle_short_name(entry["kernel"])),
            "shape_id": str(entry.get("shape_id") or ""),
            "grid": f"{grid[0]},{grid[1]},{grid[2]}",
            "block": f"{block[0]},{block[1]},{block[2]}",
            "gx": str(grid[0]),
            "gy": str(grid[1]),
            "gz": str(grid[2]),
            "bx": str(block[0]),
            "by": str(block[1]),
            "bz": str(block[2]),
            "smem": str(int(entry.get("shared_mem_bytes") or 0)),
            "shared_mem_bytes": str(int(entry.get("shared_mem_bytes") or 0)),
            "shapes_json": json.dumps(shapes, sort_keys=True, separators=(",", ":")),
            "tensors_json": json.dumps(entry.get("tensors") or [], sort_keys=True, separators=(",", ":")),
        }
        for sk, sv in shapes.items():
            subs[str(sk)] = str(sv)

        cmd: list[str] = []
        unresolved: list[str] = []
        for tok in replay_cmd_template:
            rendered = tok
            for k, v in subs.items():
                rendered = rendered.replace("{" + k + "}", v)
            for m_un in _RE_PLACEHOLDER.finditer(rendered):
                unresolved.append(m_un.group(0))
            cmd.append(rendered)

        if unresolved:
            all_ok = False
            all_verified = False
            results.append({
                "shape_id": entry.get("shape_id"),
                "kernel": entry["kernel"],
                "grid": grid,
                "block": block,
                "shapes": shapes,
                "command": cmd,
                "returncode": None,
                "command_exited_zero": False,
                "verified": False,
                "ok": False,
                "error": f"unresolved template placeholders: {', '.join(sorted(set(unresolved)))}",
                "result": None,
            })
            continue

        rc, stdout, stderr = run_fn(cmd, None)
        parsed_json: dict[str, Any] | None = None
        for ln in reversed((stdout or "").splitlines()):
            s = ln.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        parsed_json = obj
                        break
                except ValueError:
                    continue

        def _strict_int(val: Any) -> int | None:
            if val is None or isinstance(val, bool) or not isinstance(val, int):
                return None
            return val

        def _parse_dim3_receipt(val: Any) -> list[int] | None:
            if isinstance(val, str):
                parts = [p.strip() for p in val.split(",") if p.strip()]
                if len(parts) == 3:
                    try:
                        nums = [int(p) for p in parts]
                        if any(n < 1 for n in nums):
                            return None
                        return nums
                    except ValueError:
                        return None
                return None
            if isinstance(val, (list, tuple)) and len(val) == 3:
                nums: list[int] = []
                for x in val:
                    xi = _strict_int(x)
                    if xi is None or xi < 1:
                        return None
                    nums.append(xi)
                return nums
            if isinstance(val, dict):
                if not all(k in val for k in ("x", "y", "z")):
                    return None
                out_d: list[int] = []
                for k in ("x", "y", "z"):
                    xi = _strict_int(val[k])
                    if xi is None or xi < 1:
                        return None
                    out_d.append(xi)
                return out_d
            return None

        exited_zero = rc == 0
        identity_err: str | None = None
        expected_smem = int(entry.get("shared_mem_bytes") or 0)
        expected_tensors = list(entry.get("tensors") or [])
        if parsed_json is not None and parsed_json.get("ok") is True:
            # Bind JSON verification receipt to FULL lossless kernel identity AND (exact shape_id OR ALL distinguishing
            # launch fields: explicit 3-axis grid, block, shared_mem_bytes, all semantic shapes, and tensors when present),
            # rejecting ANY contradiction or bare short-name collapse across C++ overloads!
            rep_kernel = parsed_json.get("kernel")
            rep_sid = parsed_json.get("shape_id")
            if rep_kernel is None and rep_sid is None:
                identity_err = "replay JSON receipt missing required 'kernel' (or 'shape_id') identity"
            else:
                if rep_kernel is not None:
                    raw_ek = str(entry["kernel"]).strip()
                    raw_rk = str(rep_kernel).strip()
                    if raw_rk != raw_ek and canonical_kernel_id(raw_rk) != canonical_kernel_id(raw_ek):
                        identity_err = (
                            f"replay JSON reported mismatched kernel {rep_kernel!r} "
                            f"(expected full identity {raw_ek!r} / {canonical_kernel_id(raw_ek)!r})"
                        )
                sid_matched = False
                if identity_err is None and rep_sid is not None:
                    if str(rep_sid) != str(entry.get("shape_id")):
                        identity_err = f"replay JSON reported mismatched shape_id {rep_sid!r} (expected {entry.get('shape_id')!r})"
                    else:
                        sid_matched = True

                # Check grid, block/threads, and ALL dynamic SMEM aliases whenever present
                grid_matched = False
                block_matched = False
                smem_matched = False
                if identity_err is None and "grid" in parsed_json:
                    got_g = _parse_dim3_receipt(parsed_json["grid"])
                    if got_g != grid:
                        identity_err = f"replay JSON reported mismatched grid {parsed_json['grid']!r} (expected {grid})"
                    else:
                        grid_matched = True
                if identity_err is None:
                    block_keys = [(bk, parsed_json[bk]) for bk in ("block", "threads") if bk in parsed_json]
                    for bk, bv in block_keys:
                        got_b = _parse_dim3_receipt(bv)
                        if got_b != block:
                            identity_err = f"replay JSON reported mismatched {bk}={bv!r} (expected {block})"
                            break
                    if identity_err is None and block_keys:
                        block_matched = True
                if identity_err is None:
                    smem_keys = [(sk, parsed_json[sk]) for sk in DYNAMIC_SMEM_KEYS if sk in parsed_json]
                    for sk, sv in smem_keys:
                        sv_i = _strict_int(sv)
                        if sv_i is None or sv_i < 0 or sv_i != expected_smem:
                            identity_err = f"replay JSON reported mismatched {sk}={sv!r} (expected {expected_smem})"
                            break
                    if identity_err is None and smem_keys:
                        smem_matched = True

                # Check BOTH top-level AND nested `shapes` dict for contradictions AND completeness!
                nested_shapes = parsed_json.get("shapes")
                if identity_err is None and nested_shapes is not None and not isinstance(nested_shapes, dict):
                    identity_err = f"replay JSON 'shapes' must be an object, got {type(nested_shapes).__name__}"
                if identity_err is None and isinstance(nested_shapes, dict):
                    for nsk, nsv in nested_shapes.items():
                        if nsk in shapes:
                            exp_v = shapes[nsk]
                            if isinstance(exp_v, int) and not isinstance(exp_v, bool):
                                if _strict_int(nsv) != exp_v:
                                    identity_err = f"replay JSON nested shapes[{nsk!r}]={nsv!r} != expected {exp_v!r}"
                                    break
                            elif str(nsv) != str(exp_v):
                                identity_err = f"replay JSON nested shapes[{nsk!r}]={nsv!r} != expected {exp_v!r}"
                                break
                if identity_err is None:
                    for sk, sv in shapes.items():
                        if sk in parsed_json and parsed_json[sk] is not None:
                            if isinstance(sv, int) and not isinstance(sv, bool):
                                if _strict_int(parsed_json[sk]) != sv:
                                    identity_err = f"replay JSON reported {sk}={parsed_json[sk]!r} != expected {sv!r}"
                                    break
                            elif str(parsed_json[sk]) != str(sv):
                                identity_err = f"replay JSON reported {sk}={parsed_json[sk]!r} != expected {sv!r}"
                                break

                # Check `tensors` whenever present (and require match if non-empty in capture record when shape_id omitted)
                tensors_matched = not expected_tensors
                if identity_err is None and "tensors" in parsed_json and parsed_json["tensors"] is not None:
                    if parsed_json["tensors"] != expected_tensors:
                        identity_err = f"replay JSON reported mismatched tensors {parsed_json['tensors']!r} (expected {expected_tensors!r})"
                    else:
                        tensors_matched = True

                # Require EITHER exact matching `shape_id` OR ALL distinguishing launch fields
                # (grid + block + shared_mem_bytes + all semantic shapes + tensors)!
                if identity_err is None and not sid_matched:
                    all_shapes_present = all(
                        (sk in parsed_json and parsed_json[sk] is not None)
                        or (isinstance(nested_shapes, dict) and sk in nested_shapes and nested_shapes[sk] is not None)
                        for sk in shapes
                    )
                    if not (grid_matched and block_matched and smem_matched and all_shapes_present and tensors_matched):
                        identity_err = (
                            "replay JSON receipt incomplete: must provide matching 'shape_id' OR all distinguishing "
                            "launch fields ('grid', 'block', 'shared_mem_bytes', all semantic shapes, and 'tensors' if captured)"
                        )

        verified = exited_zero and (parsed_json is not None and parsed_json.get("ok") is True) and (identity_err is None)
        ok = verified if require_json_verification else (
            exited_zero and (parsed_json is None or (parsed_json.get("ok") is True and identity_err is None))
        )
        if not ok:
            all_ok = False
        if not verified:
            all_verified = False
        results.append({
            "shape_id": entry.get("shape_id"),
            "kernel": entry["kernel"],
            "grid": grid,
            "block": block,
            "shapes": shapes,
            "command": cmd,
            "returncode": rc,
            "command_exited_zero": exited_zero,
            "verified": verified,
            "ok": ok,
            "error": (
                None if ok else (
                    identity_err
                    if identity_err
                    else (
                        "replay command did not emit JSON {\"ok\": true, \"kernel\": ...} verification receipt"
                        if (exited_zero and require_json_verification and not verified)
                        else ((stderr or stdout).strip()[-200:] or f"rc={rc}")
                    )
                )
            ),
            "result": parsed_json,
        })

    return {
        "schema": REPLAY_SCHEMA,
        "ok": all_ok,
        "verified": all_verified,
        "engine": manifest.get("engine", "arbitrary"),
        "shapes_digest": manifest.get("shapes_digest"),
        "replayed_count": len(results),
        "passed_count": sum(1 for r in results if r["ok"]),
        "verified_count": sum(1 for r in results if r["verified"]),
        "results": results,
    }


def compile_capture_hook_so(
    out_so: Path | str,
    *,
    cc: str = "cc",
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Compile `native/cuda_xray_capture_hook.c` into an LD_PRELOAD shared library (CPU-only)."""
    src = NATIVE_DIR / "cuda_xray_capture_hook.c"
    if not src.is_file():
        raise FileNotFoundError(f"Capture hook source missing: {src}")
    out = Path(out_so)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cc, "-O2", "-shared", "-fPIC", str(src), "-o", str(out), "-ldl", "-pthread"]
    run_fn = runner or _default_run
    rc, stdout, stderr = run_fn(cmd, None)
    return {
        "ok": rc == 0 and out.is_file(),
        "command": cmd,
        "output": str(out),
        "returncode": rc,
        "stderr": stderr.strip(),
        "stdout": stdout.strip(),
    }
