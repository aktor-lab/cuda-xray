"""Engine-independent CUDA shape capture and replay hooks.

Supports arbitrary CUDA engines via:
  1. LD_PRELOAD interceptor (`native/cuda_xray_capture_hook.c`) capturing `cudaLaunchKernel`
     and `cuLaunchKernel` into JSONL without engine source changes
  2. Header-only C++/CUDA macro (`native/cuda_xray_hook.h`) emitting semantic tensor shapes
     (`M, N, K`, dtypes, grid/block/smem) to `CUDA_XRAY_CAPTURE_OUT`
  3. Direct ingestion of capture JSONL or Nsight Systems launch CSV into a deduplicated,
     portable `cuda-xray-capture/1` manifest
  4. Arbitrary-engine replay (`replay_capture`) substituting `{kernel}`, `{grid}`, `{block}`,
     `{smem}`, `{shapes_json}`, `{M}`, `{N}`, `{K}` into any engine replay command or runner.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from .analyzer import demangle_short_name
from .toolchain import discover_nsys

CAPTURE_SCHEMA = "cuda-xray-capture/1"
REPLAY_SCHEMA = "cuda-xray-replay/1"
NATIVE_DIR = Path(__file__).resolve().parent / "native"

RunnerFn = Callable[[list[str], dict[str, str] | None], "tuple[int, str, str]"]


def _default_run(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", str(exc)


def _norm_dim3(raw: Any, default: tuple[int, int, int] = (1, 1, 1)) -> list[int]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 1:
        vals = [int(x) for x in raw[:3]]
        while len(vals) < 3:
            vals.append(1)
        return vals
    if isinstance(raw, dict):
        return [int(raw.get("x", 1)), int(raw.get("y", 1)), int(raw.get("z", 1))]
    if isinstance(raw, int):
        return [raw, 1, 1]
    return list(default)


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


def normalize_launch_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single captured kernel launch record."""
    kernel = str(raw.get("kernel") or raw.get("name") or raw.get("function") or "").strip()
    if not kernel:
        raise ValueError("capture record missing non-empty 'kernel' name")
    grid = _norm_dim3(raw.get("grid"), (1, 1, 1))
    block = _norm_dim3(raw.get("block") or raw.get("threads"), (128, 1, 1))
    smem = max(0, int(raw.get("shared_mem_bytes") or raw.get("smem_bytes") or raw.get("smem") or 0))
    shapes = dict(raw.get("shapes") or {})
    tensors = list(raw.get("tensors") or [])
    rec = {
        "kernel": kernel,
        "short_name": demangle_short_name(kernel),
        "grid": grid,
        "block": block,
        "shared_mem_bytes": smem,
        "shapes": shapes,
        "tensors": tensors,
        "stream": raw.get("stream"),
        "in_cuda_graph": bool(raw.get("in_cuda_graph", False)),
        "duration_us": float(raw["duration_us"]) if raw.get("duration_us") is not None else None,
    }
    rec["shape_id"] = _shape_signature(rec)
    return rec


def parse_capture_jsonl(text: str, *, kernel_filter: str | None = None) -> list[dict[str, Any]]:
    """Parse JSONL output emitted by `cuda_xray_capture_hook.c` or `cuda_xray_hook.h`."""
    rx = re.compile(kernel_filter, re.IGNORECASE) if kernel_filter else None
    records: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if not isinstance(obj, dict) or not (obj.get("kernel") or obj.get("name") or obj.get("function")):
            continue
        rec = normalize_launch_record(obj)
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
            grouped[sid] = {
                "shape_id": sid,
                "kernel": rec["kernel"],
                "short_name": rec["short_name"],
                "grid": list(rec["grid"]),
                "block": list(rec["block"]),
                "shared_mem_bytes": rec["shared_mem_bytes"],
                "shapes": dict(rec.get("shapes") or {}),
                "tensors": list(rec.get("tensors") or []),
                "call_count": 0,
                "graph_call_count": 0,
                "total_duration_us": 0.0,
                "has_duration": False,
            }
        entry = grouped[sid]
        entry["call_count"] += 1
        if rec.get("in_cuda_graph"):
            entry["graph_call_count"] += 1
        if rec.get("duration_us") is not None:
            entry["total_duration_us"] += float(rec["duration_us"])
            entry["has_duration"] = True

    entries = sorted(grouped.values(), key=lambda e: (e["total_duration_us"], e["call_count"]), reverse=True)
    for e in entries:
        e["total_duration_us"] = round(e["total_duration_us"], 3) if e.pop("has_duration") else None

    shapes_digest = hashlib.sha256(
        json.dumps(
            [{"shape_id": e["shape_id"], "kernel": e["kernel"], "grid": e["grid"], "block": e["block"], "shapes": e["shapes"]}
             for e in entries],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return {
        "schema": CAPTURE_SCHEMA,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": engine,
        "source": source,
        "total_launches": len(records),
        "unique_shapes": len(entries),
        "shapes_digest": shapes_digest,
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
    """Run an arbitrary engine command with `CUDA_XRAY_CAPTURE_OUT` (and optional `LD_PRELOAD`) to capture launch shapes."""
    run_fn = runner or _default_run
    with tempfile.TemporaryDirectory(prefix="cuda_xray_cap_") as tmpdir:
        jsonl_file = Path(capture_jsonl_path) if capture_jsonl_path else (Path(tmpdir) / "launches.jsonl")
        env = dict(os.environ)
        env["CUDA_XRAY_CAPTURE_OUT"] = str(jsonl_file)
        if kernel_filter:
            env["CUDA_XRAY_CAPTURE_FILTER"] = kernel_filter
        if ld_preload:
            prev = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{ld_preload}:{prev}".strip(":")

        rc, stdout, stderr = run_fn(list(cmd), env)
        text = jsonl_file.read_text(encoding="utf-8", errors="replace") if jsonl_file.is_file() else ""
        # Also allow commands that emit JSONL lines prefixed with CUDA_XRAY_CAPTURE: on stdout
        if not text.strip():
            extracted = [
                ln.split("CUDA_XRAY_CAPTURE:", 1)[1].strip()
                for ln in (stdout or "").splitlines()
                if "CUDA_XRAY_CAPTURE:" in ln
            ]
            text = "\n".join(extracted)

    records = parse_capture_jsonl(text, kernel_filter=kernel_filter)
    manifest = aggregate_captures(records, engine=engine, source="command_hook")
    manifest["ok"] = rc == 0 and len(records) > 0
    manifest["command"] = list(cmd)
    manifest["returncode"] = rc
    manifest["nsys_discovered"] = discover_nsys()
    if rc != 0:
        manifest["error"] = (stderr or stdout).strip()[-400:]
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
    """Ingest a pre-recorded capture JSONL file into a `cuda-xray-capture/1` manifest."""
    p = Path(jsonl_path)
    records = parse_capture_jsonl(p.read_text(encoding="utf-8", errors="replace"), kernel_filter=kernel_filter)
    manifest = aggregate_captures(records, engine=engine, source=str(p))
    manifest["ok"] = len(records) > 0
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def replay_capture(
    capture_manifest: dict[str, Any] | Path | str,
    *,
    replay_cmd_template: Sequence[str],
    kernel_filter: str | None = None,
    max_shapes: int | None = None,
    runner: RunnerFn | None = None,
) -> dict[str, Any]:
    """Replay captured shapes through an arbitrary engine command template (no shell injection).

    Each argument token in `replay_cmd_template` supports placeholders:
      `{kernel}`, `{short_name}`, `{shape_id}`, `{grid}`, `{block}`,
      `{gx}`, `{gy}`, `{gz}`, `{bx}`, `{by}`, `{bz}`, `{smem}`, `{shapes_json}`,
      and any scalar key inside `entry["shapes"]` (e.g. `{M}`, `{N}`, `{K}`).
    """
    if isinstance(capture_manifest, (str, Path)):
        manifest = json.loads(Path(capture_manifest).read_text(encoding="utf-8"))
    else:
        manifest = dict(capture_manifest)
    entries = list(manifest.get("entries") or [])
    if kernel_filter:
        rx = re.compile(kernel_filter, re.IGNORECASE)
        entries = [e for e in entries if rx.search(str(e.get("kernel", ""))) or rx.search(str(e.get("short_name", "")))]
    if max_shapes is not None:
        entries = entries[: max(0, int(max_shapes))]

    run_fn = runner or _default_run
    results: list[dict[str, Any]] = []
    all_ok = bool(entries)

    for entry in entries:
        grid = _norm_dim3(entry.get("grid"))
        block = _norm_dim3(entry.get("block"))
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
            "shapes_json": json.dumps(shapes, sort_keys=True, separators=(",", ":")),
        }
        for sk, sv in shapes.items():
            subs[str(sk)] = str(sv)

        cmd: list[str] = []
        for tok in replay_cmd_template:
            rendered = tok
            for k, v in subs.items():
                rendered = rendered.replace("{" + k + "}", v)
            cmd.append(rendered)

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
        ok = rc == 0 and (parsed_json is None or bool(parsed_json.get("ok", True)))
        if not ok:
            all_ok = False
        results.append({
            "shape_id": entry.get("shape_id"),
            "kernel": entry["kernel"],
            "grid": grid,
            "block": block,
            "shapes": shapes,
            "command": cmd,
            "returncode": rc,
            "ok": ok,
            "result": parsed_json,
            "stderr_tail": (stderr or "").strip()[-200:] if rc != 0 else "",
        })

    return {
        "schema": REPLAY_SCHEMA,
        "ok": all_ok,
        "engine": manifest.get("engine", "arbitrary"),
        "shapes_digest": manifest.get("shapes_digest"),
        "replayed_count": len(results),
        "passed_count": sum(1 for r in results if r["ok"]),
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
