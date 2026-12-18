"""Content-hashed PTX/cubin compilation and PTX module-index caching (`cuda-xray`).

Eliminates repeated 60-120s+ `nvcc` compilations and multi-second full-module
PTX rescans across `analyze`, `verify-sync`, `lean-proof`, and `dev-check`.

100% stdlib, CPU-only (`CUDA_VISIBLE_DEVICES=""`), safe under concurrent access
via atomic temp-file renames, and gracefully no-ops if the cache directory is
unwritable.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence

CACHE_SCHEMA = "cuda-xray-ptx-cache/1"
INDEX_SCHEMA = "cuda-xray-ptx-index/1"
CUBIN_META_SCHEMA = "cuda-xray-cubin-meta/1"
CACHE_DIR_ENV = "CUDA_XRAY_CACHE_DIR"

_RE_LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_RE_ANGLE_INCLUDE = re.compile(r'^\s*#\s*include\s*<([^>]+)>', re.MULTILINE)
_NVCC_VERSION_CACHE: dict[str, str] = {}


def get_cache_dir(cache_dir: str | Path | None = None) -> Path | None:
    """Resolve the PTX cache directory (explicit > CUDA_XRAY_CACHE_DIR > ~/.cache/cuda-xray/ptx-cache).

    Returns None when caching is explicitly disabled (`CUDA_XRAY_CACHE_DIR=0|off|none|false`).
    """
    if cache_dir is not None:
        raw = str(cache_dir).strip()
        if raw.lower() in ("", "0", "off", "none", "false"):
            return None
        return Path(raw).expanduser()

    env_val = os.environ.get(CACHE_DIR_ENV)
    if env_val is not None:
        raw = env_val.strip()
        if raw.lower() in ("", "0", "off", "none", "false"):
            return None
        return Path(raw).expanduser()

    try:
        return Path.home() / ".cache" / "cuda-xray" / "ptx-cache"
    except RuntimeError:
        return None


def _ensure_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return True
    except OSError:
        return False


def _atomic_write_bytes(dest: Path, data: bytes) -> bool:
    if not _ensure_dir(dest.parent):
        return False
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return True
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return False


def _atomic_write_text(dest: Path, text: str) -> bool:
    return _atomic_write_bytes(dest, text.encode("utf-8"))


def _nvcc_version_fingerprint(nvcc_bin: str | None) -> str:
    if not nvcc_bin:
        return "no-nvcc"
    cached = _NVCC_VERSION_CACHE.get(nvcc_bin)
    if cached is not None:
        return cached
    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [nvcc_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env=env,
        )
        ver = (proc.stdout or proc.stderr or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        ver = "unknown"
    _NVCC_VERSION_CACHE[nvcc_bin] = ver
    return ver


def _collect_local_headers(
    src_path: Path,
    include_dirs: Sequence[str | Path],
    *,
    max_depth: int = 8,
    max_files: int = 128,
) -> list[Path]:
    """Best-effort discovery of local `#include "..."` (and project `-I` `<...>`) dependencies for cache invalidation."""
    inc_paths = [Path(d) for d in include_dirs]
    search_dirs = [src_path.parent] + inc_paths
    visited: set[Path] = set()
    found: list[Path] = []
    queue: list[tuple[Path, int]] = [(src_path, 0)]

    while queue and len(found) < max_files:
        cur, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        try:
            text = cur.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in _RE_LOCAL_INCLUDE.finditer(text):
            inc_rel = m.group(1)
            for base in [cur.parent] + search_dirs:
                cand = (base / inc_rel).resolve()
                if cand.is_file() and cand not in visited:
                    visited.add(cand)
                    found.append(cand)
                    queue.append((cand, depth + 1))
                    break
        if inc_paths:
            for m in _RE_ANGLE_INCLUDE.finditer(text):
                inc_rel = m.group(1)
                for base in inc_paths:
                    cand = (base / inc_rel).resolve()
                    if cand.is_file() and cand not in visited:
                        visited.add(cand)
                        found.append(cand)
                        queue.append((cand, depth + 1))
                        break
    found.sort()
    return found


def compute_cu_cache_key(
    cu_path: Path,
    *,
    arch: str,
    kind: str,
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    nvcc_bin: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 content key for a `.cu` compilation."""
    h = hashlib.sha256()
    h.update(f"{CACHE_SCHEMA}\0kind={kind}\0arch={arch}\0".encode("utf-8"))
    h.update(f"nvcc={_nvcc_version_fingerprint(nvcc_bin)}\0".encode("utf-8"))
    for d in include_dirs:
        h.update(f"I:{d}\0".encode("utf-8"))
    for dfn in defines:
        h.update(f"D:{dfn}\0".encode("utf-8"))
    for fl in nvcc_flags:
        h.update(f"F:{fl}\0".encode("utf-8"))
    try:
        h.update(b"SRC:")
        h.update(cu_path.read_bytes())
        h.update(b"\0")
    except OSError:
        h.update(f"MISSING:{cu_path}\0".encode("utf-8"))

    for hdr in _collect_local_headers(cu_path, include_dirs):
        try:
            h.update(f"HDR:{hdr.name}:".encode("utf-8"))
            h.update(hdr.read_bytes())
            h.update(b"\0")
        except OSError:
            continue
    return h.hexdigest()


def lookup_cached_ptx(
    key: str,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[str, str] | None:
    """Return `(ptx_text, ptxas_log)` on cache hit, or None on miss."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    ptx_file = cdir / "compile" / f"{key}.ptx"
    if not ptx_file.is_file():
        return None
    log_file = cdir / "compile" / f"{key}.ptxas.log"
    try:
        ptx_text = ptx_file.read_text(encoding="utf-8", errors="replace")
        ptxas_log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
        if ptx_text.strip():
            return ptx_text, ptxas_log
    except OSError:
        return None
    return None


def store_cached_ptx(
    key: str,
    ptx_text: str,
    *,
    ptxas_log: str = "",
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Store compiled PTX (+ optional ptxas log) atomically under `key`."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    ptx_file = cdir / "compile" / f"{key}.ptx"
    if _atomic_write_text(ptx_file, ptx_text):
        if ptxas_log:
            _atomic_write_text(cdir / "compile" / f"{key}.ptxas.log", ptxas_log)
        return ptx_file
    return None


def lookup_cached_cubin(
    key: str,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[bytes, str] | None:
    """Return `(cubin_bytes, ptxas_log)` on cache hit, or None on miss."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    cubin_file = cdir / "compile" / f"{key}.cubin"
    if not cubin_file.is_file():
        return None
    log_file = cdir / "compile" / f"{key}.ptxas.log"
    try:
        cubin_bytes = cubin_file.read_bytes()
        ptxas_log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
        if cubin_bytes.startswith(b"\x7fELF"):
            return cubin_bytes, ptxas_log
    except OSError:
        return None
    return None


def store_cached_cubin(
    key: str,
    cubin_bytes: bytes,
    *,
    ptxas_log: str = "",
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Store compiled cubin (+ ptxas -v log) atomically under `key`."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None or not cubin_bytes.startswith(b"\x7fELF"):
        return None
    cubin_file = cdir / "compile" / f"{key}.cubin"
    if _atomic_write_bytes(cubin_file, cubin_bytes):
        _atomic_write_text(cdir / "compile" / f"{key}.ptxas.log", ptxas_log)
        return cubin_file
    return None


def lookup_cached_cubin_meta(
    key: str,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return cached parsed cuobjdump ELF + resource-usage metadata for `key`, or None."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    meta_file = cdir / "compile" / f"{key}.meta.json"
    if not meta_file.is_file():
        return None
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == CUBIN_META_SCHEMA and data.get("key") == key:
            return data
    except (OSError, ValueError):
        return None
    return None


def store_cached_cubin_meta(
    key: str,
    meta: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Atomically store parsed cuobjdump ELF + resource-usage metadata alongside `key`."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    meta_file = cdir / "compile" / f"{key}.meta.json"
    payload = dict(meta)
    payload["schema"] = CUBIN_META_SCHEMA
    payload["key"] = key
    if _atomic_write_text(meta_file, json.dumps(payload, separators=(",", ":"))):
        return meta_file
    return None


# ---------------------------------------------------------------------------
# Content-hashed PTX module index cache (fast slicing of large multi-entry PTX)
# ---------------------------------------------------------------------------

def compute_ptx_sha256(ptx_text: str) -> str:
    return hashlib.sha256(ptx_text.encode("utf-8", errors="replace")).hexdigest()


def lookup_ptx_index(
    ptx_sha256: str,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load cached line-range index for a PTX module if present and schema-valid."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    idx_file = cdir / "index" / f"{ptx_sha256}.index.json"
    if not idx_file.is_file():
        return None
    try:
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == INDEX_SCHEMA and data.get("ptx_sha256") == ptx_sha256:
            return data
    except (OSError, ValueError):
        return None
    return None


def store_ptx_index(
    ptx_sha256: str,
    index_obj: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Atomically persist a PTX module line-range index JSON."""
    cdir = get_cache_dir(cache_dir)
    if cdir is None:
        return None
    idx_file = cdir / "index" / f"{ptx_sha256}.index.json"
    payload = dict(index_obj)
    payload["schema"] = INDEX_SCHEMA
    payload["ptx_sha256"] = ptx_sha256
    if _atomic_write_text(idx_file, json.dumps(payload, separators=(",", ":"))):
        return idx_file
    return None
