"""Content-hashed PTX/cubin compilation and PTX module-index caching (`cuda-xray`).

Eliminates repeated 60-120s+ `nvcc` compilations and multi-second full-module
PTX rescans across `analyze`, `verify-sync`, `lean-proof`, and `dev-check`.

100% stdlib, CPU-only (`CUDA_VISIBLE_DEVICES=""`), safe under concurrent access
via atomic temp-file renames, and gracefully no-ops if the cache directory is
unwritable.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

CACHE_SCHEMA = "cuda-xray-ptx-cache/2"
INDEX_SCHEMA = "cuda-xray-ptx-index/2"
CUBIN_META_SCHEMA = "cuda-xray-cubin-meta/2"
CACHE_DIR_ENV = "CUDA_XRAY_CACHE_DIR"

_RE_LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_RE_ANGLE_INCLUDE = re.compile(r'^\s*#\s*include\s*<([^>]+)>', re.MULTILINE)
_NVCC_VERSION_CACHE: dict[str, tuple[tuple[int, ...], str]] = {}


def get_cache_dir(cache_dir: str | Path | None = None) -> Path | None:
    """Resolve the PTX cache directory (explicit > CUDA_XRAY_CACHE_DIR > ~/.cache/cuda-xray/ptx-cache).

    Returns None when caching is explicitly disabled (`CUDA_XRAY_CACHE_DIR=0|off|none|false`).
    """
    if cache_dir is not None:
        raw = str(cache_dir).strip()
        if raw.lower() in ("", "0", "off", "none", "false"):
            return None
        try:
            return Path(raw).expanduser()
        except RuntimeError:
            return None

    env_val = os.environ.get(CACHE_DIR_ENV)
    if env_val is not None:
        raw = env_val.strip()
        if raw.lower() in ("", "0", "off", "none", "false"):
            return None
        try:
            return Path(raw).expanduser()
        except RuntimeError:
            return None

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
    tmp = None
    try:
        # PID alone collides across threads and stale temp files.
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(data)
        os.replace(tmp, dest)
        return True
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def _atomic_write_text(dest: Path, text: str) -> bool:
    return _atomic_write_bytes(dest, text.encode("utf-8"))


def _nvcc_version_fingerprint(nvcc_bin: str | None) -> str:
    if not nvcc_bin:
        return "no-nvcc"
    path = Path(shutil.which(nvcc_bin) or nvcc_bin).absolute()
    try:
        st = path.stat()
        identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return f"{path}:unavailable"
    cached = _NVCC_VERSION_CACHE.get(str(path))
    if cached is not None and cached[0] == identity:
        return cached[1]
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
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return f"{path}:{identity}:unknown"
    fingerprint = f"{path}:{identity}:{ver}"
    if proc.returncode == 0:
        _NVCC_VERSION_CACHE[str(path)] = (identity, fingerprint)
    return fingerprint


def _include_paths(flags: Sequence[str]) -> list[Path]:
    paths = []
    it = iter(flags)
    for flag in it:
        if flag in ("-I", "--include-path", "-isystem"):
            paths.append(Path(next(it, "")))
        elif flag.startswith(("-I", "--include-path=", "-isystem")):
            prefix = next(p for p in ("-I", "--include-path=", "-isystem") if flag.startswith(p))
            paths.append(Path(flag[len(prefix):]))
    return paths


def _collect_local_headers(src_path: Path, include_dirs: Sequence[str | Path]) -> list[Path]:
    """Follow literal local includes to a fixed point, including cyclic graphs."""
    inc_paths = [Path(d) for d in include_dirs]
    visited = {src_path.absolute()}
    queue = deque([src_path])
    found = []
    while queue:
        cur = queue.popleft()
        try:
            text = cur.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for pattern, dirs in ((_RE_LOCAL_INCLUDE, [cur.parent, *inc_paths]), (_RE_ANGLE_INCLUDE, inc_paths)):
            for match in pattern.finditer(text):
                for base in dirs:
                    candidate = base / match[1]
                    if not candidate.is_file():
                        continue
                    # Stop at the first match even if it was already visited.
                    # Retain the include's parent for relative includes via symlinks.
                    path = Path(os.path.abspath(candidate))
                    if path not in visited:
                        visited.add(path)
                        found.append(path)
                        queue.append(path)
                    break
    return sorted(found)


def compute_cu_cache_key(
    cu_path: Path,
    *,
    arch: str,
    kind: str,
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    nvcc_bin: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Compute a deterministic SHA-256 content key for a `.cu` compilation."""
    h = hashlib.sha256()
    h.update(f"{CACHE_SCHEMA}\0kind={kind}\0arch={arch}\0".encode("utf-8"))
    h.update(f"nvcc={_nvcc_version_fingerprint(nvcc_bin)}\0".encode("utf-8"))
    environ = os.environ if env is None else env
    inputs = {k: environ.get(k) for k in (
        "CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CUDA_HOME", "CUDA_PATH",
        "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN", "SOURCE_DATE_EPOCH",
    )}
    h.update(json.dumps([os.getcwd(), str(cu_path), list(map(str, include_dirs)), list(defines),
                         list(nvcc_flags), inputs], sort_keys=True).encode())
    search = [*include_dirs, *_include_paths(nvcc_flags)]
    for name in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
        if inputs[name]:
            search.extend(inputs[name].split(os.pathsep))
    for file in [cu_path, *_collect_local_headers(cu_path, search)]:
        h.update(os.fsencode(file) + b"\0")
        try:
            h.update(hashlib.sha256(file.read_bytes()).digest())
        except OSError:
            h.update(b"MISSING\0")
    return h.hexdigest()


def _cache_path(cache_dir: str | Path | None, key: str, suffix: str) -> Path | None:
    root = get_cache_dir(cache_dir)
    if root is None or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key):
        return None
    return root / ("index" if suffix == ".index.json" else "compile") / (key + suffix)


def _store_record(path: Path, data: Mapping[str, Any]) -> bool:
    try:
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False
    return _atomic_write_text(path, json.dumps([compute_ptx_sha256(payload), payload]))


def _load_record(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, list) or len(record) != 2:
            return None
        digest, payload = record
        if not isinstance(payload, str) or digest != compute_ptx_sha256(payload):
            return None
        data = json.loads(payload)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def _store_artifact(path: Path | None, data: bytes, log: str) -> Path | None:
    if path is None or not _atomic_write_bytes(path, data):
        return None
    # Publish the log with the digest last. Concurrent writers or an interrupted
    # write can cause a miss but never pair an artifact with a different log.
    if _store_record(path.with_suffix(path.suffix + ".json"),
                     {"sha256": hashlib.sha256(data).hexdigest(), "log": log}):
        return path
    return None


def _lookup_artifact(path: Path | None) -> tuple[bytes, str] | None:
    if path is None:
        return None
    record = _load_record(path.with_suffix(path.suffix + ".json"))
    if record is None or not isinstance(record.get("log"), str):
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != record.get("sha256"):
        return None
    return data, record["log"]


def lookup_cached_ptx(key: str, *, cache_dir: str | Path | None = None) -> tuple[str, str] | None:
    hit = _lookup_artifact(_cache_path(cache_dir, key, ".ptx"))
    if hit:
        try:
            return hit[0].decode("utf-8"), hit[1]
        except UnicodeError:
            pass
    return None


def store_cached_ptx(
    key: str, ptx_text: str, *, ptxas_log: str = "", cache_dir: str | Path | None = None,
) -> Path | None:
    if not ptx_text.strip():
        return None
    return _store_artifact(_cache_path(cache_dir, key, ".ptx"), ptx_text.encode(), ptxas_log)


def lookup_cached_cubin(key: str, *, cache_dir: str | Path | None = None) -> tuple[bytes, str] | None:
    hit = _lookup_artifact(_cache_path(cache_dir, key, ".cubin"))
    return hit if hit and hit[0].startswith(b"\x7fELF") else None


def store_cached_cubin(
    key: str, cubin_bytes: bytes, *, ptxas_log: str = "", cache_dir: str | Path | None = None,
) -> Path | None:
    if not cubin_bytes.startswith(b"\x7fELF"):
        return None
    return _store_artifact(_cache_path(cache_dir, key, ".cubin"), cubin_bytes, ptxas_log)


def lookup_cached_cubin_meta(
    key: str,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return cached parsed cuobjdump ELF + resource-usage metadata for `key`, or None."""
    data = _load_record(_cache_path(cache_dir, key, ".meta.json"))
    if not data or data.get("schema") != CUBIN_META_SCHEMA or data.get("key") != key:
        return None
    elf = data.get("elf_info")
    if not isinstance(elf, dict) or not isinstance(data.get("resource_usage_text"), str):
        return None
    for field in ("regcount_by_fn", "barriers_by_fn"):
        counts = elf.get(field, {})
        if not isinstance(counts, dict) or any(type(n) is not int or n < 0 for n in counts.values()):
            return None
    names = elf.get("text_fns", [])
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        return None
    if elf.get("elf_arch") is not None and not isinstance(elf["elf_arch"], str):
        return None
    return data


def store_cached_cubin_meta(
    key: str,
    meta: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Atomically store parsed cuobjdump ELF + resource-usage metadata alongside `key`."""
    path = _cache_path(cache_dir, key, ".meta.json")
    payload = dict(meta, schema=CUBIN_META_SCHEMA, key=key)
    if path and _store_record(path, payload):
        return path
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
    data = _load_record(_cache_path(cache_dir, ptx_sha256, ".index.json"))
    if data and data.get("schema") == INDEX_SCHEMA and data.get("ptx_sha256") == ptx_sha256:
        return data
    return None


def store_ptx_index(
    ptx_sha256: str,
    index_obj: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Atomically persist a PTX module line-range index JSON."""
    path = _cache_path(cache_dir, ptx_sha256, ".index.json")
    payload = dict(index_obj, schema=INDEX_SCHEMA, ptx_sha256=ptx_sha256)
    if path and _store_record(path, payload):
        return path
    return None
