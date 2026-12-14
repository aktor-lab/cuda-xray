"""CUDA and Nsight toolchain auto-discovery and A/B toolchain provenance verification.

Discovers nvcc, ptxas, cuobjdump, optional nvdisasm, ncu, and nsys across PATH,
CUDA_HOME/CUDA_PATH, /usr/local/cuda/bin, /opt/nvidia/nsight-compute/*/ncu, and
/opt/nvidia/nsight-systems/*/{nsys,bin/nsys,target-linux-*/nsys}.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from .chip_profiles import normalize_arch

TOOLCHAIN_SCHEMA = "cuda-xray-toolchain/1"
COMPARE_FIELDS = ("cuda_version", "cxx_id", "cxx_version", "sm_arch")
REQUIRED_MATCH_FIELDS = ("sm_arch",)
_RE_NVCC = re.compile(r"release\s+(\d+\.\d+),\s*V(\d+(?:\.\d+)+)", re.IGNORECASE)
_RE_VER = re.compile(r"(\d+(?:\.\d+)+)")

RunFn = Callable[[list[str]], "tuple[int, str]"]


class ToolchainMismatchError(RuntimeError):
    """Raised when A/B benchmark arms were compiled with mismatched or unverified toolchains."""


def _default_run(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _version_sort_key(path: Path) -> tuple[tuple[int, ...], str]:
    """Sort versioned install directories newest-first (e.g. 2025.5.2 > 2025.4.1)."""
    nums: list[int] = []
    for part in path.parts:
        for m in re.finditer(r"\d+", part):
            nums.append(int(m.group(0)))
    return (tuple(nums), str(path))


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def discover_cuda_bin_dirs(
    *,
    env: dict[str, str] | None = None,
    extra_dirs: Sequence[str | Path] = (),
) -> list[Path]:
    """Return ordered candidate CUDA bin directories."""
    e = os.environ if env is None else env
    candidates: list[Path] = []
    for d in extra_dirs:
        candidates.append(Path(d))
    for var in ("CUDA_HOME", "CUDA_PATH"):
        val = e.get(var)
        if val:
            candidates.append(Path(val) / "bin")
    candidates.append(Path("/usr/local/cuda/bin"))
    usr_local = Path("/usr/local")
    if usr_local.is_dir():
        cuda_vers = sorted(
            (p / "bin" for p in usr_local.glob("cuda-*") if (p / "bin").is_dir()),
            key=_version_sort_key,
            reverse=True,
        )
        candidates.extend(cuda_vers)
    dedup: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        s = str(p)
        if s not in seen:
            seen.add(s)
            dedup.append(p)
    return dedup


def discover_cuda_tool(
    name: str,
    *,
    explicit: str | Path | None = None,
    env: dict[str, str] | None = None,
    extra_dirs: Sequence[str | Path] = (),
) -> str | None:
    """Locate a CUDA binary (nvcc, ptxas, cuobjdump, nvdisasm) via explicit path, PATH, or /usr/local/cuda/bin."""
    if explicit:
        p = Path(explicit)
        return str(p) if _is_executable_file(p) else None
    e = os.environ if env is None else env
    if name == "nvdisasm" and e.get("NVDISASM_PATH"):
        p = Path(e["NVDISASM_PATH"])
        if _is_executable_file(p):
            return str(p)
        if _is_executable_file(p / "nvdisasm"):
            return str(p / "nvdisasm")
    found = shutil.which(name, path=e.get("PATH"))
    if found:
        return found
    for d in discover_cuda_bin_dirs(env=e, extra_dirs=extra_dirs):
        cand = d / name
        if _is_executable_file(cand):
            return str(cand)
    return None


def discover_ncu(
    *,
    explicit: str | Path | None = None,
    env: dict[str, str] | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
) -> str | None:
    """Auto-discover Nsight Compute (`ncu`) in explicit path, PATH, or /opt/nvidia/nsight-compute/*/ncu."""
    if explicit:
        p = Path(explicit)
        return str(p) if _is_executable_file(p) else None
    e = os.environ if env is None else env
    found = shutil.which("ncu", path=e.get("PATH"))
    if found:
        return found
    nc_root = Path(opt_root) / "nsight-compute"
    if nc_root.is_dir():
        matches = [p for p in nc_root.glob("*/ncu") if _is_executable_file(p)]
        if not matches:
            matches = [p for p in nc_root.glob("*/target/linux-desktop-glibc_*-x64/ncu") if _is_executable_file(p)]
        if matches:
            matches.sort(key=_version_sort_key, reverse=True)
            return str(matches[0])
    return discover_cuda_tool("ncu", env=e)


def discover_nsys(
    *,
    explicit: str | Path | None = None,
    env: dict[str, str] | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
) -> str | None:
    """Auto-discover Nsight Systems (`nsys`) in explicit path, PATH, or /opt/nvidia/nsight-systems/*."""
    if explicit:
        p = Path(explicit)
        return str(p) if _is_executable_file(p) else None
    e = os.environ if env is None else env
    found = shutil.which("nsys", path=e.get("PATH"))
    if found:
        return found
    ns_root = Path(opt_root) / "nsight-systems"
    if ns_root.is_dir():
        patterns = (
            "*/nsys",
            "*/bin/nsys",
            "*/target-linux-*/nsys",
        )
        matches: list[Path] = []
        for pat in patterns:
            for p in ns_root.glob(pat):
                if _is_executable_file(p):
                    matches.append(p)
        if matches:
            matches.sort(key=_version_sort_key, reverse=True)
            return str(matches[0])
    return discover_cuda_tool("nsys", env=e)


def discover_all_tools(
    *,
    env: dict[str, str] | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
) -> dict[str, str | None]:
    """Return discovered paths for all CUDA and Nsight binaries."""
    return {
        "nvcc": discover_cuda_tool("nvcc", env=env),
        "ptxas": discover_cuda_tool("ptxas", env=env),
        "cuobjdump": discover_cuda_tool("cuobjdump", env=env),
        "nvdisasm": discover_cuda_tool("nvdisasm", env=env),
        "ncu": discover_ncu(env=env, opt_root=opt_root),
        "nsys": discover_nsys(env=env, opt_root=opt_root),
    }


def parse_nvcc_version(text: str) -> dict[str, str | None]:
    m = _RE_NVCC.search(text or "")
    if not m:
        return {"cuda_release": None, "cuda_version": None}
    return {"cuda_release": m.group(1), "cuda_version": m.group(2)}


def parse_cxx_version(version_text: str, dump_version: str = "") -> dict[str, str | None]:
    first = (version_text or "").strip().splitlines()[0] if (version_text or "").strip() else ""
    low = first.lower()
    if "clang" in low:
        cxx_id = "Clang"
    elif first:
        cxx_id = "GNU"
    else:
        cxx_id = None
    dm = _RE_VER.search((dump_version or "").strip())
    if dm:
        ver = dm.group(1)
    else:
        vm = None
        for vm in _RE_VER.finditer(first):
            pass
        ver = vm.group(1) if vm else None
    return {"cxx_id": cxx_id, "cxx_version": ver, "cxx_major": ver.split(".")[0] if ver else None}


def detect_toolchain(
    sm_arch: str | None = None,
    *,
    nvcc: str | None = None,
    cxx: str | None = None,
    run_fn: RunFn | None = None,
    env: dict[str, str] | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
) -> dict[str, Any]:
    """Probe nvcc, host C++, and Nsight tool availability (100% CPU-only)."""
    norm_sm_arch = normalize_arch(sm_arch) if sm_arch is not None else None
    run = run_fn or _default_run
    e = os.environ if env is None else env
    tools = discover_all_tools(env=e, opt_root=opt_root)
    nvcc_path = nvcc or tools["nvcc"]
    cxx_path = cxx or e.get("CUDAHOSTCXX") or e.get("CXX") or shutil.which("g++", path=e.get("PATH")) or shutil.which("c++", path=e.get("PATH"))

    nv: dict[str, str | None] = {"cuda_release": None, "cuda_version": None}
    if nvcc_path:
        rc, out = run([nvcc_path, "--version"])
        if rc == 0:
            nv = parse_nvcc_version(out)

    cx: dict[str, str | None] = {"cxx_id": None, "cxx_version": None, "cxx_major": None}
    if cxx_path:
        rc, out = run([cxx_path, "--version"])
        rc2, dump = run([cxx_path, "-dumpfullversion", "-dumpversion"])
        if rc == 0:
            cx = parse_cxx_version(out, dump if rc2 == 0 else "")

    return {
        "schema": TOOLCHAIN_SCHEMA,
        "nvcc": nvcc_path,
        "cuda_release": nv["cuda_release"],
        "cuda_version": nv["cuda_version"],
        "cxx": cxx_path,
        "cxx_id": cx["cxx_id"],
        "cxx_version": cx["cxx_version"],
        "cxx_major": cx["cxx_major"],
        "sm_arch": norm_sm_arch,
        "tools": tools,
    }


def _nonempty_str(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    return s if s else None


def compare_toolchains(parent: dict[str, Any], candidate: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Return `(diffs, missing_fields)` across A/B toolchain dicts."""
    diffs: list[dict[str, Any]] = []
    missing: list[str] = []

    # CUDA version (or release fallback) MUST be known on both sides to declare match
    p_cuda = _nonempty_str(parent.get("cuda_version")) or _nonempty_str(parent.get("cuda_release"))
    c_cuda = _nonempty_str(candidate.get("cuda_version")) or _nonempty_str(candidate.get("cuda_release"))
    if p_cuda is None or c_cuda is None:
        missing.append("cuda_version")
    else:
        p_ver = _nonempty_str(parent.get("cuda_version"))
        c_ver = _nonempty_str(candidate.get("cuda_version"))
        if p_ver and c_ver:
            if p_ver != c_ver:
                diffs.append({"field": "cuda_version", "parent": p_ver, "candidate": c_ver})
        elif p_cuda != c_cuda:
            diffs.append({"field": "cuda_release", "parent": p_cuda, "candidate": c_cuda})

    # SM arch MUST be known on both sides AND supported by v0.1.0 (fail closed via normalize_arch)
    p_sm = _nonempty_str(parent.get("sm_arch"))
    c_sm = _nonempty_str(candidate.get("sm_arch"))
    if p_sm is not None:
        p_sm = normalize_arch(p_sm)
    if c_sm is not None:
        c_sm = normalize_arch(c_sm)
    if p_sm is None or c_sm is None:
        missing.append("sm_arch")
    elif p_sm != c_sm:
        diffs.append({"field": "sm_arch", "parent": p_sm, "candidate": c_sm})

    # Host C++ fields & build flags: flag mismatch whenever present on either side, or one-sided absence
    for field in ("cxx_id", "cxx_version", "flags"):
        a = parent.get(field)
        b = candidate.get(field)
        a_norm = _nonempty_str(a) if not isinstance(a, (list, tuple)) else [str(x) for x in a]
        b_norm = _nonempty_str(b) if not isinstance(b, (list, tuple)) else [str(x) for x in b]
        if a_norm is None and b_norm is None:
            continue
        if a_norm != b_norm:
            diffs.append({"field": field, "parent": a_norm, "candidate": b_norm})

    return diffs, missing


def check_ab_toolchains(
    parent_tc: dict[str, Any] | None,
    candidate_tc: dict[str, Any] | None,
    *,
    allow_mismatch: bool = False,
    require_known: bool = True,
) -> dict[str, Any]:
    """Verify A/B arms were compiled with matching, non-empty CUDA/CXX/SM toolchains.

    Never reports `status="match"` when required toolchain metadata (`cuda_version`/`cuda_release`,
    `sm_arch`) is missing or empty on either side.
    """
    res: dict[str, Any] = {
        "ok": False,
        "status": "unknown",
        "allow_mismatch": bool(allow_mismatch),
        "diffs": [],
        "missing_fields": [],
        "message": "",
    }
    if not isinstance(parent_tc, dict) or not isinstance(candidate_tc, dict) or not parent_tc or not candidate_tc:
        res["missing_fields"] = ["cuda_version", "sm_arch"]
        res["message"] = "Toolchain metadata missing or empty on one or both arms; cannot verify A/B build parity."
        res["ok"] = not require_known
        return res

    diffs, missing = compare_toolchains(parent_tc, candidate_tc)
    res["diffs"] = diffs
    res["missing_fields"] = missing

    if diffs:
        detail = "; ".join(f"{d['field']}: parent={d['parent']} vs candidate={d['candidate']}" for d in diffs)
        res["message"] = f"Toolchain mismatch between A/B arms ({detail})."
        if allow_mismatch:
            res["status"] = "mismatch_allowed"
            res["ok"] = True
            return res
        res["status"] = "mismatch"
        res["ok"] = False
        return res

    if missing:
        res["status"] = "unknown"
        res["message"] = f"Incomplete toolchain metadata (missing {', '.join(missing)}); cannot declare match."
        res["ok"] = not require_known
        return res

    res["status"] = "match"
    res["ok"] = True
    res["message"] = "Toolchains match across A/B arms."
    return res


def validate_compare_args(
    compare_parent: str | Path | None,
    compare_candidate: str | Path | None,
) -> tuple[Path, Path] | None:
    """Validate `--compare-parent` and `--compare-candidate` CLI arguments fail-closed.

    Returns ``None`` when neither path is provided (indicating normal toolchain discovery mode),
    returns ``(Path(compare_parent), Path(compare_candidate))`` when both are provided, and
    raises ``ValueError`` if only one of the two compare paths is passed.
    """
    p_str = str(compare_parent).strip() if compare_parent is not None else ""
    c_str = str(compare_candidate).strip() if compare_candidate is not None else ""
    if not p_str and not c_str:
        return None
    if not p_str:
        raise ValueError(
            "Both --compare-parent and --compare-candidate must be provided together; missing --compare-parent."
        )
    if not c_str:
        raise ValueError(
            "Both --compare-parent and --compare-candidate must be provided together; missing --compare-candidate."
        )
    return Path(p_str), Path(c_str)


def compare_toolchain_receipts(
    compare_parent: str | Path | None,
    compare_candidate: str | Path | None,
    *,
    allow_mismatch: bool = False,
    require_known: bool = True,
) -> dict[str, Any]:
    """Load and compare two toolchain JSON receipt files fail-closed (including SM arch validation)."""
    pair = validate_compare_args(compare_parent, compare_candidate)
    if pair is None:
        raise ValueError(
            "Both --compare-parent and --compare-candidate paths are required to compare toolchain receipts."
        )
    parent_path, cand_path = pair
    if not parent_path.is_file():
        raise FileNotFoundError(f"Parent toolchain receipt not found: {parent_path}")
    if not cand_path.is_file():
        raise FileNotFoundError(f"Candidate toolchain receipt not found: {cand_path}")
    try:
        p_tc = json.loads(parent_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in parent toolchain receipt {parent_path}: {exc}") from exc
    try:
        c_tc = json.loads(cand_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in candidate toolchain receipt {cand_path}: {exc}") from exc
    if not isinstance(p_tc, dict):
        raise ValueError(f"Parent toolchain receipt must be a JSON object: {parent_path}")
    if not isinstance(c_tc, dict):
        raise ValueError(f"Candidate toolchain receipt must be a JSON object: {cand_path}")
    return check_ab_toolchains(
        p_tc,
        c_tc,
        allow_mismatch=allow_mismatch,
        require_known=require_known,
    )
