"""GPU contention preflight and cross-platform benchmark lockfile coordination.

Provides `metal-xray worker-status` parity for CUDA hosts:
  - Queries active compute applications (`nvidia-smi --query-compute-apps=...`)
  - Queries GPU utilization & VRAM usage (`nvidia-smi --query-gpu=...`)
  - Enforces `CUDA_DEVICE_ORDER=PCI_BUS_ID`
  - Coordinates exclusive benchmark access via a lockfile with stale-PID detection
    and cross-platform locking (POSIX `fcntl` + atomic `O_CREAT | O_EXCL` fallback).
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, Sequence

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]

from .arch_check import inspect_host_uma_diagnostics
from .chip_profiles import resolve_chip_profile
from .telemetry_collector import ensure_pci_bus_id_env

GPU_GUARD_SCHEMA = "cuda-xray-gpu-guard/1"
LOCK_ENV = "CUDA_XRAY_GPU_LOCK"
DEFAULT_LOCK_PATH = "~/.cuda-xray/gpu.lock"
DEFAULT_GUI_MAX_VRAM_MIB = 2048.0
DEFAULT_MAX_GUI_PROC_MIB = DEFAULT_GUI_MAX_VRAM_MIB

KNOWN_GUI_PROCESS_NAMES: frozenset[str] = frozenset({
    # Display servers & Wayland/X11 compositors
    "xorg",
    "xwayland",
    "gnome-shell",
    "kwin_wayland",
    "kwin_x11",
    "sway",
    "hyprland",
    "wayfire",
    "weston",
    "mutter",
    "cinnamon",
    "plasmashell",
    "sddm",
    "gdm",
    "gdm-wayland-session",
    "lightdm",
    "picom",
    "compton",
    "dwm",
    "openbox",
    "xfwm4",
    "river",
    "labwc",
    "niri",
    "cosmic-comp",
    "xdg-desktop-portal",
    "xdg-desktop-portal-gtk",
    "xdg-desktop-portal-kde",
    "xdg-desktop-portal-wlr",
    "xdg-desktop-portal-hyprland",
    # Desktop browsers, WebEngine, generic Electron/Chromium & GPU-accelerated terminals
    "chrome",
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "brave",
    "brave-browser",
    "firefox",
    "firefox-bin",
    "firefox-esr",
    "librewolf",
    "webkitwebprocess",
    "qtwebengineprocess",
    "electron",
    "alacritty",
    "kitty",
    "wezterm-gui",
    "ghostty",
    "foot",
    "konsole",
    "gnome-terminal-server",
    "dwm.exe",
    "explorer.exe",
})

_KNOWN_GUI_PREFIXES: tuple[str, ...] = (
    "xdg-desktop-portal",
    "kwin_",
    "gnome-shell",
    "webkit",
    "qtwebengine",
    "chromium",
    "google-chrome",
    "firefox",
    "cosmic-",
    "electron",
)

_GUI_CMDLINE_MARKERS: tuple[str, ...] = (
    "--type=gpu-process",
)

_COMPUTE_DENY_PREFIXES: tuple[str, ...] = (
    "python",
    "vllm",
    "sglang",
    "llama",
    "ollama",
    "torch",
    "cuda",
    "nccl",
    "nvcc",
    "nsys",
    "ncu",
    "pytest",
    "triton",
    "mpi",
    "ray",
    "deepspeed",
    "accelerate",
)

_INVALID_PATTERN_TOKENS: frozenset[str] = frozenset({"*", ".*", "?", ".+", ".", "/"})


def _process_basename(process_name: str) -> str:
    raw = str(process_name or "").strip()
    if not raw:
        return ""
    # Strip trailing arguments if any, handling both POSIX and Windows separators
    exe = raw.split()[0]
    base = exe.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
    return base


def validate_ignore_process_patterns(patterns: Sequence[str] | None) -> list[str]:
    """Strictly validate repeatable `--ignore-process-pattern` substrings (fail closed on wildcards/empty)."""
    if not patterns:
        return []
    validated: list[str] = []
    for raw in patterns:
        if not isinstance(raw, str):
            raise ValueError(f"ignore_process_pattern must be a string, got {type(raw).__name__}")
        pat = raw.strip()
        if len(pat) < 2:
            raise ValueError(f"ignore_process_pattern must be at least 2 non-whitespace characters, got {raw!r}")
        if "\0" in raw or any(ord(ch) < 32 for ch in raw):
            raise ValueError(f"ignore_process_pattern contains control characters: {raw!r}")
        if pat in _INVALID_PATTERN_TOKENS or set(pat) <= {"*", "?", "."}:
            raise ValueError(f"ignore_process_pattern cannot be a wildcard token: {raw!r}")
        validated.append(pat)
    return validated


def _read_proc_cmdline(pid: int) -> str | None:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()


def classify_gpu_process(process_name: str, *, cmdline: str | None = None) -> str:
    """Classify an observed GPU process as ``'desktop_gui'`` or ``'compute'``."""
    base = _process_basename(process_name)
    if not base:
        return "compute"
    if any(base.startswith(deny) for deny in _COMPUTE_DENY_PREFIXES):
        return "compute"
    if (base in KNOWN_GUI_PROCESS_NAMES) or any(base.startswith(pref) for pref in _KNOWN_GUI_PREFIXES):
        return "desktop_gui"
    combined = f"{process_name or ''} {cmdline or ''}".lower()
    if any(marker in combined for marker in _GUI_CMDLINE_MARKERS):
        return "desktop_gui"
    return "compute"


def _is_valid_gui_memory_within_cap(
    used_memory_mib: float | None,
    max_vram_mib: float,
) -> bool:
    """Return True iff ``used_memory_mib`` is a finite non-negative number within ``max_vram_mib``."""
    if isinstance(used_memory_mib, bool) or not isinstance(used_memory_mib, (int, float)):
        return False
    val = float(used_memory_mib)
    if not math.isfinite(val) or val < 0.0:
        return False
    return val <= float(max_vram_mib)


def is_known_gui_process(
    process_name: str,
    used_memory_mib: float | None,
    *,
    max_vram_mib: float = DEFAULT_GUI_MAX_VRAM_MIB,
    cmdline: str | None = None,
) -> bool:
    """Return True iff `process_name` is a recognized workstation GUI helper with verified finite VRAM <= `max_vram_mib`."""
    if classify_gpu_process(process_name, cmdline=cmdline) != "desktop_gui":
        return False
    return _is_valid_gui_memory_within_cap(used_memory_mib, float(max_vram_mib))

_UNIFIED_GPU_NAME_RE = re.compile(r"\b(?:gb10|grace|jetson|tegra)\b", re.IGNORECASE)
_EXPLICIT_NA_VRAM_TOKENS = frozenset({"[n/a]", "n/a", "[not supported]", "not supported"})
_UNAVAILABLE_IDENTITY_TOKENS = frozenset({
    "",
    "[n/a]",
    "n/a",
    "[not supported]",
    "not supported",
    "unknown",
    "[unknown]",
    "none",
    "null",
    "-",
    "--",
})


def _is_valid_identity_token(raw: str | None) -> bool:
    if not isinstance(raw, str):
        return False
    return raw.strip().lower() not in _UNAVAILABLE_IDENTITY_TOKENS


def _normalize_host_isa(raw: str | None) -> str:
    s = str(raw or "").strip().lower()
    if s in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if s in ("aarch64", "arm64"):
        return "aarch64"
    return s


def _is_unified_memory_gpu_name(name: str | None) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    if _UNIFIED_GPU_NAME_RE.search(name):
        return True
    try:
        prof = resolve_chip_profile(name)
        return bool(prof.unified_memory)
    except ValueError:
        return False


def _is_explicit_na_vram(raw: str) -> bool:
    return raw.strip().lower() in _EXPLICIT_NA_VRAM_TOKENS


def _parse_util_pct(raw: str) -> float | None:
    s = raw.strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    return _parse_float(s)


def resolve_gpu_lock_path(lock_path: Path | str | None = None, *, device_key: str | None = None) -> Path:
    raw = str(lock_path) if lock_path is not None else os.environ.get(LOCK_ENV, DEFAULT_LOCK_PATH)
    p = Path(raw).expanduser().resolve()
    return device_lock_path(p, device_key)


def device_lock_path(p: Path, device_key: str | None) -> Path:
    """Derive a device-specific lock without resolving a remote home locally."""
    if device_key:
        safe = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in str(device_key))
        return p.with_name(f"{p.stem}.{safe}{p.suffix or '.lock'}")
    return p


def is_pid_alive(pid: int) -> bool:
    """Cross-platform check whether process `pid` currently exists."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return int(code.value) == STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return exc.errno == errno.EPERM


def _parse_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NONE", "[NOT SUPPORTED]", "NOT SUPPORTED"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _read_lock_metadata(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {"raw": raw}
    except (OSError, ValueError):
        return {}


def inspect_gpu_lock(
    lock_path: Path | str | None = None,
    *,
    device_key: str | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
    current_pid: int | None = None,
) -> dict[str, Any]:
    """Inspect GPU lockfile state without modifying it, detecting stale PIDs."""
    path = resolve_gpu_lock_path(lock_path, device_key=device_key)
    alive_fn = pid_alive_fn or is_pid_alive
    my_pid = os.getpid() if current_pid is None else int(current_pid)

    if not path.is_file():
        return {
            "lock_path": str(path),
            "exists": False,
            "lock_held": False,
            "lock_held_by_self": False,
            "lock_stale": False,
            "lock_owner": None,
        }

    meta = _read_lock_metadata(path) or {}
    pid = meta.get("pid")
    valid_pid = isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
    if valid_pid:
        alive = bool(alive_fn(pid))
        held_by_self = alive and (pid == my_pid)
        return {
            "lock_path": str(path),
            "exists": True,
            "lock_held": alive,
            "lock_held_by_self": held_by_self,
            "lock_stale": not alive,
            "lock_owner": meta,
        }
    return {
        "lock_path": str(path),
        "exists": True,
        "lock_held": True,
        "lock_held_by_self": False,
        "lock_stale": False,
        "lock_owner": meta,
    }


def acquire_gpu_lock(
    lock_path: Path | str | None = None,
    *,
    device_key: str | None = None,
    holder: str = "cuda-xray",
    timeout_s: float = 0.0,
    poll_s: float = 0.05,
    pid_alive_fn: Callable[[int], bool] | None = None,
    current_pid: int | None = None,
) -> dict[str, Any]:
    """Acquire an exclusive GPU lockfile with automatic stale-PID recovery.

    Returns `{acquired: bool, lock_path: str, stale_recovered: bool, owner: dict | None, error: str | None}`.
    """
    path = resolve_gpu_lock_path(lock_path, device_key=device_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    alive_fn = pid_alive_fn or is_pid_alive
    my_pid = os.getpid() if current_pid is None else int(current_pid)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    stale_recovered = False

    meta = {
        "schema": GPU_GUARD_SCHEMA,
        "pid": my_pid,
        "holder": str(holder),
        "device_key": device_key,
        "acquired_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "acquired_epoch_s": round(time.time(), 6),
    }
    payload = (json.dumps(meta, indent=2) + "\n").encode("utf-8")

    # Optional POSIX sidecar coordination lock to serialize stale-PID cleanup cleanly.
    coord_lock_path = path.with_name(f".{path.name}.coord")

    def _try_once() -> tuple[bool, dict[str, Any] | None, bool]:
        recovered = False
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            state = inspect_gpu_lock(path, pid_alive_fn=alive_fn, current_pid=my_pid)
            if state["lock_stale"]:
                try:
                    path.unlink()
                    recovered = True
                except OSError:
                    return False, state.get("lock_owner"), False
                try:
                    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                except FileExistsError:
                    again = inspect_gpu_lock(path, pid_alive_fn=alive_fn, current_pid=my_pid)
                    return False, again.get("lock_owner"), recovered
            else:
                return False, state.get("lock_owner"), False
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        return True, meta, recovered

    while True:
        if fcntl is not None:
            with coord_lock_path.open("a+", encoding="utf-8") as cfh:
                fcntl.flock(cfh.fileno(), fcntl.LOCK_EX)
                try:
                    ok, owner, rec = _try_once()
                finally:
                    fcntl.flock(cfh.fileno(), fcntl.LOCK_UN)
        else:
            ok, owner, rec = _try_once()
        if rec:
            stale_recovered = True
        if ok:
            return {
                "acquired": True,
                "lock_path": str(path),
                "stale_recovered": stale_recovered,
                "owner": owner,
                "error": None,
            }
        if time.monotonic() >= deadline:
            return {
                "acquired": False,
                "lock_path": str(path),
                "stale_recovered": stale_recovered,
                "owner": owner,
                "error": f"GPU lock already held at {path} by {owner}",
            }
        time.sleep(max(0.005, float(poll_s)))


def release_gpu_lock(
    lock_path: Path | str | None = None,
    *,
    device_key: str | None = None,
    force: bool = False,
    expected_pid: int | None = None,
) -> dict[str, Any]:
    """Release a GPU lockfile if owned by `expected_pid` (default current PID) or `force=True`."""
    path = resolve_gpu_lock_path(lock_path, device_key=device_key)
    my_pid = os.getpid() if expected_pid is None else int(expected_pid)
    if not path.is_file():
        return {"released": False, "lock_path": str(path), "reason": "lock_not_found"}

    meta = _read_lock_metadata(path) or {}
    owner_pid = meta.get("pid")
    if not force and owner_pid is not None and owner_pid != my_pid:
        return {
            "released": False,
            "lock_path": str(path),
            "reason": f"lock owned by pid {owner_pid}, not {my_pid}",
            "owner": meta,
        }
    try:
        path.unlink()
    except FileNotFoundError:
        return {"released": False, "lock_path": str(path), "reason": "lock_not_found"}
    except OSError as exc:
        return {"released": False, "lock_path": str(path), "reason": str(exc)}
    return {"released": True, "lock_path": str(path), "reason": None}


@contextmanager
def gpu_lock(
    lock_path: Path | str | None = None,
    *,
    device_key: str | None = None,
    holder: str = "cuda-xray",
    timeout_s: float = 0.0,
) -> Iterator[dict[str, Any]]:
    """Context manager acquiring and releasing the GPU lockfile."""
    res = acquire_gpu_lock(lock_path, device_key=device_key, holder=holder, timeout_s=timeout_s)
    if not res["acquired"]:
        raise RuntimeError(res.get("error") or f"Failed to acquire GPU lock at {res['lock_path']}")
    try:
        yield res
    finally:
        release_gpu_lock(lock_path, device_key=device_key)


def _default_run(cmd: Sequence[str], *, env: dict[str, str], timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


def validate_reservation_argv(cmd: Sequence[str]) -> list[str]:
    if not isinstance(cmd, (list, tuple)) or not cmd or any(
        not isinstance(arg, str) or not arg.strip() or "\0" in arg for arg in cmd
    ):
        raise ValueError("reservation_check_cmd requires non-empty argv strings")
    return list(cmd)


def _reservation_reason(cmd, timeout, exec_fn, env) -> str | None:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate reservation field")
        return obj

    try:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid reservation timeout")
        proc = exec_fn(validate_reservation_argv(cmd), env=env, timeout=timeout)
        if proc.returncode != 0:
            return f"hook exited with code {proc.returncode}"
        data = json.loads(proc.stdout, object_pairs_hook=unique)
        json.dumps(data, allow_nan=False)
        clear = {"reserved": False, "allowed": True, "safe_to_use": True}
        if not isinstance(data, dict) or not clear.keys() & data.keys():
            return "missing reservation decision"
        for key, expected in clear.items():
            if key in data and data[key] is not expected:
                return f"{key}={data[key]!r} {data.get('reason', '')}".strip()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _memory_pressure(info: dict[str, int]) -> dict[str, Any]:
    """Warn on swap use or less than 1 GiB available. Missing readings stay unknown."""
    result = {}
    for key, raw in (("mem_available_kib", "MemAvailable"), ("swap_total_kib", "SwapTotal"),
                     ("swap_free_kib", "SwapFree")):
        value = info.get(key, info.get(raw))
        result[key] = value if type(value) is int and value >= 0 else None
    available, total, free = result.values()
    used = total - free if total is not None and free is not None and free <= total else None
    result["swap_used_kib"] = used
    warning = bool(used) or (available is not None and available < 1024**2)
    result["memory_pressure_warning"] = warning if warning or None not in (available, used) else None
    result["unavailable_fields"] = [key for key, value in result.items() if value is None]
    return result


def read_host_memory_pressure(read_file_fn=None) -> dict[str, Any]:
    info = {}
    try:
        text = (read_file_fn or Path.read_text)(Path("/proc/meminfo"))
        for line in text.splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[2] == "kB" and fields[1].isdigit():
                info[fields[0].rstrip(":")] = int(fields[1])
    except (OSError, ValueError):
        pass
    return _memory_pressure(info)


def check_gpu_status(
    *,
    device_index: int | None = None,
    device_uuid: str | None = None,
    lock_path: Path | str | None = None,
    device_key: str | None = None,
    max_util_pct: float = 15.0,
    max_mem_used_mib: float | None = None,
    ignore_pids: Sequence[int] | None = None,
    allow_self_lock: bool = True,
    allow_probe_failure: bool = False,
    run_fn: Callable[..., Any] | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
    current_pid: int | None = None,
    reservation_check_cmd: Sequence[str] | None = None,
    reservation_timeout_s: float = 10.0,
    strict_inventory: bool = False,
    mem_info_reader: Callable[[], dict[str, int]] | None = None,
    host_isa: str | None = None,
    allow_gui_procs: bool = False,
    gui_max_vram_mib: float = DEFAULT_GUI_MAX_VRAM_MIB,
    max_gui_proc_mib: float | None = None,
    ignore_process_patterns: Sequence[str] | None = None,
    proc_cmdline_fn: Callable[[int], str | None] | None = None,
    include_host_diagnostics: bool = False,
    host_diagnostics_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Query active GPU compute processes, utilization/VRAM, and lockfile state.

    Returns structured status including `{busy, processes, ignored_gui_procs, lock_held, safe_to_benchmark}`.
    """
    eff_gui_cap = gui_max_vram_mib if max_gui_proc_mib is None else max_gui_proc_mib
    if isinstance(eff_gui_cap, bool) or not isinstance(eff_gui_cap, (int, float)) or not math.isfinite(float(eff_gui_cap)) or float(eff_gui_cap) < 0:
        raise ValueError(f"max_gui_proc_mib must be a finite non-negative number, got {eff_gui_cap!r}")
    validated_patterns = validate_ignore_process_patterns(ignore_process_patterns)
    cmdline_reader = proc_cmdline_fn if proc_cmdline_fn is not None else (_read_proc_cmdline if run_fn is None else None)

    exec_fn = run_fn or _default_run
    env = ensure_pci_bus_id_env()
    smi = shutil.which("nvidia-smi") or "nvidia-smi"
    my_pid = os.getpid() if current_pid is None else int(current_pid)
    ignored = {int(p) for p in (ignore_pids or ())}

    target_selector: list[str] = []
    if device_uuid:
        target_selector = ["-i", str(device_uuid)]
    elif device_index is not None:
        target_selector = ["-i", str(int(device_index))]

    processes: list[dict[str, Any]] = []
    ignored_gui_procs: list[dict[str, Any]] = []
    gpus: list[dict[str, Any]] = []
    probe_errors: list[str] = []

    incomplete = False
    # 1. Query active compute apps
    apps_cmd = [
        smi,
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
        *target_selector,
    ]
    try:
        p_apps = exec_fn(apps_cmd, env=env, timeout=10.0)
        if int(getattr(p_apps, "returncode", 1)) != 0:
            err_txt = (getattr(p_apps, "stderr", "") or getattr(p_apps, "stdout", "")).strip()
            probe_errors.append(f"nvidia-smi compute-apps query failed: {err_txt or f'rc={p_apps.returncode}'}")
        else:
            for line in (getattr(p_apps, "stdout", "") or "").splitlines():
                raw = line.strip()
                if not raw:
                    continue
                parts = [p.strip() for p in raw.split(",")]
                if len(parts) < 2:
                    incomplete = True
                    processes.append({
                        "pid": None,
                        "process_name": raw,
                        "used_memory_mib": None,
                        "process_class": "compute",
                        "incomplete_row": True,
                    })
                    continue
                try:
                    pid_val = int(parts[0])
                except ValueError:
                    incomplete = True
                    processes.append({
                        "pid": None,
                        "process_name": parts[1] or raw,
                        "used_memory_mib": None,
                        "process_class": "compute",
                        "incomplete_row": True,
                    })
                    continue
                pname = parts[1]
                mem_val = _parse_float(parts[2]) if len(parts) >= 3 else None
                row_incomplete = (
                    len(parts) != 3
                    or pid_val <= 0
                    or not pname
                    or mem_val is None
                    or mem_val < 0
                )
                if row_incomplete:
                    incomplete = True
                    if strict_inventory and pid_val in ignored:
                        continue
                if pid_val in ignored:
                    continue
                proc_cmdline = cmdline_reader(pid_val) if (cmdline_reader is not None and pid_val > 0) else None
                proc_class = classify_gpu_process(pname, cmdline=proc_cmdline) if pname else "compute"
                proc_rec: dict[str, Any] = {
                    "pid": pid_val,
                    "process_name": pname or raw,
                    "used_memory_mib": mem_val,
                    "process_class": proc_class,
                }
                if row_incomplete:
                    proc_rec["incomplete_row"] = True
                # Single unified bounded GUI exemption rule: NEVER exempt compute processes,
                # incomplete rows, missing/negative/non-finite VRAM, or VRAM exceeding max_gui_proc_mib.
                gui_eligible = (
                    (not row_incomplete)
                    and proc_class == "desktop_gui"
                    and _is_valid_gui_memory_within_cap(mem_val, float(eff_gui_cap))
                )
                if gui_eligible and allow_gui_procs:
                    ignored_gui_procs.append({
                        **proc_rec,
                        "filter_reason": "allow_gui_procs",
                    })
                    continue
                if gui_eligible and validated_patterns:
                    matched_pat = next(
                        (pat for pat in validated_patterns if pat.lower() in pname.lower()),
                        None,
                    )
                    if matched_pat is not None:
                        ignored_gui_procs.append({
                            **proc_rec,
                            "filter_reason": "ignore_process_pattern",
                            "matched_pattern": matched_pat,
                        })
                        continue
                processes.append(proc_rec)
    except (OSError, subprocess.SubprocessError) as exc:
        probe_errors.append(f"nvidia-smi compute-apps unavailable: {exc}")

    # 2. Query GPU name, utilization & VRAM (supports both 6-column live output and legacy 5-column mocks)
    gpu_cmd = [
        smi,
        "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
        *target_selector,
    ]
    gpu_raw_vram: list[tuple[str, str, bool]] = []
    try:
        p_gpu = exec_fn(gpu_cmd, env=env, timeout=10.0)
        if int(getattr(p_gpu, "returncode", 1)) != 0:
            err_txt = (getattr(p_gpu, "stderr", "") or getattr(p_gpu, "stdout", "")).strip()
            probe_errors.append(f"nvidia-smi gpu query failed: {err_txt or f'rc={p_gpu.returncode}'}")
        else:
            for line in (getattr(p_gpu, "stdout", "") or "").splitlines():
                raw = line.strip()
                if not raw:
                    continue
                parts = [p.strip() for p in raw.split(",")]
                if len(parts) == 6:
                    idx_raw, name_raw, uuid_raw, util_raw, mem_used_raw, mem_total_raw = parts
                    is_six_col = True
                elif len(parts) == 5:
                    idx_raw, uuid_raw, util_raw, mem_used_raw, mem_total_raw = parts
                    name_raw = None
                    is_six_col = False
                else:
                    if strict_inventory:
                        incomplete = True
                    continue
                try:
                    idx_val = int(idx_raw)
                except ValueError:
                    idx_val = -1
                is_unified = (
                    _is_unified_memory_gpu_name(name_raw)
                    if (is_six_col and _is_valid_identity_token(name_raw))
                    else False
                )
                gpu_entry: dict[str, Any] = {
                    "index": idx_val,
                    "uuid": uuid_raw,
                    "utilization_gpu_pct": _parse_util_pct(util_raw),
                    "memory_used_mib": _parse_float(mem_used_raw),
                    "memory_total_mib": _parse_float(mem_total_raw),
                    "memory_model": "unified" if is_unified else "discrete",
                }
                if name_raw is not None:
                    gpu_entry["name"] = name_raw
                gpus.append(gpu_entry)
                gpu_raw_vram.append((mem_used_raw, mem_total_raw, is_six_col))
    except (OSError, subprocess.SubprocessError) as exc:
        probe_errors.append(f"nvidia-smi gpu query unavailable: {exc}")

    if strict_inventory:
        for gpu, (used_raw, total_raw, is_six_col) in zip(gpus, gpu_raw_vram):
            used, total = gpu["memory_used_mib"], gpu["memory_total_mib"]
            util = gpu["utilization_gpu_pct"]
            uuid_ok = _is_valid_identity_token(gpu.get("uuid"))
            name_ok = (not is_six_col) or _is_valid_identity_token(gpu.get("name"))
            unified_na_ok = (
                is_six_col
                and name_ok
                and gpu.get("memory_model") == "unified"
                and used is None
                and total is None
                and _is_explicit_na_vram(used_raw)
                and _is_explicit_na_vram(total_raw)
            )
            vram_valid = unified_na_ok or (
                used is not None and total is not None and total > 0 and 0 <= used <= total
            )
            if (gpu["index"] < 0 or not uuid_ok or not name_ok or util is None or not 0 <= util <= 100
                    or not vram_valid
                    or (device_uuid and gpu["uuid"] != device_uuid)
                    or (device_index is not None and gpu["index"] != device_index)):
                incomplete = True
        if (device_uuid or device_index is not None) and len(gpus) != 1:
            incomplete = True
        if incomplete or not gpus or probe_errors:
            probe_errors.append("STRICT_INVENTORY_INCOMPLETE")

    # 3. Inspect lockfile state
    eff_device_key = device_key or device_uuid or (str(device_index) if device_index is not None else None)
    lock_state = inspect_gpu_lock(
        lock_path,
        device_key=eff_device_key,
        pid_alive_fn=pid_alive_fn,
        current_pid=my_pid,
    )
    lock_held = bool(lock_state["lock_held"])
    lock_blocking = lock_held and not (allow_self_lock and bool(lock_state["lock_held_by_self"]))

    reasons: list[str] = []
    if processes:
        compute_procs = [p for p in processes if p.get("process_class") != "desktop_gui"]
        gui_procs = [p for p in processes if p.get("process_class") == "desktop_gui"]
        if compute_procs:
            names = ", ".join(f"{p['process_name']}(pid={p['pid']})" for p in compute_procs[:5])
            reasons.append(f"ACTIVE_COMPUTE_PROCESSES_DETECTED: Active GPU compute processes detected: {names}")
        if gui_procs:
            names = ", ".join(f"{p['process_name']}(pid={p['pid']})" for p in gui_procs[:5])
            reasons.append(f"DESKTOP_GUI_PROCESSES_DETECTED: Desktop GUI GPU processes detected: {names}")

    for g in gpus:
        util = g.get("utilization_gpu_pct")
        if util is not None and util > float(max_util_pct):
            reasons.append(
                f"GPU {g['index']} ({g['uuid']}) utilization {util:.1f}% > max_util_pct {float(max_util_pct):.1f}%"
            )
        if max_mem_used_mib is not None:
            mem = g.get("memory_used_mib")
            if mem is not None and mem > float(max_mem_used_mib):
                reasons.append(
                    f"GPU {g['index']} ({g['uuid']}) memory used {mem:.1f} MiB > max_mem_used_mib {float(max_mem_used_mib):.1f} MiB"
                )

    if lock_blocking:
        reasons.append(f"GPU lockfile held at {lock_state['lock_path']} by {lock_state.get('lock_owner')}")

    busy = bool(processes) or any(
        (g.get("utilization_gpu_pct") is not None and g["utilization_gpu_pct"] > float(max_util_pct))
        or (
            max_mem_used_mib is not None
            and g.get("memory_used_mib") is not None
            and g["memory_used_mib"] > float(max_mem_used_mib)
        )
        for g in gpus
    )

    if probe_errors and (strict_inventory or not allow_probe_failure):
        reasons.extend(probe_errors)

    extra = {}
    if reservation_check_cmd is not None:
        reason = _reservation_reason(reservation_check_cmd, reservation_timeout_s, exec_fn, env)
        extra.update(reservation_blocked=reason is not None, reservation_reason=reason)
        if reason:
            reasons.append(f"External reservation hook blocked GPU access: {reason}")
    if mem_info_reader is not None:
        try:
            extra.update(_memory_pressure(mem_info_reader()))
        except (OSError, ValueError):
            extra.update(_memory_pressure({}))

    resolved_host_isa = _normalize_host_isa(host_isa if host_isa is not None else platform.machine())
    if include_host_diagnostics:
        diag_kwargs = dict(host_diagnostics_kwargs or {})
        diag_kwargs.setdefault("host_isa", resolved_host_isa)
        extra["host_diagnostics"] = inspect_host_uma_diagnostics(**diag_kwargs)
    safe_to_benchmark = not reasons
    return {
        "schema": GPU_GUARD_SCHEMA,
        "ok": len(probe_errors) == 0,
        "host_isa": resolved_host_isa,
        "busy": busy,
        "processes": processes,
        "ignored_gui_procs": ignored_gui_procs,
        "gpus": gpus,
        "lock_held": lock_held,
        "lock_held_by_self": bool(lock_state["lock_held_by_self"]),
        "lock_stale": bool(lock_state["lock_stale"]),
        "lock_path": lock_state["lock_path"],
        "lock_owner": lock_state.get("lock_owner"),
        **extra,
        "safe_to_benchmark": safe_to_benchmark,
        "reasons": reasons,
        "probe_error": "; ".join(probe_errors) if probe_errors else None,
    }
