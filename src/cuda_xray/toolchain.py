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
from typing import Any, Callable, Mapping, Sequence

from .chip_profiles import normalize_arch

TOOLCHAIN_SCHEMA = "cuda-xray-toolchain/1"
COMPARE_FIELDS = ("cuda_version", "cxx_id", "cxx_version", "sm_arch")
REQUIRED_MATCH_FIELDS = ("sm_arch",)
_RE_NVCC = re.compile(r"release\s+(\d+\.\d+),\s*V(\d+(?:\.\d+)+)", re.IGNORECASE)
_RE_VER = re.compile(r"(\d+(?:\.\d+)+)")
_RE_WSL = re.compile(r"(?:microsoft|wsl2?)", re.IGNORECASE)

DEFAULT_WSL_LIB_DIR = Path("/usr/lib/wsl/lib")
DEFAULT_SHADOW_LIB_DIRS: tuple[Path, ...] = (
    Path("/usr/lib/x86_64-linux-gnu"),
    Path("/usr/local/lib"),
    Path("/usr/lib64"),
)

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


def _cuda_bin_dirs_from_nvcc_path(nvcc_path: Path) -> list[Path]:
    """Derive real CUDA bin dirs from a discovered `nvcc` path (resolving symlinks and shell wrappers)."""
    dirs: list[Path] = []
    seen: set[str] = set()

    def _add(d: Path) -> None:
        s = str(d)
        if s and s not in seen:
            seen.add(s)
            dirs.append(d)

    _add(nvcc_path.parent)
    try:
        resolved = nvcc_path.resolve()
        _add(resolved.parent)
    except OSError:
        resolved = nvcc_path

    # Parse lightweight shell wrappers (e.g. ~/.local/bin/nvcc invoking /opt/cuda-13.4/bin/nvcc)
    for cand_script in (nvcc_path, resolved):
        try:
            if not cand_script.is_file() or cand_script.stat().st_size > 65536:
                continue
            raw = cand_script.read_bytes()
            if b"\x00" in raw:
                continue
            text = raw.decode("utf-8", errors="ignore")
        except OSError:
            continue
        # Match explicit /path/to/.../nvcc references inside wrapper scripts
        for m in re.finditer(r"""(?<![A-Za-z0-9_./-])(/[^\s"'`;|&()]+/nvcc)\b""", text):
            target_nvcc = Path(m.group(1))
            _add(target_nvcc.parent)
            try:
                _add(target_nvcc.resolve().parent)
            except OSError:
                pass
        # Match CUDA_HOME/CUDA_PATH/CUDA_ROOT/CUDA_DIR/CUDA_BIN assignments
        for m in re.finditer(
            r"""\b(?:CUDA_HOME|CUDA_PATH|CUDA_ROOT|CUDA_DIR|CUDA_BIN)\s*=\s*["']?(/[^"'\s;]+)["']?""",
            text,
        ):
            base = Path(m.group(1).rstrip("/"))
            if base.name == "bin":
                _add(base)
            else:
                _add(base / "bin")
                _add(base)
    return dirs


def nvcc_arch_flags(arch: str, *, for_compile_and_link: bool = True) -> list[str]:
    """Build nvcc architecture flags preserving `a`/`f` accelerated virtual architectures on CUDA 13.0+.

    Bare `-arch=sm_121a` on CUDA 13.0 can emit base `compute_121` PTX during full compile/link,
    rejecting `sm_121a`-only instructions such as block-scaled MMA. Emitting
    `--generate-code=arch=compute_XXa,code=[sm_XXa]` keeps both PTX and cubin in the accelerated ISA.
    """
    norm = normalize_arch(arch)
    if for_compile_and_link and norm.startswith("sm_") and norm.endswith(("a", "f")):
        compute_arch = "compute_" + norm[len("sm_"):]
        return [f"--generate-code=arch={compute_arch},code=[{norm}]"]
    return [f"-arch={norm}"]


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
    # Resolve sibling bin dirs from `nvcc` on PATH (including symlinks and shell wrappers)
    nvcc_on_path = shutil.which("nvcc", path=e.get("PATH"))
    if nvcc_on_path:
        candidates.extend(_cuda_bin_dirs_from_nvcc_path(Path(nvcc_on_path)))
    candidates.append(Path("/usr/local/cuda/bin"))
    usr_local = Path("/usr/local")
    if usr_local.is_dir():
        cuda_vers = sorted(
            (p / "bin" for p in usr_local.glob("cuda-*") if (p / "bin").is_dir()),
            key=_version_sort_key,
            reverse=True,
        )
        candidates.extend(cuda_vers)
    opt_root = Path("/opt")
    if opt_root.is_dir():
        if (opt_root / "cuda" / "bin").is_dir():
            candidates.append(opt_root / "cuda" / "bin")
        opt_vers = sorted(
            (p / "bin" for p in opt_root.glob("cuda-*") if (p / "bin").is_dir()),
            key=_version_sort_key,
            reverse=True,
        )
        candidates.extend(opt_vers)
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
    """Locate a CUDA binary (nvcc, ptxas, cuobjdump, nvdisasm) via explicit path, PATH, nvcc wrapper, or CUDA bin dirs."""
    if explicit:
        p = Path(explicit)
        return str(p) if _is_executable_file(p) else None
    e = os.environ if env is None else env
    env_override_key = {
        "nvdisasm": "NVDISASM_PATH",
        "cuobjdump": "CUDA_XRAY_CUOBJDUMP",
        "nvcc": "CUDA_XRAY_NVCC",
    }.get(name)
    if env_override_key and e.get(env_override_key):
        p = Path(e[env_override_key])
        if _is_executable_file(p):
            return str(p)
        if _is_executable_file(p / name):
            return str(p / name)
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


def _read_text_safe(path: Path | str | None) -> str:
    if path is None:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def detect_wsl2(
    *,
    env: Mapping[str, str] | None = None,
    proc_version_path: Path | str | None = Path("/proc/version"),
    proc_osrelease_path: Path | str | None = Path("/proc/sys/kernel/osrelease"),
) -> dict[str, Any]:
    """Detect whether execution is inside WSL2 via injectable/mockable `/proc` and environment probes."""
    e: Mapping[str, str] = os.environ if env is None else env
    signals: list[str] = []

    distro_raw = str(e.get("WSL_DISTRO_NAME") or "").strip()
    distro_name = distro_raw or None
    if distro_name:
        signals.append("env:WSL_DISTRO_NAME")
    if str(e.get("WSL_INTEROP") or "").strip():
        signals.append("env:WSL_INTEROP")

    proc_ver = _read_text_safe(proc_version_path)
    if proc_ver and _RE_WSL.search(proc_ver):
        signals.append("proc_version")

    osrelease = _read_text_safe(proc_osrelease_path)
    if osrelease and _RE_WSL.search(osrelease):
        signals.append("proc_osrelease")

    return {
        "is_wsl2": bool(signals),
        "distro_name": distro_name,
        "signals": signals,
        "kernel_release": osrelease or None,
    }


def _path_is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except (OSError, ValueError):
        return False


def check_wsl2_cuda_traps(
    *,
    env: Mapping[str, str] | None = None,
    wsl_lib_dir: Path | str = DEFAULT_WSL_LIB_DIR,
    shadow_lib_dirs: Sequence[Path | str] = DEFAULT_SHADOW_LIB_DIRS,
) -> dict[str, Any]:
    """Check common WSL2 CUDA/Nsight library traps (e.g. native Linux `nvidia-driver` shadowing `/usr/lib/wsl/lib`)."""
    e: Mapping[str, str] = os.environ if env is None else env
    wsl_dir = Path(wsl_lib_dir)
    wsl_lib_present = wsl_dir.is_dir()
    wsl_libcuda_present = wsl_lib_present and any(
        (wsl_dir / fname).exists() for fname in ("libcuda.so.1", "libcuda.so")
    )

    scan_dirs: list[Path] = []
    ld_path = str(e.get("LD_LIBRARY_PATH") or "").strip()
    if ld_path:
        for entry in ld_path.split(os.pathsep):
            entry_s = entry.strip()
            if entry_s:
                scan_dirs.append(Path(entry_s))
    for d in shadow_lib_dirs:
        scan_dirs.append(Path(d))

    shadowing_paths: list[str] = []
    seen_dirs: set[str] = set()
    for d in scan_dirs:
        ds = str(d)
        if ds in seen_dirs:
            continue
        seen_dirs.add(ds)
        if _path_is_within(d, wsl_dir) or not d.is_dir():
            continue
        for fname in ("libcuda.so.1", "libcuda.so"):
            cand = d / fname
            if cand.exists() or cand.is_symlink():
                if not _path_is_within(cand, wsl_dir):
                    s_cand = str(cand)
                    if s_cand not in shadowing_paths:
                        shadowing_paths.append(s_cand)

    warnings: list[str] = []
    if not wsl_libcuda_present:
        warnings.append(
            f"WSL2 host CUDA driver bridge not found at {wsl_dir}/libcuda.so.1; "
            "verify an NVIDIA Windows host driver (R525+ on Windows 11, R545+ on Windows 10) is installed and WSL2 GPU support is enabled."
        )
    if shadowing_paths:
        warnings.append(
            "Native Linux NVIDIA driver library detected inside WSL2 shadowing /usr/lib/wsl/lib: "
            + ", ".join(shadowing_paths[:4])
            + ". Remove native Linux `nvidia-driver` / `libnvidia-compute` packages inside WSL2 and install only `cuda-toolkit` "
            "(never overwrite the Windows host `/usr/lib/wsl/lib/libcuda.so*` bridge)."
        )

    return {
        "wsl_lib_dir": str(wsl_dir),
        "wsl_lib_present": wsl_lib_present,
        "wsl_libcuda_present": wsl_libcuda_present,
        "shadowing_libcuda_paths": shadowing_paths,
        "warnings": warnings,
    }


def ncu_permission_remediation(*, is_wsl2: bool) -> dict[str, Any]:
    """Return platform-accurate remediation for Nsight Compute `ERR_NVGPUCTRPERM`."""
    if is_wsl2:
        return {
            "platform": "wsl2",
            "code": "ERR_NVGPUCTRPERM",
            "linux_modprobe_applies": False,
            "summary": (
                "Under WSL2, Nsight Compute GPU performance counters are controlled on the Windows host "
                "(Linux `modprobe nvidia NVreg_RestrictProfilingToAdminUsers=0` does NOT apply inside WSL2)."
            ),
            "steps": [
                "On Windows, open NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> Allow access to the GPU performance counters to all users.",
                "In Windows PowerShell or Command Prompt, run `wsl --shutdown`, then reopen your WSL2 terminal so the updated host driver policy takes effect.",
            ],
            "unprivileged_fallback": (
                "Without Windows GPU counter permissions, stay inside cuda-xray: use `cuda-xray analyze` "
                "(zero-GPU static PTX/SASS cliffs), `cuda-xray profile --fallback-cmd <timing_cmd>` or "
                "`src/cuda_xray/native/cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH` CUDA-event timing), "
                "`cuda-xray diff-test`, and `cuda-xray pick` (ABBA drift-gated benchmarking)."
            ),
        }
    return {
        "platform": "linux",
        "code": "ERR_NVGPUCTRPERM",
        "linux_modprobe_applies": True,
        "summary": (
            "On native Linux, NVIDIA restricts GPU performance counters (`ncu`) to root / `CAP_SYS_ADMIN` by default."
        ),
        "steps": [
            "echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf",
            "Regenerate initramfs (`sudo update-initramfs -u` on Ubuntu/Debian or `sudo dracut --force` on Fedora/RHEL), reboot, and verify `RmProfilingAdminOnly: 0` in `/proc/driver/nvidia/params`.",
        ],
        "unprivileged_fallback": (
            "Without root/counter permissions on native Linux, `nsys` timeline tracing still works: run "
            "`cuda-xray profile --emit-wall-receipt wall.json --keep-sqlite trace.sqlite -- <cmd>` "
            "for verified E2E share (>= 2%), or use `cuda-xray analyze` + `--fallback-cmd` / `cuda_xray_hook.h` + `cuda-xray pick`."
        ),
    }


def nsys_no_kernel_remediation(*, is_wsl2: bool) -> dict[str, Any]:
    """Return platform-accurate diagnostics and next steps when `nsys` exits 0 with 0 recorded CUDA kernels."""
    if is_wsl2:
        return {
            "platform": "wsl2",
            "code": "nsys_no_kernel_activity",
            "summary": (
                "Nsight Systems (`nsys`) exited 0 but recorded 0 CUDA kernel rows in `CUPTI_ACTIVITY_KIND_KERNEL` under WSL2."
            ),
            "steps": [
                "Verify the Windows host NVIDIA driver is R525+ on Windows 11 (or R545+ on Windows 10) and no native Linux `nvidia-driver` library shadows `/usr/lib/wsl/lib/libcuda.so.1`.",
                "Use WSL2-safe flags (`--sample=none --cpuctxsw=none --backtrace=none --trace=cuda,nvtx,osrt`) with `NSYS_CONFIG_DIRECTIVES=\"CuptiUseRawGpuTimestamps=false\"` to avoid WDDM raw GPU timestamp/hardware CUPTI drops (software CUPTI tracing).",
                "If WSL2 still drops kernel records, use the unprivileged fallback inside cuda-xray: `cuda-xray analyze` (static PTX/SASS), `cuda-xray profile --fallback-cmd <cuda_events_cmd>` or `src/cuda_xray/native/cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH` -> `cuda-xray capture --from-jsonl`), `cuda-xray diff-test`, and `cuda-xray pick` (ABBA benchmark).",
            ],
        }
    return {
        "platform": "linux",
        "code": "nsys_no_kernel_activity",
        "summary": (
            "Nsight Systems (`nsys`) exited 0 but recorded 0 CUDA kernel rows in `CUPTI_ACTIVITY_KIND_KERNEL`."
        ),
        "steps": [
            "Confirm the target command actually launches CUDA kernels on a visible GPU (check `CUDA_VISIBLE_DEVICES` and child process exit status).",
            "If the workload launches CUDA kernels in a forked child before exec, verify tracing scope or pass `--trace=cuda,nvtx,osrt`.",
            "Alternatively use `cuda-xray analyze` (static PTX/SASS), `cuda-xray profile --fallback-cmd <cuda_events_cmd>` or `src/cuda_xray/native/cuda_xray_hook.h`, `cuda-xray diff-test`, and `cuda-xray pick`.",
        ],
    }


def build_unprivileged_fallback_guidance(
    *,
    is_wsl2: bool,
    kernel_name: str | None = None,
    arch: str | None = None,
) -> dict[str, Any]:
    """Return structured next-step guidance for optimizing inside cuda-xray without GPU counter privileges."""
    arch_flag = arch or "sm_120a"
    kern_hint = f" --kernel {kernel_name}" if kernel_name else ""
    return {
        "mode": "UNPRIVILEGED_TIMING_ONLY",
        "platform": "wsl2" if is_wsl2 else "linux",
        "is_wsl2": bool(is_wsl2),
        "summary": (
            "Hardware GPU performance counters (ncu) and/or Nsight Systems (nsys) kernel tracing are unavailable "
            "without elevated host permissions. Stay inside cuda-xray using static PTX/SASS analysis, "
            "CUDA-event / --fallback-cmd timing, differential verification, and cold-L2 ABBA picking."
        ),
        "recommended_steps": [
            f"Static compiler/PTX/SASS forensics (zero GPU): `cuda-xray analyze <path/to/kernel.cu> --arch {arch_flag}{kern_hint} --out analyze.json`",
            "Unprivileged kernel timing: run `cuda-xray profile --fallback-cmd \"<cuda_events_timing_cmd>\" --out profile.json` "
            "or include `src/cuda_xray/native/cuda_xray_hook.h` (`CUDA_XRAY_TIME_LAUNCH` / `CUDA_XRAY_RECORD_TIMED_LAUNCH`) "
            "and ingest with `cuda-xray capture --from-jsonl launches.jsonl --out capture.json`.",
            "Differential verification & ABBA selection (zero counter permissions): `cuda-xray diff-test --spec diff_spec.json --out diff_receipt.json` "
            "then `cuda-xray pick --spec diff_spec.json --diff-receipt diff_receipt.json --auto-telemetry --rotate-schedule --out pick.json`.",
        ],
        "ncu_counter_remediation": ncu_permission_remediation(is_wsl2=is_wsl2),
        "nsys_remediation": nsys_no_kernel_remediation(is_wsl2=is_wsl2),
    }


def format_ncu_permission_warning(*, is_wsl2: bool) -> str:
    """Return a concise one-line platform-accurate `ERR_NVGPUCTRPERM` warning string."""
    rem = ncu_permission_remediation(is_wsl2=is_wsl2)
    if is_wsl2:
        return (
            "NCU ERR_NVGPUCTRPERM (WSL2): GPU performance counters are controlled on the Windows host "
            "(Linux modprobe NVreg_RestrictProfilingToAdminUsers=0 does not apply). "
            "Enable in Windows: NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> "
            "Allow access to the GPU performance counters to all users, then run `wsl --shutdown` in Windows PowerShell/CMD."
        )
    return (
        "NCU ERR_NVGPUCTRPERM (Linux): GPU performance counters disabled for non-privileged user. "
        "Enable via `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in /etc/modprobe.d/nvidia-profiling.conf "
        "(regenerate initramfs + reboot), or use `nsys` with `--emit-wall-receipt` / `--fallback-cmd`."
    )


def detect_environment_diagnostics(
    *,
    env: Mapping[str, str] | None = None,
    proc_version_path: Path | str | None = Path("/proc/version"),
    proc_osrelease_path: Path | str | None = Path("/proc/sys/kernel/osrelease"),
    wsl_lib_dir: Path | str = DEFAULT_WSL_LIB_DIR,
    shadow_lib_dirs: Sequence[Path | str] = DEFAULT_SHADOW_LIB_DIRS,
) -> dict[str, Any]:
    """Probe WSL2 vs native Linux environment status, WSL2 CUDA traps, and accurate Nsight remediations (CPU-only)."""
    wsl = detect_wsl2(
        env=env,
        proc_version_path=proc_version_path,
        proc_osrelease_path=proc_osrelease_path,
    )
    is_wsl2 = bool(wsl["is_wsl2"])
    ncu_rem = ncu_permission_remediation(is_wsl2=is_wsl2)
    warnings: list[str] = []

    out: dict[str, Any] = {
        "platform": "wsl2" if is_wsl2 else "linux",
        "is_wsl2": is_wsl2,
        "wsl2": wsl,
        "ncu_counter_remediation": ncu_rem,
        "warnings": warnings,
    }

    if is_wsl2:
        traps = check_wsl2_cuda_traps(
            env=env,
            wsl_lib_dir=wsl_lib_dir,
            shadow_lib_dirs=shadow_lib_dirs,
        )
        out["wsl2_traps"] = traps
        out["wsl2_prerequisites"] = {
            "windows_host_driver": "NVIDIA Windows host driver R525+ on Windows 11 or R545+ on Windows 10 (required for WSL2 Nsight Systems/CUPTI CUDA tracing).",
            "linux_driver_rule": "Do NOT install native Linux `nvidia-driver` packages inside WSL2; install only `cuda-toolkit` so `/usr/lib/wsl/lib/libcuda.so*` from Windows is used.",
            "ncu_counters": (
                "Enable on Windows host: NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters -> "
                "Allow access to the GPU performance counters to all users, then run `wsl --shutdown` in Windows PowerShell/CMD."
            ),
            "nsys_cupti_caveats": (
                "Use WSL2-safe `nsys profile` flags (`--sample=none --cpuctxsw=none --backtrace=none --trace=cuda,nvtx,osrt`) "
                "and `NSYS_CONFIG_DIRECTIVES=\"CuptiUseRawGpuTimestamps=false\"` (software CUPTI timestamps instead of raw hardware GPU timestamps on WDDM). "
                "If `nsys` still records 0 kernel rows, stay inside cuda-xray via `analyze`, `--fallback-cmd` / `cuda_xray_hook.h` CUDA-event timing, `diff-test`, and `pick`."
            ),
        }
        warnings.extend(traps["warnings"])
        warnings.append(
            "WSL2 detected: Nsight Compute counters require Windows NVIDIA Control Panel -> Developer -> "
            "Manage GPU Performance Counters -> Allow access to all users, followed by `wsl --shutdown` "
            "(Linux modprobe NVreg_RestrictProfilingToAdminUsers=0 does not apply)."
        )
        warnings.append(
            "WSL2 Nsight Systems caveat: requires Windows host driver R525+ (Win11) / R545+ (Win10), "
            "WSL2-safe flags (`--sample=none --cpuctxsw=none --trace=cuda,nvtx,osrt`), and `CuptiUseRawGpuTimestamps=false` "
            "if hardware CUPTI kernel tracing drops rows; use `analyze` + `--fallback-cmd` / `cuda_xray_hook.h` + `pick` if blocked."
        )

    return out


def detect_toolchain(
    sm_arch: str | None = None,
    *,
    nvcc: str | None = None,
    cxx: str | None = None,
    run_fn: RunFn | None = None,
    env: dict[str, str] | None = None,
    opt_root: Path | str = Path("/opt/nvidia"),
    proc_version_path: Path | str | None = Path("/proc/version"),
    proc_osrelease_path: Path | str | None = Path("/proc/sys/kernel/osrelease"),
    wsl_lib_dir: Path | str = DEFAULT_WSL_LIB_DIR,
    shadow_lib_dirs: Sequence[Path | str] = DEFAULT_SHADOW_LIB_DIRS,
) -> dict[str, Any]:
    """Probe nvcc, host C++, Nsight tool availability, and WSL2/Linux profiling diagnostics (100% CPU-only)."""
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

    environment = detect_environment_diagnostics(
        env=e,
        proc_version_path=proc_version_path,
        proc_osrelease_path=proc_osrelease_path,
        wsl_lib_dir=wsl_lib_dir,
        shadow_lib_dirs=shadow_lib_dirs,
    )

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
        "environment": environment,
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
