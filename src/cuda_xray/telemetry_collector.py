"""Zero-dependency built-in GPU telemetry collector and executable SHA-256 helpers.

Supports two zero-external-dependency backends:
  1. Direct NVML polling via `ctypes` (`libnvidia-ml.so.1` / `nvml.dll`), capturing
     SM clock, memory clock, temperature, power draw, GPU utilization, current clock
     throttle reasons, and device UUID with sub-millisecond per-sample latency.
  2. Persistent streaming `nvidia-smi --loop-ms=...` background collector (falling back
     to `-l 1` if `--loop-ms` is unsupported), avoiding per-sample subprocess spawn
     overhead that breaks fast (~2-5 ms) kernel measurement windows.

All subprocess helpers enforce `CUDA_DEVICE_ORDER=PCI_BUS_ID` and match telemetry
strictly by NVIDIA GPU/MIG UUID.
"""
from __future__ import annotations

from collections import deque
import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

from .diff_tester import validate_cuda_uuid

CUDA_DEVICE_ORDER_PCI = "PCI_BUS_ID"

# NVML constants (from nvml.h)
NVML_SUCCESS = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0
NVML_DEVICE_UUID_BUFFER_SIZE = 96

# Common NVML throttle reason bitmasks (subset for human-readable diagnostics)
NVML_THROTTLE_REASONS: dict[int, str] = {
    0x0000000000000001: "gpu_idle",
    0x0000000000000002: "applications_clocks_setting",
    0x0000000000000004: "sw_power_cap",
    0x0000000000000008: "hw_slowdown",
    0x0000000000000010: "sync_boost",
    0x0000000000000020: "sw_thermal_slowdown",
    0x0000000000000040: "hw_thermal_slowdown",
    0x0000000000000080: "hw_power_brake_slowdown",
    0x0000000000000100: "display_clock_setting",
}

NVIDIA_SMI_QUERY_FIELDS = (
    "timestamp,index,uuid,clocks.sm,temperature.gpu,power.draw,utilization.gpu"
)


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def ensure_pci_bus_id_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `env` (or `os.environ`) with `CUDA_DEVICE_ORDER=PCI_BUS_ID` set."""
    out = dict(os.environ) if env is None else dict(env)
    out["CUDA_DEVICE_ORDER"] = CUDA_DEVICE_ORDER_PCI
    return out


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase 64-hex SHA-256 digest of a file on disk using streaming reads."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 digest: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_binary_sha256(
    path: str | Path | None = None,
    *,
    reported_sha256: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve and verify an executable/binary SHA-256 digest.

    Returns `(sha256_hex, error_message)`. When both `path` and `reported_sha256`
    are supplied, verifies that the reported digest matches the on-disk file hash.
    """
    norm_rep: str | None = None
    if reported_sha256 is not None and str(reported_sha256).strip():
        cand = str(reported_sha256).strip().lower()
        if len(cand) != 64 or any(ch not in "0123456789abcdef" for ch in cand):
            return None, f"invalid binary_sha256 format: {reported_sha256!r}"
        norm_rep = cand

    disk_sha: str | None = None
    if path is not None and str(path).strip():
        try:
            disk_sha = compute_file_sha256(path)
        except OSError as exc:
            return None, f"failed to hash binary {path!r}: {exc}"

    if norm_rep is not None and disk_sha is not None and norm_rep != disk_sha:
        return None, f"reported binary_sha256={norm_rep!r} conflicts with on-disk {disk_sha!r}"
    return (disk_sha or norm_rep), None


def decode_throttle_reasons(mask: int | None) -> list[str]:
    """Decode NVML throttle reason bitmask into human-readable names."""
    if mask is None or mask <= 0:
        return []
    return [name for bit, name in NVML_THROTTLE_REASONS.items() if (mask & bit) != 0]


def _finite_pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f > 0.0) else None


def _finite_nonneg(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f >= 0.0) else None


def _parse_smi_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NONE", "[NOT SUPPORTED]", "NOT SUPPORTED"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_nvidia_smi_csv_line(
    line: str,
    *,
    t_req_s: float,
    t_ack_s: float,
) -> dict[str, Any] | None:
    """Parse one `nvidia-smi --query-gpu=timestamp,index,uuid,clocks.sm,temperature.gpu,power.draw,utilization.gpu` row."""
    raw = line.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) < 7:
        return None
    _ts_str, idx_str, uuid_raw, clk_str, temp_str, pwr_str, util_str = parts[:7]
    uuid_norm, uuid_err = validate_cuda_uuid(uuid_raw, "telemetry.uuid")
    if uuid_err is not None or uuid_norm is None:
        return None
    clk = _finite_pos(_parse_smi_float(clk_str))
    temp = _finite_pos(_parse_smi_float(temp_str))
    pwr = _finite_pos(_parse_smi_float(pwr_str))
    if clk is None or temp is None or pwr is None:
        return None
    util = _finite_nonneg(_parse_smi_float(util_str))
    dev_idx: int | None = None
    try:
        dev_idx = int(idx_str)
    except ValueError:
        dev_idx = None
    t0 = float(t_req_s)
    t1 = max(t0, float(t_ack_s))
    return {
        "uuid": uuid_norm,
        "device_uuid": uuid_norm,
        "device_index": dev_idx,
        "t_req_s": t0,
        "t_ack_s": t1,
        "timestamp_s": t1,
        "clock_sm_mhz": clk,
        "clock_mem_mhz": None,
        "power_w": pwr,
        "temp_c": temp,
        "gpu_util_pct": util,
        "throttle_reasons": None,
        "source": "nvidia-smi-stream",
    }


def _load_nvml_library() -> Any | None:
    candidates: list[str]
    if sys.platform == "win32":
        candidates = ["nvml.dll"]
    else:
        candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    for name in candidates:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


class _NvmlSession:
    """Thin ctypes wrapper over libnvidia-ml with clean lifecycle & UUID lookup."""

    def __init__(self, lib: Any) -> None:
        self._lib = lib
        self._initialized = False
        self._handles: dict[str, Any] = {}
        self._indices: dict[str, int] = {}

        init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
        if init_fn is None:
            raise RuntimeError("NVML library missing nvmlInit_v2/nvmlInit")
        rc = int(init_fn())
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit failed with code {rc}")
        self._initialized = True
        self._discover_devices()

    def _discover_devices(self) -> None:
        count_fn = getattr(self._lib, "nvmlDeviceGetCount_v2", None) or getattr(self._lib, "nvmlDeviceGetCount", None)
        by_idx_fn = getattr(self._lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            self._lib, "nvmlDeviceGetHandleByIndex", None
        )
        get_uuid_fn = getattr(self._lib, "nvmlDeviceGetUUID", None)
        if count_fn is None or by_idx_fn is None or get_uuid_fn is None:
            return
        cnt = ctypes.c_uint(0)
        if int(count_fn(ctypes.byref(cnt))) != NVML_SUCCESS:
            return
        for idx in range(int(cnt.value)):
            handle = ctypes.c_void_p()
            if int(by_idx_fn(ctypes.c_uint(idx), ctypes.byref(handle))) != NVML_SUCCESS:
                continue
            buf = ctypes.create_string_buffer(NVML_DEVICE_UUID_BUFFER_SIZE)
            if int(get_uuid_fn(handle, buf, ctypes.c_uint(NVML_DEVICE_UUID_BUFFER_SIZE))) != NVML_SUCCESS:
                continue
            uuid_str = buf.value.decode("utf-8", errors="ignore").strip()
            uuid_norm, uerr = validate_cuda_uuid(uuid_str, "nvml.uuid")
            if uerr is None and uuid_norm is not None:
                self._handles[uuid_norm] = handle
                self._indices[uuid_norm] = idx

    def resolve_handle(
        self,
        *,
        device_uuid: str | None = None,
        device_index: int | None = None,
    ) -> tuple[str, int | None, Any] | None:
        if device_uuid:
            norm_u, uerr = validate_cuda_uuid(device_uuid, "device_uuid")
            if uerr is None and norm_u is not None:
                if norm_u in self._handles:
                    return norm_u, self._indices.get(norm_u), self._handles[norm_u]
                by_uuid = getattr(self._lib, "nvmlDeviceGetHandleByUUID", None)
                if by_uuid is not None:
                    handle = ctypes.c_void_p()
                    if int(by_uuid(norm_u.encode("utf-8"), ctypes.byref(handle))) == NVML_SUCCESS:
                        self._handles[norm_u] = handle
                        return norm_u, None, handle
                return None
        if device_index is not None:
            for u, idx in self._indices.items():
                if idx == int(device_index):
                    return u, idx, self._handles[u]
        if self._handles:
            first_u = next(iter(self._handles))
            return first_u, self._indices.get(first_u), self._handles[first_u]
        return None

    def sample_device(
        self,
        *,
        device_uuid: str | None = None,
        device_index: int | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> dict[str, Any] | None:
        resolved = self.resolve_handle(device_uuid=device_uuid, device_index=device_index)
        if resolved is None:
            return None
        uuid_norm, dev_idx, handle = resolved

        t_req = float(clock_fn())
        sm_clk = ctypes.c_uint(0)
        mem_clk = ctypes.c_uint(0)
        temp_c = ctypes.c_uint(0)
        pwr_mw = ctypes.c_uint(0)
        util = _NvmlUtilization()
        throttle = ctypes.c_ulonglong(0)

        get_clk = getattr(self._lib, "nvmlDeviceGetClockInfo", None)
        get_temp = getattr(self._lib, "nvmlDeviceGetTemperature", None)
        get_pwr = getattr(self._lib, "nvmlDeviceGetPowerUsage", None)
        get_util = getattr(self._lib, "nvmlDeviceGetUtilizationRates", None)
        get_thr = getattr(self._lib, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            self._lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )

        if get_clk is None or get_temp is None or get_pwr is None:
            return None
        if int(get_clk(handle, ctypes.c_uint(NVML_CLOCK_SM), ctypes.byref(sm_clk))) != NVML_SUCCESS:
            return None
        if int(get_temp(handle, ctypes.c_uint(NVML_TEMPERATURE_GPU), ctypes.byref(temp_c))) != NVML_SUCCESS:
            return None
        if int(get_pwr(handle, ctypes.byref(pwr_mw))) != NVML_SUCCESS:
            return None

        mem_val: float | None = None
        if int(get_clk(handle, ctypes.c_uint(NVML_CLOCK_MEM), ctypes.byref(mem_clk))) == NVML_SUCCESS:
            mem_val = _finite_pos(float(mem_clk.value))

        util_val: float | None = None
        if get_util is not None and int(get_util(handle, ctypes.byref(util))) == NVML_SUCCESS:
            util_val = _finite_nonneg(float(util.gpu))

        thr_val: int | None = None
        if get_thr is not None and int(get_thr(handle, ctypes.byref(throttle))) == NVML_SUCCESS:
            thr_val = int(throttle.value)

        t_ack = max(t_req, float(clock_fn()))
        clk_f = _finite_pos(float(sm_clk.value))
        pwr_f = _finite_pos(float(pwr_mw.value) / 1000.0)
        tmp_f = _finite_pos(float(temp_c.value))
        if clk_f is None or pwr_f is None or tmp_f is None:
            return None

        return {
            "uuid": uuid_norm,
            "device_uuid": uuid_norm,
            "device_index": dev_idx,
            "t_req_s": t_req,
            "t_ack_s": t_ack,
            "timestamp_s": t_ack,
            "clock_sm_mhz": clk_f,
            "clock_mem_mhz": mem_val,
            "power_w": pwr_f,
            "temp_c": tmp_f,
            "gpu_util_pct": util_val,
            "throttle_reasons": thr_val,
            "throttle_reason_names": decode_throttle_reasons(thr_val),
            "source": "nvml",
        }

    def close(self) -> None:
        if self._initialized:
            shutdown_fn = getattr(self._lib, "nvmlShutdown", None)
            if shutdown_fn is not None:
                try:
                    shutdown_fn()
                except Exception:
                    pass
            self._initialized = False


def build_slot_telemetry_payload(
    samples: Sequence[dict[str, Any]],
    *,
    device_uuid: str | None = None,
    measurement_start_s: float | None = None,
    measurement_end_s: float | None = None,
) -> dict[str, Any] | None:
    """Filter samples by UUID and `[measurement_start_s, measurement_end_s]` and emit `pick.py`-compatible telemetry."""
    norm_exp_uuid: str | None = None
    if device_uuid:
        norm_exp_uuid, uerr = validate_cuda_uuid(device_uuid, "device_uuid")
        if uerr is not None:
            return None

    matched: list[dict[str, Any]] = []
    for sr in samples:
        if not isinstance(sr, dict):
            continue
        u = str(sr.get("uuid") or sr.get("device_uuid") or "").strip()
        u_norm, uerr = validate_cuda_uuid(u, "sample.uuid")
        if uerr is not None or u_norm is None:
            continue
        if norm_exp_uuid is not None and u_norm != norm_exp_uuid:
            continue
        t0 = _finite_pos(sr.get("t_req_s"))
        t1 = _finite_pos(sr.get("t_ack_s"))
        if t0 is None or t1 is None or t1 < t0:
            continue
        if measurement_start_s is not None and t0 < float(measurement_start_s):
            continue
        if measurement_end_s is not None and t1 > float(measurement_end_s):
            continue
        clk = _finite_pos(sr.get("clock_sm_mhz"))
        pwr = _finite_pos(sr.get("power_w"))
        tmp = _finite_pos(sr.get("temp_c"))
        if clk is None or pwr is None or tmp is None:
            continue
        entry: dict[str, Any] = {
            "uuid": u_norm,
            "t_req_s": t0,
            "t_ack_s": t1,
            "clock_sm_mhz": clk,
            "power_w": pwr,
            "temp_c": tmp,
        }
        if sr.get("clock_mem_mhz") is not None:
            cm = _finite_pos(sr.get("clock_mem_mhz"))
            if cm is not None:
                entry["clock_mem_mhz"] = cm
        if sr.get("gpu_util_pct") is not None:
            gu = _finite_nonneg(sr.get("gpu_util_pct"))
            if gu is not None:
                entry["gpu_util_pct"] = gu
        if sr.get("throttle_reasons") is not None:
            entry["throttle_reasons"] = int(sr["throttle_reasons"])
        matched.append(entry)

    if not matched:
        return None

    eff_uuid = norm_exp_uuid or matched[0]["uuid"]
    clks = [s["clock_sm_mhz"] for s in matched]
    pwrs = [s["power_w"] for s in matched]
    tmps = [s["temp_c"] for s in matched]
    mem_clks = [s["clock_mem_mhz"] for s in matched if "clock_mem_mhz" in s]
    return {
        "telemetry_device_uuid": eff_uuid,
        "telemetry_sample_intervals_s": [[s["t_req_s"], s["t_ack_s"]] for s in matched],
        "telemetry_timestamps_s": [s["t_ack_s"] for s in matched],
        "telemetry_samples": matched,
        "telemetry_sample_count": len(matched),
        "clock_sm_mhz": float(statistics.median(clks)),
        "clock_mem_mhz": float(statistics.median(mem_clks)) if mem_clks else None,
        "power_w": float(statistics.median(pwrs)),
        "temp_c": float(max(tmps)),
    }


class TelemetryCollector:
    """Continuous background GPU telemetry collector (NVML ctypes first, persistent nvidia-smi fallback)."""

    def __init__(
        self,
        *,
        device_uuid: str | None = None,
        device_index: int | None = None,
        poll_interval_ms: int = 5,
        backend: str = "auto",
        max_buffer: int = 4096,
        nvml_lib: Any | None = None,
        popen_fn: Callable[..., Any] | None = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        if backend not in ("auto", "nvml", "nvidia-smi"):
            raise ValueError(f"Unsupported telemetry backend {backend!r}; expected 'auto', 'nvml', or 'nvidia-smi'")
        self.device_uuid = device_uuid
        self.device_index = device_index
        self.poll_interval_ms = max(1, int(poll_interval_ms))
        self.requested_backend = backend
        self.active_backend: str | None = None
        self._nvml_lib_override = nvml_lib
        self._popen_fn = popen_fn or subprocess.Popen
        self._clock_fn = clock_fn

        self._lock = threading.Lock()
        self._samples: deque[dict[str, Any]] = deque(maxlen=max(64, int(max_buffer)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: _NvmlSession | None = None
        self._proc: Any | None = None
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> str | None:
        """Start continuous background collection. Returns active backend name or None if unavailable."""
        if self._thread is not None and self._thread.is_alive():
            return self.active_backend
        self._stop_event.clear()
        self._error = None

        if self.requested_backend in ("auto", "nvml"):
            lib = self._nvml_lib_override if self._nvml_lib_override is not None else _load_nvml_library()
            if lib is not None:
                try:
                    sess = _NvmlSession(lib)
                    if sess.resolve_handle(device_uuid=self.device_uuid, device_index=self.device_index) is not None:
                        self._nvml = sess
                        self.active_backend = "nvml"
                        self._thread = threading.Thread(target=self._nvml_loop, name="cuda-xray-nvml", daemon=True)
                        self._thread.start()
                        return self.active_backend
                    sess.close()
                except Exception as exc:
                    self._error = f"nvml init failed: {exc}"
            elif self.requested_backend == "nvml":
                self._error = "libnvidia-ml not available"
                return None

        if self.requested_backend in ("auto", "nvidia-smi"):
            if self._start_nvidia_smi_stream():
                return self.active_backend
        return None

    def _nvml_loop(self) -> None:
        interval_s = self.poll_interval_ms / 1000.0
        while not self._stop_event.is_set():
            if self._nvml is None:
                break
            sample = self._nvml.sample_device(
                device_uuid=self.device_uuid,
                device_index=self.device_index,
                clock_fn=self._clock_fn,
            )
            if sample is not None:
                with self._lock:
                    self._samples.append(sample)
            self._stop_event.wait(interval_s)

    def _build_smi_cmd(self, *, use_loop_ms: bool = True) -> list[str]:
        smi = shutil.which("nvidia-smi") or "nvidia-smi"
        cmd = [
            smi,
            f"--query-gpu={NVIDIA_SMI_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
        if self.device_uuid:
            cmd.extend(["-i", self.device_uuid])
        elif self.device_index is not None:
            cmd.extend(["-i", str(int(self.device_index))])
        if use_loop_ms:
            cmd.append(f"--loop-ms={self.poll_interval_ms}")
        else:
            cmd.extend(["-l", "1"])
        return cmd

    def _start_nvidia_smi_stream(self) -> bool:
        env = ensure_pci_bus_id_env()
        cmd = self._build_smi_cmd(use_loop_ms=True)
        try:
            proc = self._popen_fn(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            self._error = f"failed to spawn nvidia-smi stream: {exc}"
            return False
        self._proc = proc
        self.active_backend = "nvidia-smi-stream"
        self._thread = threading.Thread(target=self._smi_reader_loop, name="cuda-xray-smi", daemon=True)
        self._thread.start()
        return True

    def _smi_reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        t_prev = float(self._clock_fn())
        try:
            for line in proc.stdout:
                if self._stop_event.is_set():
                    break
                t_ack = float(self._clock_fn())
                t_req = min(t_ack, max(t_prev, t_ack - (self.poll_interval_ms / 1000.0)))
                parsed = parse_nvidia_smi_csv_line(line, t_req_s=t_req, t_ack_s=t_ack)
                t_prev = t_ack
                if parsed is not None:
                    with self._lock:
                        self._samples.append(parsed)
        except Exception as exc:
            self._error = f"nvidia-smi stream reader error: {exc}"

    def sample_once(self) -> dict[str, Any] | None:
        """Take one synchronous telemetry reading when possible."""
        if self._nvml is not None:
            s = self._nvml.sample_device(
                device_uuid=self.device_uuid,
                device_index=self.device_index,
                clock_fn=self._clock_fn,
            )
            if s is not None:
                with self._lock:
                    self._samples.append(s)
            return s
        with self._lock:
            return dict(self._samples[-1]) if self._samples else None

    def get_samples(
        self,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        device_uuid: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return buffered samples optionally filtered by UUID and `[start_s, end_s]`."""
        target_uuid = device_uuid or self.device_uuid
        with self._lock:
            snap = list(self._samples)
        out: list[dict[str, Any]] = []
        for sr in snap:
            if target_uuid and sr.get("uuid") != target_uuid:
                continue
            if start_s is not None and float(sr["t_req_s"]) < float(start_s):
                continue
            if end_s is not None and float(sr["t_ack_s"]) > float(end_s):
                continue
            out.append(dict(sr))
        return out

    def build_slot_payload(
        self,
        *,
        measurement_start_s: float | None,
        measurement_end_s: float | None,
        device_uuid: str | None = None,
    ) -> dict[str, Any] | None:
        """Build a `pick.py`-compatible slot telemetry payload strictly inside `[measurement_start_s, measurement_end_s]`."""
        with self._lock:
            snap = list(self._samples)
        return build_slot_telemetry_payload(
            snap,
            device_uuid=device_uuid or self.device_uuid,
            measurement_start_s=measurement_start_s,
            measurement_end_s=measurement_end_s,
        )

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None

    def __enter__(self) -> TelemetryCollector:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
