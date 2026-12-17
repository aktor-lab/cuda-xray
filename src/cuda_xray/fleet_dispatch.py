"""Independent, device-bound ABBA jobs. No inter-node timing comparisons."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import time

from . import fleet as f, gpu_guard as guard
from .diff_tester import SCHEMA, compute_receipt_sha256
from .pick import PICK_SCHEMA, run_pick


def _contracts(fleet, jobs):
    if not isinstance(jobs, dict):
        jobs = f._decode(Path(jobs).read_text(encoding="utf-8"))
    if not jobs or len(jobs) > 32:
        raise ValueError("expected 1 to 32 independent jobs")
    result = {}
    seen = set()
    for name, spec in jobs.items():
        node = fleet["nodes"].get(name)
        if not node or node.get("devices") or not node.get("reservation_check_cmd"):
            raise ValueError("each job needs a single pinned node and a reservation hook")
        if not all(node.get(k) for k in f._PROVENANCE):
            raise ValueError("missing node binding")
        uuid = f._token(node["device_uuid"], r"GPU-[a-fA-F0-9-]+").lower()
        if uuid in seen:
            raise ValueError("duplicate device")
        seen.add(uuid)
        fields = ("spec", "spec_sha256", "diff_receipt", "diff_receipt_sha256", "out_dir")
        f._fields(spec, fields, fields)
        for k in ("spec", "diff_receipt", "out_dir"):
            p = Path(f._token(spec[k], r"/[a-zA-Z0-9._/-]+"))
            if ".." in p.parts or p == Path("/"):
                raise ValueError("use absolute paths without traversal")
        for k in ("spec_sha256", "diff_receipt_sha256"):
            f._token(spec[k], r"[a-f0-9]{64}")
        result[name] = dict(spec, **{k: node[k] for k in f._PROVENANCE},
                            gpu_lock_path=node.get("gpu_lock_path", guard.DEFAULT_LOCK_PATH),
                            reservation_check_cmd=node["reservation_check_cmd"],
                            allow_gui_procs=node.get("allow_gui_procs", False),
                            max_gui_mib=node.get("max_gui_mib") or guard.DEFAULT_GUI_MAX_VRAM_MIB)
    return result


def validate_pick(receipt, job, run_id):
    expected = dict(schema=PICK_SCHEMA, run_id=run_id,
                    observed_device_uuid=job["device_uuid"], host_isa=job["host_isa"],
                    chip=job["chip"], sm_arch=job["arch"],
                    diff_receipt_sha256=job["diff_receipt_sha256"],
                    spec_sha256=job["spec_sha256"], out=str(Path(job["out_dir"]) / "pick.json"))
    if (receipt.get("ok") is not True or receipt.get("lock_released") is not True
            or receipt.get("cold_l2_verified") is not True or receipt.get("cache_written") is not False
            or any(receipt.get(k) != v for k, v in expected.items())):
        raise ValueError("invalid or unbound pick receipt")
    f._token(receipt.get("pick_sha256"), r"[a-f0-9]{64}")
    if receipt.get("status") == "PICKED" and receipt.get("winner_selected") is True and receipt.get("winner_label"):
        f._token(receipt.get("winner_binary_sha256"), r"[a-f0-9]{64}")
    elif (receipt.get("status") != "NO_WINNER" or receipt.get("winner_selected") is not False
          or receipt.get("winner_label") is not None or receipt.get("winner_binary_sha256") is not None):
        raise ValueError("inconsistent winner evidence")


def run_dispatch(fleet, jobs, *, transport=None):
    cfg = f.load_fleet_config(fleet)
    contracts = _contracts(cfg, jobs)
    start = time.monotonic()

    def one(name):
        before = time.monotonic()
        try:
            result = f._run(cfg, "pick", node=name, dispatch=contracts[name], transport=transport)
            row = result["nodes"][name]
            row.update(run_id=result["run_id"], ok=result["ok"], code=result.get("code"))
            if result.get("error"):
                row["error"] = result["error"]
        except Exception as exc:
            row = dict(state="FAILED", ok=False, error=f._reason(exc))
        row.update(start_s=before - start, elapsed_s=time.monotonic() - before)
        return row

    with ThreadPoolExecutor(max_workers=len(contracts)) as pool:
        rows = dict(zip(contracts, pool.map(one, contracts)))
    elapsed = time.monotonic() - start
    ok = all(row["ok"] for row in rows.values())
    return dict(schema="cuda-xray-fleet-dispatch/1", ok=ok, exit_code=0 if ok else 2,
                action="dispatch", nodes=rows, targets=list(rows), controller_wall_s=elapsed,
                sum_job_wall_s=sum(row["elapsed_s"] for row in rows.values()),
                comparison_scope="within_node_only")


def reservation_check(job):
    reason = guard._reservation_reason(job["reservation_check_cmd"], 2, guard._default_run, dict(os.environ))
    if reason is not None:
        raise RuntimeError("reservation lost: " + reason)


def worker_pick(job):
    """Run inside the supervised PGID. Keep bulky raw evidence on its originating node."""
    uuid, base = job["device_uuid"], job["gpu_lock_path"]
    lock = guard.resolve_gpu_lock_path(base, device_key=uuid)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or os.environ.get("CUDA_XRAY_GPU_LOCK") != str(lock):
        raise ValueError("worker device or lock mismatch")
    raw = Path(job["spec"]).read_bytes()
    diff_raw = Path(job["diff_receipt"]).read_bytes()
    diff = f._decode(diff_raw)
    if (sha256(raw).hexdigest() != job["spec_sha256"] or diff.get("schema") != SCHEMA
            or diff.get("receipt_sha256") != job["diff_receipt_sha256"]
            or compute_receipt_sha256(diff) != job["diff_receipt_sha256"]
            or diff.get("observed_device_uuid") != uuid or diff.get("observed_chip") != job["chip"]
            or diff.get("observed_host_isa") != job["host_isa"]):
        raise ValueError("spec or diff receipt binding mismatch")
    spec = f._decode(raw)
    out = Path(job["out_dir"])
    out.mkdir(mode=0o700, exist_ok=False)
    (out / "diff.json").write_bytes(diff_raw)
    reservation_check(job)
    if not guard.acquire_gpu_lock(base, device_key=uuid, holder="fleet-" + job["run_id"])["acquired"]:
        raise RuntimeError("device lock unavailable")
    inode = lock.stat().st_ino

    def preflight():
        status = guard.check_gpu_status(device_uuid=uuid, device_index=job["gpu_index"],
            strict_inventory=True, lock_path=base, reservation_check_cmd=job["reservation_check_cmd"],
            allow_gui_procs=job["allow_gui_procs"], gui_max_vram_mib=job["max_gui_mib"])
        if (not f._authorized(status, True) or status.get("lock_held_by_self") is not True
                or lock.stat().st_ino != inode):
            raise RuntimeError("device admission or lock ownership changed")
        return status

    try:
        result = run_pick(spec, diff_receipt=diff, expected_host_isa=job["host_isa"],
                          expected_chip=job["chip"], expected_arch=job["arch"], expected_device_uuid=uuid,
                          check_gpu_preflight=True, gpu_preflight_fn=preflight, write_cache=False,
                          require_raw_telemetry=True, auto_telemetry=True)
        result.update(run_id=job["run_id"], spec_sha256=job["spec_sha256"])
        data = f._canonical(result) + b"\n"
        path = out / "pick.json"
        with path.open("xb") as stream:
            stream.write(data)
        reservation_check(job)
    finally:
        if (lock.stat().st_ino != inode or f._decode(lock.read_bytes()).get("pid") != os.getpid()
                or not guard.release_gpu_lock(base, device_key=uuid)["released"]):
            raise RuntimeError("device lock ownership lost")
    summary = {k: result.get(k) for k in (
        "schema", "status", "ok", "run_id", "host_isa", "sm_arch", "chip", "observed_device_uuid",
        "spec_sha256", "diff_receipt_sha256", "winner_label", "winner_binary_sha256", "cold_l2_verified",
        "winner_selected", "cache_written")}
    return dict(summary, out=str(path), pick_sha256=sha256(data).hexdigest(), lock_released=True)
