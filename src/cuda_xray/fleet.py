"""Offline fleet planning, SSH control plane and per-host GPU supervision.

GPU runs require the same package on the remote python3 path. A nonblocking
sidecar claim spans SSH sessions, independently of the workload's GPU lock.
Only the live supervisor signals its own process group. If it disappears
without proving cleanup the claim stays in place for operator inspection.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

from .chip_profiles import validate_chip_arch
from .gpu_guard import DEFAULT_LOCK_PATH, resolve_gpu_lock_path, validate_reservation_argv

FLEET_SCHEMA = "cuda-xray-fleet/1"
FLEET_PLAN_SCHEMA = "cuda-xray-fleet-plan/1"
FLEET_RUN_SCHEMA = "cuda-xray-fleet-run/1"
_LIMIT = 1024**2
_ID = r"[A-Za-z][A-Za-z0-9_.-]{0,63}"
_BLOCK = "CROSS_SITE_COLLECTIVE_BLOCKED"
_POLICY = dict(max_collective_rtt_ms=0.5, ssh_connect_timeout_s=10, command_timeout_s=300,
               require_reservation_clear=True, allow_cross_site_collectives=False)
_ACTIONS = {"status": "worker-status", "fabric": "fabric-info", "profile": "profile",
            "pick": "pick", "comm-bench": "comm-bench"}
_PROVENANCE = ("host_isa", "chip", "arch", "device_uuid")


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False).encode("utf-8")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _decode(raw):
    obj = json.loads(raw, object_pairs_hook=_unique)
    _canonical(obj)  # Reject non-finite numbers (including exponent overflow) and lone surrogates.
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def _fields(obj, allowed, required=()):
    if not isinstance(obj, dict) or obj.keys() - set(allowed) or set(required) - obj.keys():
        raise ValueError(f"invalid fields, expected subset of {sorted(allowed)}")


def _token(value, pattern=_ID):
    if not isinstance(value, str) or value.startswith("-") or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid fleet token {value!r}")
    return value


def _integer(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"expected integer in 1..{maximum}")
    return value


def _rtt(value):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("invalid RTT")
    return value


def _endpoint(node):
    host = _token(node.get("host"), r"[A-Za-z0-9._:-]+").lower().rstrip(".")
    if not host:
        raise ValueError("empty host")
    if "user" in node:
        _token(node["user"], r"[A-Za-z0-9._-]+")
    for field in ("cuda_xray_bin", "gpu_lock_path"):
        if field in node:
            _token(node[field], r"[A-Za-z0-9_./~+@:-]+")
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        pass
    return host, _integer(node.get("port", 22), 65535)


class _BlockedTransport(ValueError):
    pass


def load_fleet_config(path_or_dict) -> dict[str, Any]:
    """Validate a detached JSON snapshot, leaving caller data untouched."""
    if isinstance(path_or_dict, dict):
        raw = _canonical(path_or_dict)
    else:
        with Path(path_or_dict).open("rb") as stream:
            raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("fleet exceeds 1 MiB")
    fleet = _decode(raw.decode("utf-8"))
    _fields(fleet, ("schema", "policy", "sites", "nodes", "clusters"), ("sites", "nodes"))
    if fleet.get("schema") != FLEET_SCHEMA:
        raise ValueError("invalid fleet schema")
    policy = fleet.setdefault("policy", {})
    _fields(policy, _POLICY)
    policy = fleet["policy"] = {**_POLICY, **policy}
    if not _rtt(policy["max_collective_rtt_ms"]) or policy["allow_cross_site_collectives"] is not False:
        raise ValueError("invalid collective policy")
    _integer(policy["ssh_connect_timeout_s"], 30)
    _integer(policy["command_timeout_s"], 3600)
    if type(policy["require_reservation_clear"]) is not bool:
        raise ValueError("require_reservation_clear must be boolean")
    sites, nodes, clusters = fleet["sites"], fleet["nodes"], fleet.setdefault("clusters", {})
    for group in (sites, nodes, clusters):
        if not isinstance(group, dict):
            raise ValueError("fleet sections must be ID mappings")
        for key in group:
            _token(key)
    if not sites or not nodes:
        raise ValueError("empty sites or nodes")
    for site in sites.values():
        _fields(site, ("interconnect_domain", "wan_rtt_ms"))
        if "wan_rtt_ms" in site:
            _rtt(site["wan_rtt_ms"])
        if "interconnect_domain" in site:
            _token(site["interconnect_domain"])
    for node in nodes.values():
        _fields(node, (*_PROVENANCE, "host", "user", "port", "site", "cuda_xray_bin",
                       "gpu_lock_path", "reservation_check_cmd", "rdma_fabric"), ("host", "site"))
        _endpoint(node)
        if _token(node["site"]) not in sites:
            raise ValueError("unknown site")
        if "host_isa" in node and node["host_isa"] not in ("x86_64", "aarch64"):
            raise ValueError("unknown host ISA")
        for field in ("chip", "arch"):
            if field in node:
                _token(node[field], r"[a-zA-Z0-9_. -]+")
        validate_chip_arch(node.get("chip"), node.get("arch"))
        if "device_uuid" in node:
            _token(node["device_uuid"], r"[A-Za-z0-9._-]+")
        if "reservation_check_cmd" in node:
            validate_reservation_argv(node["reservation_check_cmd"])
        if node.get("rdma_fabric") is not None:
            rdma = node["rdma_fabric"]
            _fields(rdma, ("hca", "hcas", "gid_index", "link_gbps", "ip", "peer_ip"))
            if "hca" in rdma and rdma["hca"] is not None:
                _token(rdma["hca"], r"[A-Za-z0-9_.-]+")
            if "hcas" in rdma and rdma["hcas"] is not None:
                if not isinstance(rdma["hcas"], list) or not rdma["hcas"]:
                    raise ValueError("rdma_fabric.hcas must be a non-empty list")
                for hca_item in rdma["hcas"]:
                    _token(hca_item, r"[A-Za-z0-9_.-]+")
            for ip_key in ("ip", "peer_ip"):
                if ip_key in rdma and rdma[ip_key] is not None:
                    _token(rdma[ip_key], r"[A-Za-z0-9.:-]+")
    for cluster in clusters.values():
        _fields(cluster, ("site", "nodes", "transport", "expected_rtt_ms"), ("site", "nodes", "transport"))
        members = cluster["nodes"]
        if _token(cluster["site"]) not in sites or not isinstance(members, list) or not members:
            raise ValueError("invalid cluster site or membership")
        endpoints, devices = set(), set()
        for member in members:
            if _token(member) not in nodes:
                raise ValueError("unknown cluster member")
            node = nodes[member]
            endpoint = _endpoint(node)
            device = node.get("device_uuid", "").lower()
            if endpoint in endpoints or (device and device in devices):
                raise ValueError("duplicate physical endpoint or GPU")
            endpoints.add(endpoint)
            devices.add(device)
        _rtt(cluster.get("expected_rtt_ms", 0))
        if cluster["transport"] not in ("rocev2", "ib", "nvlink", "pcie"):
            raise _BlockedTransport("unsupported collective transport")
    return fleet


def _denial(reason):
    return dict(ok=False, code=_BLOCK, exit_code=3, reason=reason)


def validate_cluster_locality(fleet, cluster_id, *, probed_rtt_ms=None):
    try:
        fleet = load_fleet_config(fleet)
    except _BlockedTransport as exc:
        return _denial(str(exc))
    if cluster_id not in fleet["clusters"]:
        raise ValueError("unknown cluster")
    cluster = fleet["clusters"][cluster_id]
    if any(fleet["nodes"][key]["site"] != cluster["site"] for key in cluster["nodes"]):
        return _denial("member outside declared site")
    for label, value in (("expected", cluster.get("expected_rtt_ms")), ("probed", probed_rtt_ms)):
        if value is not None and _rtt(value) > fleet["policy"]["max_collective_rtt_ms"]:
            return _denial(f"{label} RTT exceeds collective limit")
    return dict(ok=True, code="OK", exit_code=0)


_PAIRED_COMM_TOOLS = frozenset({
    "ib-write-bw", "ib_write_bw",
    "ib-read-bw", "ib_read_bw",
    "ib-send-bw", "ib_send_bw",
    "ib-write-lat", "ib_write_lat",
    "ib-read-lat", "ib_read_lat",
    "ib-send-lat", "ib_send_lat",
    "doca-perftest", "doca_perftest",
})


def _extract_all_flag_values(args: Sequence[str], names: tuple[str, ...]) -> list[str]:
    vals: list[str] = []
    idx = 0
    while idx < len(args):
        tok = str(args[idx])
        if tok in names:
            if idx + 1 < len(args):
                vals.append(str(args[idx + 1]))
                idx += 2
                continue
            vals.append("")
            idx += 1
            continue
        for name in names:
            prefix = f"{name}="
            if tok.startswith(prefix):
                vals.append(tok[len(prefix):])
                break
        idx += 1
    return vals


def _extract_flag_value(args: Sequence[str], names: tuple[str, ...]) -> str | None:
    vals = _extract_all_flag_values(args, names)
    return vals[0] if vals else None


def _has_flag(args: Sequence[str], names: tuple[str, ...]) -> bool:
    return any(
        tok in names or any(tok.startswith(f"{name}=") for name in names)
        for tok in args
    )


def _normalize_hca_spec(raw: Any) -> str:
    if isinstance(raw, str):
        items = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(p).strip() for p in raw if str(p).strip()]
    else:
        raise ValueError("invalid HCA specification")
    if not items:
        raise ValueError("HCA specification cannot be empty")
    for item in items:
        _token(item, r"[A-Za-z0-9_.-]+")
    return ",".join(items)


def _build_comm_bench_node_args(
    targets: Sequence[str],
    nodes: dict[str, dict[str, Any]],
    base_args: Sequence[str],
    *,
    server_node: str | None = None,
    port: int | None = None,
    peer_map: dict[str, str] | None = None,
    hca_map: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    if port is not None:
        _integer(port, 65535)
    if server_node is not None and server_node not in targets:
        raise ValueError(f"server_node {server_node!r} is not a member of selected targets")
    if peer_map is not None:
        if not isinstance(peer_map, dict):
            raise ValueError("peer_map must be a dict mapping node_id -> peer")
        for nk, pv in peer_map.items():
            if nk not in targets:
                raise ValueError(f"peer_map key {nk!r} is not a member of selected targets")
            _token(pv, r"[A-Za-z0-9.:-]+")
    if hca_map is not None:
        if not isinstance(hca_map, dict):
            raise ValueError("hca_map must be a dict mapping node_id -> hca(s)")
        for nk, hv in hca_map.items():
            if nk not in targets:
                raise ValueError(f"hca_map key {nk!r} is not a member of selected targets")
            _normalize_hca_spec(hv)

    tool_val = (_extract_flag_value(base_args, ("--tool",)) or "").strip().lower()
    paired_mode = (
        len(targets) == 2
        and (
            tool_val in _PAIRED_COMM_TOOLS
            or server_node is not None
            or port is not None
            or bool(peer_map)
        )
    )

    node_args: dict[str, list[str]] = {k: [] for k in targets}
    has_role = _has_flag(base_args, ("--role",))
    has_peer = _has_flag(base_args, ("--peer", "--peer-host"))
    has_port = _has_flag(base_args, ("--port",))
    has_hca = _has_flag(base_args, ("--hca",))

    if has_port:
        existing_ports = [v.strip() for v in _extract_all_flag_values(base_args, ("--port",))]
        if len(set(existing_ports)) > 1:
            raise ValueError(
                f"conflicting --port values in base args: {existing_ports!r}"
            )
        if port is not None:
            for existing_port in existing_ports:
                if existing_port != str(int(port)):
                    raise ValueError(
                        f"conflicting --port values: base args specify --port {existing_port!r} while port={int(port)} was passed"
                    )
    if len(targets) > 1 and has_role:
        raise ValueError(
            "contradictory shared --role flag cannot be applied to all fleet nodes; use --server-node for paired runs"
        )
    if len(targets) > 1 and has_peer:
        raise ValueError(
            "contradictory shared --peer/--peer-host flag cannot be applied to all fleet nodes; use --peer-map"
        )

    is_single_hca_perftest = tool_val in _PAIRED_COMM_TOOLS
    if paired_mode:
        srv = server_node if server_node is not None else targets[0]
        cli = targets[1] if targets[0] == srv else targets[0]
        srv_rdma = nodes[srv].get("rdma_fabric") if isinstance(nodes[srv].get("rdma_fabric"), dict) else {}
        default_peer = (
            srv_rdma.get("ip")
            or srv_rdma.get("peer_ip")
            or nodes[srv]["host"]
        )
        node_args[srv].extend(["--role", "server"])
        node_args[cli].extend(["--role", "client"])
        cli_peer = (peer_map or {}).get(cli) or default_peer
        node_args[cli].extend(["--peer", _token(cli_peer, r"[A-Za-z0-9.:-]+")])
        if port is not None and not has_port:
            for k in targets:
                node_args[k].extend(["--port", str(int(port))])
    else:
        if port is not None and not has_port:
            for k in targets:
                node_args[k].extend(["--port", str(int(port))])
        if peer_map and not has_peer:
            for nk, pv in peer_map.items():
                node_args[nk].extend(["--peer", _token(pv, r"[A-Za-z0-9.:-]+")])

    if not has_hca:
        for k in targets:
            if hca_map and k in hca_map:
                spec_str = _normalize_hca_spec(hca_map[k])
                if is_single_hca_perftest and "," in spec_str:
                    raise ValueError(
                        f"single-process perftest tool {tool_val!r} accepts one HCA per node in hca_map[{k!r}], got {spec_str!r}"
                    )
                node_args[k].extend(["--hca", spec_str])
            elif paired_mode:
                rdma = nodes[k].get("rdma_fabric")
                if isinstance(rdma, dict):
                    if rdma.get("hca"):
                        node_args[k].extend(["--hca", _normalize_hca_spec(rdma["hca"])])
                    elif isinstance(rdma.get("hcas"), list) and len(rdma["hcas"]) == 1:
                        node_args[k].extend(["--hca", _normalize_hca_spec(rdma["hcas"][0])])
                    elif isinstance(rdma.get("hcas"), list) and rdma["hcas"] and not is_single_hca_perftest:
                        node_args[k].extend(["--hca", _normalize_hca_spec(rdma["hcas"])])

    return {k: v for k, v in node_args.items() if v}


def plan_fleet_action(fleet, action, *, site=None, node=None, cluster=None, probed_rtt_ms=None,
                      args: Sequence[str] = (), hca: str | None = None,
                      server_node: str | None = None, port: int | None = None,
                      peer_map: dict[str, str] | None = None,
                      hca_map: dict[str, Any] | None = None):
    if action not in _ACTIONS or not isinstance(args, (list, tuple)) or any(
        not isinstance(arg, str) or "\0" in arg for arg in args
    ):
        raise ValueError("invalid action or arguments")
    if action == "status" and args:
        raise ValueError("read-only actions take no extra arguments")
    if action == "fabric" and args:
        # Allow validated --hca passthrough on fabric; reject arbitrary extra args
        i = 0
        while i < len(args):
            if args[i] == "--hca" and i + 1 < len(args):
                _normalize_hca_spec(args[i + 1])
                i += 2
            elif args[i].startswith("--hca="):
                _normalize_hca_spec(args[i].split("=", 1)[1])
                i += 1
            else:
                raise ValueError("read-only actions take no extra arguments")
    eff_args = list(args)
    if hca is not None:
        norm_hca = _normalize_hca_spec(hca)
        if not _has_flag(eff_args, ("--hca",)):
            eff_args.extend(["--hca", norm_hca])
    try:
        fleet = load_fleet_config(fleet)
    except _BlockedTransport as exc:
        if action != "comm-bench":
            raise
        return dict(schema=FLEET_PLAN_SCHEMA, action=action, **_denial(str(exc)))
    if action == "comm-bench":
        if not cluster or node or site:
            raise ValueError("collective requires exactly one cluster")
        gate = validate_cluster_locality(fleet, cluster, probed_rtt_ms=probed_rtt_ms)
        if not gate["ok"]:
            return dict(schema=FLEET_PLAN_SCHEMA, action=action, **gate)
    if action in ("profile", "pick") and (not node or cluster):
        raise ValueError("profile and pick require a single node")
    nodes = fleet["nodes"]
    if cluster is not None and cluster not in fleet["clusters"]:
        raise ValueError("unknown cluster")
    members = fleet["clusters"][cluster]["nodes"] if cluster is not None else nodes
    targets = [k for k in members if (node is None or k == node)
               and (site is None or nodes[k]["site"] == site)]
    if not targets:
        raise ValueError("empty fleet selection")
    targets.sort(key=lambda k: (nodes[k]["site"], k))
    plan = dict(schema=FLEET_PLAN_SCHEMA, action=action, targets=targets, cluster=cluster,
                args=eff_args, probed_rtt_ms=probed_rtt_ms, ok=True, exit_code=0)
    if action == "comm-bench":
        node_args = _build_comm_bench_node_args(
            targets,
            nodes,
            eff_args,
            server_node=server_node,
            port=port,
            peer_map=peer_map,
            hca_map=hca_map,
        )
        if node_args:
            plan["node_args"] = node_args
    plan["plan_sha256"] = hashlib.sha256(_canonical([fleet, plan])).hexdigest()
    return plan


@contextmanager
def _capture():
    """Drain both pipes concurrently. Close on overflow without retaining excess bytes."""
    buffers = [bytearray(), bytearray()]
    writers, readers = [], []

    def drain(fd, buf):
        with os.fdopen(fd, "rb", buffering=0) as stream:
            while len(buf) <= _LIMIT:
                chunk = stream.read(min(65536, _LIMIT + 1 - len(buf)))
                if not chunk:
                    break
                buf.extend(chunk)

    try:
        for buf in buffers:
            read, write = os.pipe()
            writers.append(write)
            thread = threading.Thread(target=drain, args=(read, buf), daemon=True)
            readers.append(thread)
            thread.start()
        yield writers, buffers
    finally:
        for fd in writers:
            os.close(fd)
        for thread in readers:
            thread.join(timeout=1)
    if any(t.is_alive() for t in readers) or any(len(b) > _LIMIT for b in buffers):
        raise ValueError("incomplete or oversized output")


def _run_bounded(argv, **kwargs):
    with _capture() as (writers, buffers):
        proc = subprocess.run(argv, stdout=writers[0], stderr=writers[1], **kwargs)
    proc.stdout, proc.stderr = buffers
    return proc


def _text(value):
    if len(value) > _LIMIT:
        raise ValueError("oversized SSH output")
    return value if isinstance(value, str) else value.decode("utf-8")


class SSHTransport:
    def __init__(self, exec_fn=None):
        self.exec_fn = exec_fn or _run_bounded

    def run(self, node, command, *, connect_s=10, timeout_s=300):
        _, port = _endpoint(node)
        target = (node["user"] + "@" if "user" in node else "") + node["host"]
        binary = node.get("cuda_xray_bin", "cuda-xray")
        direct = command[:1] == [binary] and command[1:2] in (["worker-status"], ["fabric-info"])
        managed = command[:3] == ["python3", "-m", "cuda_xray.fleet"] and command[3:4] in (
            ["prepare"], ["execute"], ["cleanup"])
        if not (direct or managed):
            raise ValueError("unknown remote command")
        argv = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={_integer(connect_s, 30)}",
                "-o", "StrictHostKeyChecking=accept-new", "-o", "ForwardAgent=no",
                "-o", "ClearAllForwardings=yes", "-o", "ControlMaster=no",
                "-o", "NumberOfPasswordPrompts=0", "-p", str(port), "--", target, shlex.join(command)]
        proc = self.exec_fn(argv, shell=False, stdin=subprocess.DEVNULL,
                            timeout=_integer(timeout_s, 3600), check=False)
        err = _text(proc.stderr or "")
        if proc.returncode not in (0, 2):
            raise RuntimeError(f"SSH exit {proc.returncode}: {err[:512]}")
        receipt = _decode(_text(proc.stdout))
        if proc.returncode:
            if command[1] == "worker-status":
                receipt["safe_to_benchmark"] = False
            else:
                receipt["ok"] = False
        return receipt


def run_remote_command(node, command, *, exec_fn=None, connect_s=10, timeout_s=300):
    return SSHTransport(exec_fn).run(node, command, connect_s=connect_s, timeout_s=timeout_s)


def _status_command(node):
    cmd = [node.get("cuda_xray_bin", "cuda-xray"), "worker-status", "--strict-inventory"]
    if "gpu_lock_path" in node:
        cmd.extend(["--lock-path", node["gpu_lock_path"]])
    if "device_uuid" in node:
        cmd.extend(["--device-uuid", node["device_uuid"]])
    if "reservation_check_cmd" in node:
        cmd.extend(["--reservation-cmd", json.dumps(node["reservation_check_cmd"])])
    return cmd


def _fabric_command(node, extra_args=()):
    cmd = [node.get("cuda_xray_bin", "cuda-xray"), "fabric-info"]
    if "chip" in node and not _has_flag(extra_args, ("--chip",)):
        cmd.extend(["--chip", _token(node["chip"], r"[a-zA-Z0-9_. -]+")])
    has_explicit_hca = _has_flag(extra_args, ("--hca",))
    rdma = node.get("rdma_fabric")
    if not has_explicit_hca and isinstance(rdma, dict):
        hca = rdma.get("hca")
        hcas = rdma.get("hcas")
        if hca is not None:
            cmd.extend(["--hca", _token(hca, r"[A-Za-z0-9_.-]+")])
        elif isinstance(hcas, list) and len(hcas) == 1:
            cmd.extend(["--hca", _token(hcas[0], r"[A-Za-z0-9_.-]+")])
        # When multiple HCAs exist in rdma_fabric["hcas"], omit --hca so fabric-info
        # inspects and reports all active HCAs by default instead of picking only hcas[0].
    cmd.extend(extra_args)
    return cmd


def _authorized(status, hook):
    return (status.get("ok", True) is True and status.get("safe_to_benchmark") is True
            and status.get("reservation_blocked", None if hook else False) is False)


def _reason(exc):
    return f"{type(exc).__name__}: {exc}"


def _run(fleet, action, *, exec_fn=None, transport=None, **options):
    try:
        fleet = load_fleet_config(fleet)
    except _BlockedTransport as exc:
        if action != "comm-bench":
            raise
        return dict(schema=FLEET_RUN_SCHEMA, nodes={}, action=action, **_denial(str(exc)))
    plan = plan_fleet_action(fleet, action, **options)
    result = {**plan, "schema": FLEET_RUN_SCHEMA, "nodes": {}}
    if not plan["ok"]:
        return result
    policy, nodes = fleet["policy"], fleet["nodes"]
    targets, records = plan["targets"], result["nodes"]
    timeout = policy["command_timeout_s"]
    ssh = transport or SSHTransport(exec_fn)
    run_id = result["run_id"] = secrets.token_hex(16)
    prepared = []
    managed = action not in ("status", "fabric")
    for key in targets:
        records[key] = dict(state="PENDING", site=nodes[key]["site"],
                            **{field: nodes[key].get(field) for field in _PROVENANCE})

    def remote(key, phase):
        host = nodes[key]
        if phase == "prepare" or action == "status":
            cmd = _status_command(host)
        elif phase == "cleanup":
            cmd = []
        elif action == "fabric":
            cmd = _fabric_command(host, plan["args"])
        else:
            node_extra = (plan.get("node_args") or {}).get(key, ())
            cmd = [host.get("cuda_xray_bin", "cuda-xray"), _ACTIONS[action], *plan["args"], *node_extra]
        if managed:
            cmd = ["python3", "-m", "cuda_xray.fleet", phase, run_id,
                   host.get("gpu_lock_path", DEFAULT_LOCK_PATH), str(timeout),
                   host.get("device_uuid", ""), *cmd]
        return ssh.run(host, cmd, connect_s=policy["ssh_connect_timeout_s"],
                       timeout_s=min(10, timeout) if phase == "cleanup" else timeout)

    def fail(code, exit_code=2):
        result.update(ok=False, code=code, exit_code=exit_code)

    def record(key, receipt):
        row = records[key]
        row["receipt"] = receipt
        for field in _PROVENANCE:
            if receipt.get(field) is not None:
                if row[field] is not None and row[field] != receipt[field]:
                    raise ValueError(f"{field} provenance mismatch")
                row[field] = receipt[field]
        if receipt.get("ok") is not True:
            raise ValueError("remote verification failed")
        row["state"] = "COMPLETE"

    if not managed:
        for key in targets:
            try:
                receipt = remote(key, "read")
                record(key, receipt)
                if action == "status" and not _authorized(receipt, "reservation_check_cmd" in nodes[key]):
                    fail("RESERVATION_HELD" if receipt.get("reservation_blocked") else "REMOTE_GPU_BUSY")
            except Exception as exc:
                records[key].update(state="FAILED", error=_reason(exc))
                fail("REMOTE_READ_FAILED", 2 if "receipt" in records[key] else 1)
        return result

    pool = None
    try:
        for key in targets:
            status = remote(key, "prepare")
            records[key]["preflight"] = status
            if not _authorized(status, "reservation_check_cmd" in nodes[key]):
                records[key]["state"] = "DENIED"
                fail("RESERVATION_HELD" if status.get("reservation_blocked") else "REMOTE_GPU_BUSY")
                return result
            prepared.append(key)
            records[key]["state"] = "PREPARED"

        # Collective participants must launch concurrently. Cleanup uses fresh SSH
        # connections so a lost workload connection cannot prevent cancellation.
        pool = ThreadPoolExecutor(max_workers=len(targets))
        futures = {}
        for key in targets:
            records[key]["state"] = "RUNNING"
            futures[pool.submit(remote, key, "execute")] = key
        for future in as_completed(futures):
            key = futures[future]
            record(key, future.result())
    except (Exception, KeyboardInterrupt) as exc:
        records[key].update(state="FAILED", error=_reason(exc))
        if pool is None:
            prepared.append(key)  # Lost prepare response may conceal an acquired claim.
        fail("REMOTE_GPU_BUSY" if pool is None else "REMOTE_WORKLOAD_FAILED")
    finally:
        for key in reversed(prepared):
            row = records[key]
            try:
                proof = remote(key, "cleanup")
                row["cleanup"] = proof
                if (proof.get("ok") is not True or proof.get("run_id") != run_id
                        or proof.get("group_empty") is not True or proof.get("released") is not True):
                    raise RuntimeError(proof.get("reason", "missing cleanup proof"))
                if row["state"] in ("PREPARED", "RUNNING"):
                    row["state"] = "ROLLED_BACK"
            except (Exception, KeyboardInterrupt) as exc:
                row.update(state="QUARANTINED", quarantine_reason=_reason(exc))
                fail("QUARANTINED")
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)
    return result


def run_fleet_status(fleet, **options):
    return _run(fleet, "status", **options)


def run_fleet_fabric(fleet, **options):
    return _run(fleet, "fabric", **options)


def run_fleet_profile(fleet, node, **options):
    return _run(fleet, "profile", node=node, **options)


def run_fleet_pick(fleet, node, **options):
    return _run(fleet, "pick", node=node, **options)


def run_fleet_comm_bench(fleet, cluster, **options):
    return _run(fleet, "comm-bench", cluster=cluster, **options)


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_group(child):
    """Bound TERM and KILL grace periods. Never signal a PID loaded from disk."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            child.poll()
            return
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            child.poll()
            if not _group_exists(child.pid):
                return
            time.sleep(0.05)
    raise RuntimeError("process group still present after KILL")


def _supervise(cmd, timeout, cancel, env, mark_empty):
    """Hold the claim until the entire session's original process group exits."""
    with _capture() as (writers, buffers):
        child = subprocess.Popen(cmd, start_new_session=True, shell=False, env=env,
                                 stdin=subprocess.DEVNULL, stdout=writers[0], stderr=writers[1])
        try:
            deadline = time.monotonic() + timeout
            # Leave the leader unreaped until cleanup begins so its PID stays owned.
            while os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                if cancel.exists():
                    raise RuntimeError("controller cancelled run")
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                time.sleep(0.05)
        finally:
            _stop_group(child)
            mark_empty()
    receipt = _decode(_text(buffers[0]))
    if child.returncode:
        receipt.update(ok=False, returncode=child.returncode)
    return receipt


def _worker(phase, run_id, lock, timeout, device, *command):
    """Fixed remote entry point. State transitions are serialized with flock.

    Cleanup sets a run-specific cancellation marker before acquiring the mutex.
    A crashed supervisor leaves RUNNING on disk, which prevents reuse even
    after the kernel releases its mutex. A completed claim cannot execute twice.
    """
    import fcntl

    if not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("invalid run ID")
    timeout = _integer(int(timeout), 3600)
    path = resolve_gpu_lock_path(lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = path.with_name(path.name + ".fleet")
    cancel = state.with_suffix(".cancel-" + run_id)
    if phase == "cleanup":
        cancel.touch(mode=0o600)
    with state.with_suffix(".fleet-mutex").open("a") as mutex:
        deadline = time.monotonic() + (5 if phase == "cleanup" else 0)
        while True:
            try:
                fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return dict(ok=False, safe_to_benchmark=False, reason="fleet mutex busy")
                time.sleep(0.05)
        def transition(value):
            # A crash while writing must never turn a RUNNING claim into an empty file.
            pending = state.with_suffix(".fleet-" + run_id)
            with pending.open("x", encoding="ascii") as stream:
                stream.write(run_id + " " + value)
            pending.replace(state)

        current = state.read_text() if state.exists() else None
        if phase == "prepare":
            if current is not None or cancel.exists():
                return dict(ok=False, safe_to_benchmark=False, reason="fleet claim unavailable")
            if command[1:3] != ("worker-status", "--strict-inventory"):
                raise ValueError("strict preflight required")
            probe = _run_bounded(command, shell=False, stdin=subprocess.DEVNULL, timeout=timeout)
            status = _decode(_text(probe.stdout))
            if probe.returncode:
                status["safe_to_benchmark"] = False
            if _authorized(status, "--reservation-cmd" in command) and not cancel.exists():
                transition("READY")
            else:
                status["safe_to_benchmark"] = False
            return status
        if phase == "cleanup":
            if current not in (run_id + " READY", run_id + " EMPTY"):
                return dict(ok=False, reason="no owned claim with confirmed empty group")
            state.unlink()
            cancel.unlink(missing_ok=True)
            return dict(ok=True, run_id=run_id, group_empty=True, released=True)
        if (phase != "execute" or current != run_id + " READY" or cancel.exists()
                or command[1] not in ("profile", "pick", "comm-bench")):
            raise ValueError("unprepared or cancelled workload")
        env = dict(os.environ, CUDA_XRAY_GPU_LOCK=str(path))
        if device:
            env["CUDA_VISIBLE_DEVICES"] = device
        transition("RUNNING")
        return _supervise(command, timeout, cancel, env, lambda: transition("EMPTY"))


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    print(json.dumps(_worker(*sys.argv[1:]), allow_nan=False))
