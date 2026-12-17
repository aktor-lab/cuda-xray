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

from .chip_profiles import CHIP_PROFILES, validate_chip_arch
from .gpu_guard import DEFAULT_LOCK_PATH, device_lock_path, resolve_gpu_lock_path, validate_reservation_argv

FLEET_SCHEMA = "cuda-xray-fleet/1"
FLEET_PLAN_SCHEMA = "cuda-xray-fleet-plan/1"
FLEET_RUN_SCHEMA = "cuda-xray-fleet-run/1"
FLEET_DISCOVER_SCHEMA = "cuda-xray-fleet-discover/1"
_LIMIT = 1024**2
_ID = r"[A-Za-z][A-Za-z0-9_.-]{0,63}"
_BLOCK = "CROSS_SITE_COLLECTIVE_BLOCKED"
_POLICY = dict(max_collective_rtt_ms=0.5, ssh_connect_timeout_s=10, command_timeout_s=300,
               require_reservation_clear=True, allow_cross_site_collectives=False)
_ACTIONS = {"status": "worker-status", "fabric": "fabric-info", "topo": "topo-info",
            "profile": "profile", "pick": "pick", "comm-bench": "comm-bench"}
_PROVENANCE = ("host_isa", "chip", "arch", "device_uuid")
_DEFAULT_MASTER_PORT = 29500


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


def _validate_proxy_jump(value: Any) -> str:
    """Strictly validate an SSH ``-J`` proxy jump specification (comma-separated safe jump hops, no leading '-')."""
    if not isinstance(value, str) or not value or value.startswith("-") or "\0" in value:
        raise ValueError(f"invalid proxy_jump {value!r}")
    hops = value.split(",")
    if not hops or any(not h for h in hops):
        raise ValueError(f"invalid proxy_jump {value!r}")
    for hop in hops:
        if hop.startswith("-") or not re.fullmatch(r"[A-Za-z0-9._@:\[\]-]+", hop):
            raise ValueError(f"invalid proxy_jump hop {hop!r}")
    return value


def _validate_identity_file(value: Any) -> str:
    """Strictly validate an SSH ``-i`` identity file path (safe path chars only, no whitespace or leading '-')."""
    if not isinstance(value, str) or not value or value.startswith("-") or "\0" in value:
        raise ValueError(f"invalid identity_file {value!r}")
    if not re.fullmatch(r"[A-Za-z0-9_./~+@-]+", value):
        raise ValueError(f"invalid identity_file {value!r}")
    return value


def _positive_number(value: Any, *, maximum: float = 1048576.0, label: str = "number") -> float:
    if type(value) not in (int, float) or not (0 < value <= maximum) or not math.isfinite(value):
        raise ValueError(f"invalid {label}: expected positive finite number <= {maximum}")
    return float(value)


def _gpu_index_int(value: Any) -> int:
    if type(value) is not int or not (0 <= value <= 63):
        raise ValueError(f"invalid gpu_index {value!r}; expected integer in 0..63")
    return value


def _parse_cluster_member(member: Any, nodes: dict[str, dict[str, Any]]) -> tuple[str, int | None, dict[str, Any] | None]:
    """Parse a cluster member token (either ``node_id`` or ``node_id:gpu_index``)."""
    if not isinstance(member, str) or not member or member.startswith("-"):
        raise ValueError(f"invalid cluster member {member!r}")
    if ":" in member:
        node_id, idx_raw = member.split(":", 1)
        _token(node_id)
        if node_id not in nodes:
            raise ValueError("unknown cluster member")
        if not re.fullmatch(r"\d+", idx_raw):
            raise ValueError(f"invalid gpu_index in cluster member {member!r}")
        gpu_idx = _gpu_index_int(int(idx_raw))
        node = nodes[node_id]
        dev_list = node.get("devices")
        matched_dev: dict[str, Any] | None = None
        if isinstance(dev_list, list):
            for d in dev_list:
                if int(d["gpu_index"]) == gpu_idx:
                    matched_dev = d
                    break
            if matched_dev is None:
                raise ValueError(f"gpu_index {gpu_idx} not declared in node {node_id!r} devices")
        return node_id, gpu_idx, matched_dev
    _token(member)
    if member not in nodes:
        raise ValueError("unknown cluster member")
    return member, None, None


def _endpoint(node):
    if node.get("transport", "ssh") not in ("ssh", "local"):
        raise ValueError("unknown fleet transport")
    if node.get("transport") == "local" and (
        node.get("host") != "localhost" or any(k in node for k in ("port", "user", "proxy_jump", "identity_file"))
    ):
        raise ValueError("local transport requires localhost without SSH options")
    host = _token(node.get("host"), r"[A-Za-z0-9._:-]+").lower().rstrip(".")
    if not host:
        raise ValueError("empty host")
    if "user" in node:
        _token(node["user"], r"[A-Za-z0-9._-]+")
    for field in ("cuda_xray_bin", "gpu_lock_path"):
        if field in node:
            _token(node[field], r"[A-Za-z0-9_./~+@:-]+")
    if "proxy_jump" in node and node["proxy_jump"] is not None:
        _validate_proxy_jump(node["proxy_jump"])
    if "identity_file" in node and node["identity_file"] is not None:
        _validate_identity_file(node["identity_file"])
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
                       "gpu_lock_path", "reservation_check_cmd", "rdma_fabric",
                       "devices", "allow_gui_procs", "max_gui_mib",
                       "proxy_jump", "identity_file", "transport"), ("host", "site"))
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
        if "allow_gui_procs" in node and type(node["allow_gui_procs"]) is not bool:
            raise ValueError("allow_gui_procs must be boolean")
        if "max_gui_mib" in node and node["max_gui_mib"] is not None:
            _positive_number(node["max_gui_mib"], maximum=1048576.0, label="max_gui_mib")
        if "devices" in node and node["devices"] is not None:
            devs = node["devices"]
            if not isinstance(devs, list) or not devs:
                raise ValueError("devices must be a non-empty list")
            seen_gidx: set[int] = set()
            seen_duuid: set[str] = set()
            for dev in devs:
                _fields(dev, ("gpu_index", "device_uuid", "chip", "arch", "vram_gb"), ("gpu_index",))
                gidx = _gpu_index_int(dev["gpu_index"])
                if gidx in seen_gidx:
                    raise ValueError(f"duplicate gpu_index {gidx} in node devices")
                seen_gidx.add(gidx)
                for df in ("chip", "arch"):
                    if df in dev and dev[df] is not None:
                        _token(dev[df], r"[a-zA-Z0-9_. -]+")
                validate_chip_arch(dev.get("chip"), dev.get("arch"))
                if "device_uuid" in dev:
                    du = _token(dev["device_uuid"], r"[A-Za-z0-9._-]+").lower()
                    if du in seen_duuid:
                        raise ValueError("duplicate device_uuid in node devices")
                    seen_duuid.add(du)
                if "vram_gb" in dev and dev["vram_gb"] is not None:
                    _positive_number(dev["vram_gb"], maximum=65536.0, label="vram_gb")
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
        seen_whole_endpoints: set[tuple[str, int]] = set()
        seen_endpoint_gpus: set[tuple[tuple[str, int], int]] = set()
        seen_endpoints_with_gpus: set[tuple[str, int]] = set()
        devices: set[str] = set()
        for member in members:
            node_id, gpu_idx, dev_obj = _parse_cluster_member(member, nodes)
            node = nodes[node_id]
            endpoint = _endpoint(node)
            if gpu_idx is None:
                if endpoint in seen_whole_endpoints or endpoint in seen_endpoints_with_gpus:
                    raise ValueError("duplicate physical endpoint or GPU")
                seen_whole_endpoints.add(endpoint)
                device = node.get("device_uuid", "").lower()
            else:
                if endpoint in seen_whole_endpoints or (endpoint, gpu_idx) in seen_endpoint_gpus:
                    raise ValueError("duplicate physical endpoint or GPU")
                seen_endpoint_gpus.add((endpoint, gpu_idx))
                seen_endpoints_with_gpus.add(endpoint)
                device = (dev_obj.get("device_uuid", "") if isinstance(dev_obj, dict) else "").lower()
            if device and device in devices:
                raise ValueError("duplicate physical endpoint or GPU")
            if device:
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
    for member in cluster["nodes"]:
        node_id, _gidx, _dev = _parse_cluster_member(member, fleet["nodes"])
        if fleet["nodes"][node_id]["site"] != cluster["site"]:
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


def _target_node_and_gpu(target: str, nodes: dict[str, dict[str, Any]]) -> tuple[str, int | None, dict[str, Any] | None]:
    return _parse_cluster_member(target, nodes)


def _build_comm_bench_placement(
    targets: Sequence[str],
    nodes: dict[str, dict[str, Any]],
    *,
    port: int | None = None,
    tp: int | None = None,
    pp: int | None = None,
    ep: int | None = None,
) -> dict[str, Any]:
    """Build deterministic N-rank placement metadata (rank, world_size, master_addr/port, CUDA_VISIBLE_DEVICES, TP/PP/EP groups)."""
    world_size = len(targets)
    for label, val in (("tp", tp), ("pp", pp), ("ep", ep)):
        if val is not None:
            _integer(val, 4096)
    if any(v is not None for v in (tp, pp, ep)):
        eff_tp = int(tp) if tp is not None else 1
        eff_pp = int(pp) if pp is not None else 1
        eff_ep = int(ep) if ep is not None else 1
        if eff_tp * eff_pp * eff_ep != world_size:
            raise ValueError(
                f"parallelism product tp*pp*ep ({eff_tp}*{eff_pp}*{eff_ep}={eff_tp * eff_pp * eff_ep}) "
                f"must equal world_size ({world_size})"
            )
    else:
        eff_tp, eff_pp, eff_ep = world_size, 1, 1

    first_node_id, _, _ = _target_node_and_gpu(targets[0], nodes)
    first_node = nodes[first_node_id]
    first_rdma = first_node.get("rdma_fabric") if isinstance(first_node.get("rdma_fabric"), dict) else {}
    master_addr = str(first_rdma.get("ip") or first_node["host"])
    master_port = int(port) if port is not None else _DEFAULT_MASTER_PORT

    local_counts: dict[str, int] = {}
    ranks: list[dict[str, Any]] = []
    for r_idx, tgt in enumerate(targets):
        node_id, gpu_idx, dev_obj = _target_node_and_gpu(tgt, nodes)
        node = nodes[node_id]
        local_rank = local_counts.get(node_id, 0)
        local_counts[node_id] = local_rank + 1

        if gpu_idx is not None:
            cvd = str(gpu_idx)
        elif node.get("device_uuid"):
            cvd = str(node["device_uuid"])
        else:
            cvd = str(local_rank)

        tp_rank = r_idx % eff_tp
        ep_rank = (r_idx // eff_tp) % eff_ep
        pp_rank = r_idx // (eff_tp * eff_ep)
        tp_group = [pp_rank * (eff_ep * eff_tp) + ep_rank * eff_tp + t for t in range(eff_tp)]
        ep_group = [pp_rank * (eff_ep * eff_tp) + e * eff_tp + tp_rank for e in range(eff_ep)]
        pp_group = [p * (eff_ep * eff_tp) + ep_rank * eff_tp + tp_rank for p in range(eff_pp)]

        ranks.append({
            "rank": r_idx,
            "target": tgt,
            "node": node_id,
            "local_rank": local_rank,
            "gpu_index": gpu_idx,
            "device_uuid": ((dev_obj or {}).get("device_uuid") if gpu_idx is not None else node.get("device_uuid")),
            "world_size": world_size,
            "master_addr": master_addr,
            "master_port": master_port,
            "cuda_visible_devices": cvd,
            "tp_rank": tp_rank,
            "pp_rank": pp_rank,
            "ep_rank": ep_rank,
            "tp_group": tp_group,
            "pp_group": pp_group,
            "ep_group": ep_group,
        })

    return {
        "world_size": world_size,
        "master_addr": master_addr,
        "master_port": master_port,
        "parallelism": {"tp": eff_tp, "pp": eff_pp, "ep": eff_ep},
        "ranks": ranks,
    }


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
    if tool_val.startswith(("nccl-", "nccl_")):
        # The placement port belongs to the launcher, never to nccl-tests.
        port = None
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
        srv_nid, _, _ = _target_node_and_gpu(srv, nodes)
        srv_rdma = nodes[srv_nid].get("rdma_fabric") if isinstance(nodes[srv_nid].get("rdma_fabric"), dict) else {}
        default_peer = (
            srv_rdma.get("ip")
            or srv_rdma.get("peer_ip")
            or nodes[srv_nid]["host"]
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
                k_nid, _, _ = _target_node_and_gpu(k, nodes)
                rdma = nodes[k_nid].get("rdma_fabric")
                if isinstance(rdma, dict):
                    if rdma.get("hca"):
                        node_args[k].extend(["--hca", _normalize_hca_spec(rdma["hca"])])
                    elif isinstance(rdma.get("hcas"), list) and len(rdma["hcas"]) == 1:
                        node_args[k].extend(["--hca", _normalize_hca_spec(rdma["hcas"][0])])
                    elif isinstance(rdma.get("hcas"), list) and rdma["hcas"] and not is_single_hca_perftest:
                        node_args[k].extend(["--hca", _normalize_hca_spec(rdma["hcas"])])

    return {k: v for k, v in node_args.items() if v}


def _permitted_peers(targets, nodes):
    """Use only cluster-owned addresses. A peer_ip is a destination, not ownership."""
    members = {_target_node_and_gpu(k, nodes)[0] for k in targets}
    site = nodes[next(iter(members))]["site"]
    local, foreign = set(), set()
    for nid, node in nodes.items():
        addresses = {_endpoint(node)[0]}
        ip = (node.get("rdma_fabric") or {}).get("ip")
        if ip:
            addresses.add(_endpoint({"host": ip})[0])
        if nid in members:
            local.update(addresses)
        elif node["site"] != site:
            foreign.update(addresses)
    return local - foreign


def plan_fleet_action(fleet, action, *, site=None, node=None, cluster=None, probed_rtt_ms=None,
                      args: Sequence[str] = (), hca: str | None = None,
                      server_node: str | None = None, port: int | None = None,
                      peer_map: dict[str, str] | None = None,
                      hca_map: dict[str, Any] | None = None,
                      tp: int | None = None, pp: int | None = None, ep: int | None = None):
    if action not in _ACTIONS or not isinstance(args, (list, tuple)) or any(
        not isinstance(arg, str) or "\0" in arg for arg in args
    ):
        raise ValueError("invalid action or arguments")
    if action in ("status", "topo") and args:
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

    if cluster is not None:
        raw_members = fleet["clusters"][cluster]["nodes"]
        if action in ("status", "fabric", "topo"):
            # Host-level read-only probes deduplicate to unique host node IDs
            member_ids = list(dict.fromkeys(_target_node_and_gpu(m, nodes)[0] for m in raw_members))
        else:
            member_ids = list(raw_members)
    else:
        member_ids = list(nodes.keys())

    targets: list[str] = []
    for k in member_ids:
        nid, _gidx, _dev = _target_node_and_gpu(k, nodes)
        if (node is None or k == node or nid == node) and (site is None or nodes[nid]["site"] == site):
            targets.append(k)
    if not targets:
        raise ValueError("empty fleet selection")

    def _sort_key(k: str) -> tuple[str, str, int]:
        nid, gidx, _ = _target_node_and_gpu(k, nodes)
        return (nodes[nid]["site"], nid, -1 if gidx is None else gidx)

    targets.sort(key=_sort_key)
    plan = dict(schema=FLEET_PLAN_SCHEMA, action=action, targets=targets, cluster=cluster,
                args=eff_args, probed_rtt_ms=probed_rtt_ms, ok=True, exit_code=0)
    if action == "comm-bench":
        allowed = _permitted_peers(targets, nodes)
        peers = _extract_all_flag_values(eff_args, ("--peer", "--peer-host"))
        if isinstance(peer_map, dict):
            peers.extend(peer_map.values())
        if any(_endpoint({"host": peer})[0] not in allowed for peer in peers):
            return dict(schema=FLEET_PLAN_SCHEMA, action=action, **_denial("peer outside cluster"))
        node_args = _build_comm_bench_node_args(
            targets,
            nodes,
            eff_args,
            server_node=server_node,
            port=port,
            peer_map=peer_map,
            hca_map=hca_map,
        )
        for argv in node_args.values():
            for peer in _extract_all_flag_values(argv, ("--peer", "--peer-host")):
                if _endpoint({"host": peer})[0] not in allowed:
                    return dict(schema=FLEET_PLAN_SCHEMA, action=action, **_denial("peer outside cluster"))
        if node_args:
            plan["node_args"] = node_args
        plan["placement"] = _build_comm_bench_placement(
            targets,
            nodes,
            port=port,
            tp=tp,
            pp=pp,
            ep=ep,
        )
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
        direct = command[:1] == [binary] and command[1:2] in (["worker-status"], ["fabric-info"], ["topo-info"])
        managed = command[:3] == ["python3", "-m", "cuda_xray.fleet"] and command[3:4] in (
            ["prepare"], ["execute"], ["cleanup"])
        isolated = command[:2] == [binary, "__fleet-worker"] and command[2:3] in (
            ["prepare"], ["execute"], ["cleanup"])
        if not (direct or managed or isolated):
            raise ValueError("unknown remote command")
        argv = ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={_integer(connect_s, 30)}",
                "-o", "StrictHostKeyChecking=accept-new", "-o", "ForwardAgent=no",
                "-o", "ClearAllForwardings=yes", "-o", "ControlMaster=no",
                "-o", "NumberOfPasswordPrompts=0", "-p", str(port)]
        if node.get("proxy_jump") is not None:
            argv.extend(["-J", _validate_proxy_jump(node["proxy_jump"])])
        if node.get("identity_file") is not None:
            argv.extend(["-i", _validate_identity_file(node["identity_file"])])
        argv.extend(["--", target, shlex.join(command)])
        local = node.get("transport") == "local"
        if local:
            argv = list(command)
        proc = self.exec_fn(argv, shell=False, stdin=subprocess.DEVNULL,
                            timeout=_integer(timeout_s, 3600), check=False)
        err = _text(proc.stderr or "")
        if proc.returncode not in (0, 2) or not (proc.stdout or b"").strip():
            label = "local" if local else "SSH"
            raise RuntimeError(f"{label} exit {proc.returncode}: {err[-512:] or 'empty response'}")
        receipt = _decode(_text(proc.stdout))
        if proc.returncode:
            if command[1] == "worker-status":
                receipt["safe_to_benchmark"] = False
            else:
                receipt["ok"] = False
        return receipt


def run_remote_command(node, command, *, exec_fn=None, connect_s=10, timeout_s=300):
    return SSHTransport(exec_fn).run(node, command, connect_s=connect_s, timeout_s=timeout_s)


def _status_command(node, *, gpu_index: int | None = None, device_uuid: str | None = None):
    cmd = [node.get("cuda_xray_bin", "cuda-xray"), "worker-status", "--strict-inventory"]
    if "gpu_lock_path" in node or gpu_index is not None:
        cmd.extend(["--lock-path", node.get("gpu_lock_path", DEFAULT_LOCK_PATH)])
    eff_uuid = device_uuid or (node.get("device_uuid") if gpu_index is None else None)
    if eff_uuid:
        cmd.extend(["--device-uuid", eff_uuid])
    if gpu_index is not None:
        cmd.extend(["--device-index", str(int(gpu_index))])
    if "reservation_check_cmd" in node:
        cmd.extend(["--reservation-cmd", json.dumps(node["reservation_check_cmd"])])
    if node.get("allow_gui_procs") is True:
        cmd.append("--allow-gui-procs")
        if node.get("max_gui_mib") is not None:
            cmd.extend(["--max-gui-mib", str(node["max_gui_mib"])])
    return cmd


def _topo_command(node):
    cmd = [node.get("cuda_xray_bin", "cuda-xray"), "topo-info"]
    if node.get("device_uuid") and not node.get("devices"):
        cmd.extend(["--device-uuid", node["device_uuid"]])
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
    return (status.get("ok", True) is True and status.get("exit_code", 0) == 0
            and status.get("safe_to_benchmark") is True
            and status.get("reservation_blocked", None if hook else False) is False)


def _reason(exc):
    return f"{type(exc).__name__}: {exc}"


def _inventory(receipt):
    rows = receipt.get("gpus")
    if (receipt.get("ok") is not True or receipt.get("exit_code", 0) != 0
            or not isinstance(rows, list) or not rows or not all(isinstance(g, dict) for g in rows)):
        raise ValueError(f"GPU inventory failed: {receipt.get('errors') or receipt.get('error') or 'no usable GPUs'}")
    return rows


def _resolve_targets(targets, nodes, ssh, policy, *, bound=False):
    """Resolve the entire selection before acquiring any claims."""
    inventories = {}
    resolved = {}
    seen = set()
    for key in targets:
        nid, index, dev = _target_node_and_gpu(key, nodes)
        node = nodes[nid]
        if nid not in inventories:
            receipt = ssh.run(node, _topo_command(node), connect_s=policy["ssh_connect_timeout_s"],
                              timeout_s=policy["command_timeout_s"])
            if bound:
                _check_topo_binding(node, receipt)
                if not receipt["gpus"][0].get("compute_cap"):
                    raise ValueError("unverified compute capability")
            inventory = {}
            uuids = set()
            for row in _inventory(receipt):
                idx = _gpu_index_int(row.get("index"))
                uuid = _token(row.get("uuid"), r"GPU-[A-Za-z0-9-]+")
                if idx in inventory or uuid.lower() in uuids:
                    raise ValueError("ambiguous GPU inventory")
                inventory[idx] = uuid
                uuids.add(uuid.lower())
            inventories[nid] = inventory
        inventory = inventories[nid]
        expected = (dev or {}).get("device_uuid") if index is not None else node.get("device_uuid")
        if index is None:
            declared = {d["gpu_index"]: d.get("device_uuid") for d in node.get("devices") or []}
            if expected:
                index = next((i for i, u in inventory.items() if u == expected), None)
            else:
                index = min(declared, default=0)
            if declared and (index not in declared or declared[index] not in (None, inventory.get(index))):
                raise ValueError(f"whole-node GPU conflicts with declared devices for {key}")
        uuid = inventory.get(index)
        if not uuid or (expected and expected != uuid) or uuid.lower() in seen:
            raise ValueError(f"missing, conflicting or duplicate GPU identity for {key}")
        seen.add(uuid.lower())
        resolved[key] = (index, uuid)
    return resolved


def _run(fleet, action, *, exec_fn=None, transport=None, dispatch=None, **options):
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
    managed = action not in ("status", "fabric", "topo")
    for key in targets:
        nid, gidx, dev_obj = _target_node_and_gpu(key, nodes)
        node_cfg = nodes[nid]
        prov = {
            "host_isa": node_cfg.get("host_isa"),
            "chip": (dev_obj.get("chip") if isinstance(dev_obj, dict) and dev_obj.get("chip") else node_cfg.get("chip")),
            "arch": (dev_obj.get("arch") if isinstance(dev_obj, dict) and dev_obj.get("arch") else node_cfg.get("arch")),
            "device_uuid": (dev_obj.get("device_uuid") if isinstance(dev_obj, dict) and dev_obj.get("device_uuid") else (None if gidx is not None else node_cfg.get("device_uuid"))),
        }
        records[key] = dict(state="PENDING", site=node_cfg["site"], **prov)

    resolved = {}
    if managed and (dispatch or any(":" in k or nodes[k].get("devices") for k in targets)):
        try:
            resolved = _resolve_targets(targets, nodes, ssh, policy, bound=bool(dispatch))
        except Exception as exc:
            result.update(ok=False, exit_code=2, code="GPU_IDENTITY_UNVERIFIED", error=_reason(exc))
            return result
        for key, (index, uuid) in resolved.items():
            records[key].update(gpu_index=index, device_uuid=uuid)
        for rank in result.get("placement", {}).get("ranks", []):
            index, uuid = resolved[rank["target"]]
            rank.update(gpu_index=index, device_uuid=uuid, cuda_visible_devices=uuid)

    def remote(key, phase):
        nid, _, _ = _target_node_and_gpu(key, nodes)
        host = nodes[nid]
        gidx, eff_uuid = resolved.get(key, (None, host.get("device_uuid")))
        if phase == "prepare" or action == "status":
            cmd = _status_command(host, gpu_index=gidx, device_uuid=eff_uuid)
        elif phase == "cleanup":
            cmd = []
        elif action == "fabric":
            cmd = _fabric_command(host, plan["args"])
        elif action == "topo":
            cmd = _topo_command(host)
        elif dispatch:
            cmd = [host.get("cuda_xray_bin", "cuda-xray"), "__fleet-pick",
                   _canonical(dict(dispatch, run_id=run_id, gpu_index=gidx)).decode()]
        else:
            node_extra = (plan.get("node_args") or {}).get(key, ())
            cmd = [host.get("cuda_xray_bin", "cuda-xray"), _ACTIONS[action], *plan["args"], *node_extra]
        if managed:
            base_lock = host.get("gpu_lock_path", DEFAULT_LOCK_PATH)
            lock_path = str(device_lock_path(Path(base_lock), eff_uuid)) if gidx is not None else base_lock
            dev_env = eff_uuid or ""
            prefix = ([host.get("cuda_xray_bin", "cuda-xray"), "__fleet-worker"] if dispatch
                      else ["python3", "-m", "cuda_xray.fleet"])
            cmd = [*prefix, phase, run_id, lock_path, str(timeout), dev_env, *cmd]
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
        if dispatch:
            from .fleet_dispatch import validate_pick
            validate_pick(receipt, dispatch, run_id)
        row["state"] = "COMPLETE"

    if not managed:
        for key in targets:
            nid, _, _ = _target_node_and_gpu(key, nodes)
            try:
                receipt = remote(key, "read")
                if action == "topo" and nodes[nid].get("device_uuid") and not nodes[nid].get("devices"):
                    _check_topo_binding(nodes[nid], receipt)
                record(key, receipt)
                if action == "status" and not _authorized(receipt, "reservation_check_cmd" in nodes[nid]):
                    fail("RESERVATION_HELD" if receipt.get("reservation_blocked") else "REMOTE_GPU_BUSY")
            except Exception as exc:
                records[key].update(state="FAILED", error=_reason(exc))
                fail("REMOTE_READ_FAILED", 2 if "receipt" in records[key] else 1)
        if action == "topo":
            result["topology_summary"] = _aggregate_fleet_topology(records)
        return result

    pool = None
    try:
        for key in targets:
            nid, _, _ = _target_node_and_gpu(key, nodes)
            status = remote(key, "prepare")
            records[key]["preflight"] = status
            if not _authorized(status, "reservation_check_cmd" in nodes[nid]):
                records[key]["state"] = "DENIED"
                fail("RESERVATION_HELD" if status.get("reservation_blocked") else "REMOTE_GPU_BUSY")
                return result
            prepared.append(key)
            if key in resolved:
                index, uuid = resolved[key]
                rows = _inventory(status)
                if (len(rows) != 1 or rows[0].get("uuid") != uuid
                        or _gpu_index_int(rows[0].get("index")) != index):
                    raise ValueError("preflight GPU identity mismatch")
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
        if pool is None and key not in prepared:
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


def _aggregate_fleet_topology(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    total_gpus = 0
    nodes_probed = 0
    per_node: dict[str, dict[str, Any]] = {}
    by_site: dict[str, dict[str, Any]] = {}
    all_diags: set[str] = set()

    for key, row in sorted(records.items()):
        site_id = str(row.get("site") or "unknown")
        by_site.setdefault(site_id, {"nodes": [], "total_gpus": 0})
        by_site[site_id]["nodes"].append(key)
        rec = row.get("receipt")
        if row.get("state") == "COMPLETE" and isinstance(rec, dict):
            nodes_probed += 1
            gc = int(rec.get("gpu_count") or len(rec.get("gpus") or []))
            total_gpus += gc
            by_site[site_id]["total_gpus"] += gc
            dcodes = list(rec.get("diagnostic_codes") or [])
            all_diags.update(str(c) for c in dcodes)
            per_node[key] = {
                "site": site_id,
                "host_isa": rec.get("host_isa"),
                "gpu_count": gc,
                "p2p_status": rec.get("p2p_status"),
                "diagnostic_codes": dcodes,
                "recommended_cuda_visible_devices": (rec.get("recommended_ordering") or {}).get("cuda_visible_devices"),
                "hcas": sorted((rec.get("hca_numa_map") or {}).keys()) or sorted(set((rec.get("nic_legend") or {}).values())),
            }
        else:
            per_node[key] = {
                "site": site_id,
                "state": row.get("state"),
                "error": row.get("error"),
            }

    return {
        "total_gpus": total_gpus,
        "nodes_probed": nodes_probed,
        "nodes_total": len(records),
        "by_site": by_site,
        "per_node": per_node,
        "diagnostic_codes": sorted(all_diags),
    }


def run_fleet_status(fleet, **options):
    return _run(fleet, "status", **options)


def run_fleet_fabric(fleet, **options):
    return _run(fleet, "fabric", **options)


def run_fleet_topo(fleet, **options):
    return _run(fleet, "topo", **options)


def run_fleet_profile(fleet, node, **options):
    return _run(fleet, "profile", node=node, **options)


def run_fleet_pick(fleet, node, **options):
    return _run(fleet, "pick", node=node, **options)


def run_fleet_comm_bench(fleet, cluster, **options):
    return _run(fleet, "comm-bench", cluster=cluster, **options)


def _sanitize_node_id(raw_host: str, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_host.strip()).strip("._-")
    if not base or not base[0].isalpha():
        base = f"node_{base}" if base else "node"
    base = base[:60]
    cand = base
    n = 2
    while cand in used:
        cand = f"{base[:56]}_{n}"
        n += 1
    used.add(cand)
    return cand


def _parse_discover_host_spec(raw: str, default_user: str | None, default_port: int) -> dict[str, Any]:
    s = str(raw or "").strip()
    if not s or s.startswith("-") or "\0" in s:
        raise ValueError(f"invalid host target {raw!r}")
    user = default_user
    host_port = s
    if "@" in s:
        user_part, host_port = s.split("@", 1)
        user = _token(user_part, r"[A-Za-z0-9._-]+")
    port = default_port
    host = host_port
    if ":" in host_port and host_port.count(":") == 1:
        h_part, p_part = host_port.rsplit(":", 1)
        if p_part.isdigit():
            host = h_part
            port = _integer(int(p_part), 65535)
    node_stub: dict[str, Any] = {"host": host, "port": port}
    if user is not None:
        node_stub["user"] = user
    _endpoint(node_stub)
    return node_stub


def _check_topo_binding(node, receipt):
    rows = _inventory(receipt)
    if node.get("host_isa") and node["host_isa"] != receipt.get("host_isa"):
        raise ValueError("host_isa provenance mismatch")
    if len(rows) != 1 or rows[0].get("uuid") != node["device_uuid"]:
        raise ValueError("device_uuid provenance mismatch")
    gpu = rows[0]
    if node.get("chip") and gpu.get("chip") != node["chip"]:
        # Some workstation drivers omit the edition. Only corroborate an
        # explicit UUID pin, never relabel the raw inventory or infer a SKU
        # from a family name or the current (adjustable) power limit.
        chip = node["chip"]
        if not (gpu.get("chip") is None
                and gpu.get("name") == "NVIDIA RTX PRO 4500 Blackwell"
                and chip in ("rtx_pro_4500_blackwell_workstation", "rtx_pro_4500_blackwell_server")
                and gpu.get("compute_cap") == "12.0"
                and 31000 <= (gpu.get("memory_total_mib") or 0) <= 32768
                and gpu.get("power_default_w") == gpu.get("power_max_w") == CHIP_PROFILES[chip].tdp_watts):
            raise ValueError("chip provenance mismatch")
    if node.get("arch") and gpu.get("compute_cap"):
        if node["arch"].rstrip("af") != "sm_" + str(gpu["compute_cap"]).replace(".", ""):
            raise ValueError("architecture mismatch")


def discover_configured(fleet, *, transport=None):
    """Re-probe an explicit inventory, preserving site, transport and reservation policy."""
    config = load_fleet_config(fleet)
    result = run_fleet_topo(config, transport=transport)
    reports, errors = [], []
    for nid, row in result["nodes"].items():
        host = config["nodes"][nid]
        report = dict(node_id=nid, host=host["host"], ok=row["state"] == "COMPLETE")
        if report["ok"]:
            report["gpu_count"] = len(row["receipt"]["gpus"])
        else:
            report["error"] = row.get("error", "incomplete probe")
            errors.append(f"{nid}: {report['error']}")
        reports.append(report)
    ok = result["ok"] and not errors
    return dict(schema=FLEET_DISCOVER_SCHEMA, ok=ok, exit_code=0 if ok else 2,
                fleet=config if ok else None, discovered_hosts=reports, errors=errors)


def discover_fleet(
    hosts: Sequence[str],
    *,
    site: str = "site_a",
    user: str | None = None,
    port: int = 22,
    proxy_jump: str | None = None,
    identity_file: str | None = None,
    cuda_xray_bin: str = "cuda-xray",
    exec_fn=None,
    transport=None,
    connect_s: int = 10,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Read-only SSH probe across one or more host targets emitting a validated draft ``cuda-xray-fleet/1`` JSON."""
    if not hosts:
        raise ValueError("discover_fleet requires at least one --host target")
    _token(site)
    _integer(port, 65535)
    _token(cuda_xray_bin, r"[A-Za-z0-9_./~+@:-]+")
    if user is not None:
        _token(user, r"[A-Za-z0-9._-]+")
    if proxy_jump is not None:
        _validate_proxy_jump(proxy_jump)
    if identity_file is not None:
        _validate_identity_file(identity_file)

    ssh = transport or SSHTransport(exec_fn)
    used_ids: set[str] = set()
    discovered_nodes: dict[str, dict[str, Any]] = {}
    discovered_clusters: dict[str, dict[str, Any]] = {}
    host_reports: list[dict[str, Any]] = []
    errors: list[str] = []
    rdma_capable_nodes: list[str] = []

    for raw_host in hosts:
        stub = _parse_discover_host_spec(raw_host, user, port)
        stub["cuda_xray_bin"] = cuda_xray_bin
        if proxy_jump is not None:
            stub["proxy_jump"] = proxy_jump
        if identity_file is not None:
            stub["identity_file"] = identity_file

        node_id = _sanitize_node_id(stub["host"], used_ids)
        try:
            topo_rec = ssh.run(stub, _topo_command(stub), connect_s=connect_s, timeout_s=timeout_s)
            gpus = _inventory(topo_rec)
        except Exception as exc:
            msg = f"{raw_host}: {_reason(exc)}"
            errors.append(msg)
            host_reports.append({"host": raw_host, "node_id": node_id, "ok": False, "error": msg})
            continue

        node_entry: dict[str, Any] = {
            "site": site,
            "host": stub["host"],
            "port": stub["port"],
        }
        if "user" in stub:
            node_entry["user"] = stub["user"]
        if proxy_jump is not None:
            node_entry["proxy_jump"] = proxy_jump
        if identity_file is not None:
            node_entry["identity_file"] = identity_file
        if cuda_xray_bin != "cuda-xray":
            node_entry["cuda_xray_bin"] = cuda_xray_bin

        h_isa = topo_rec.get("host_isa")
        if h_isa in ("x86_64", "aarch64"):
            node_entry["host_isa"] = h_isa

        if len(gpus) == 1 and isinstance(gpus[0], dict):
            g0 = gpus[0]
            if g0.get("uuid"):
                node_entry["device_uuid"] = str(g0["uuid"])
            if g0.get("chip"):
                try:
                    validate_chip_arch(str(g0["chip"]), None)
                    node_entry["chip"] = str(g0["chip"])
                except Exception:
                    pass
        elif len(gpus) >= 2:
            dev_rows: list[dict[str, Any]] = []
            for pos, g in enumerate(gpus):
                if not isinstance(g, dict):
                    continue
                gidx = int(g.get("index", pos))
                drow: dict[str, Any] = {"gpu_index": gidx}
                if g.get("uuid"):
                    drow["device_uuid"] = str(g["uuid"])
                if g.get("chip"):
                    try:
                        validate_chip_arch(str(g["chip"]), None)
                        drow["chip"] = str(g["chip"])
                    except Exception:
                        pass
                if g.get("memory_total_gib") is not None and float(g["memory_total_gib"]) > 0:
                    drow["vram_gb"] = round(float(g["memory_total_gib"]), 2)
                dev_rows.append(drow)
            if dev_rows:
                node_entry["devices"] = dev_rows
                c_id = _sanitize_node_id(f"{node_id}_local", set(discovered_clusters.keys()))
                p2p_st = str(topo_rec.get("p2p_status") or "").lower()
                discovered_clusters[c_id] = {
                    "site": site,
                    "nodes": [f"{node_id}:{d['gpu_index']}" for d in dev_rows],
                    "transport": "nvlink" if p2p_st == "nvlink" else "pcie",
                    "expected_rtt_ms": 0,
                }

        # Populate rdma_fabric if HCAs observed in topo-info
        hca_list = sorted((topo_rec.get("hca_numa_map") or {}).keys())
        if not hca_list and isinstance(topo_rec.get("nic_legend"), dict):
            hca_list = sorted({str(v) for v in topo_rec["nic_legend"].values() if v})
        valid_hcas: list[str] = []
        for h_item in hca_list:
            try:
                _token(h_item, r"[A-Za-z0-9_.-]+")
                valid_hcas.append(h_item)
            except ValueError:
                pass
        if len(valid_hcas) == 1:
            node_entry["rdma_fabric"] = {"hca": valid_hcas[0]}
            rdma_capable_nodes.append(node_id)
        elif len(valid_hcas) >= 2:
            node_entry["rdma_fabric"] = {"hcas": valid_hcas}
            rdma_capable_nodes.append(node_id)

        discovered_nodes[node_id] = node_entry
        host_reports.append({
            "host": raw_host,
            "node_id": node_id,
            "ok": True,
            "gpu_count": len(gpus),
            "p2p_status": topo_rec.get("p2p_status"),
            "hcas": valid_hcas,
        })

    if len(rdma_capable_nodes) >= 2:
        # Suggest an intra-site RDMA cluster for discovered RDMA hosts (only if unique endpoints)
        seen_eps: set[tuple[str, int]] = set()
        rdma_members: list[str] = []
        for nid in rdma_capable_nodes:
            ep = _endpoint(discovered_nodes[nid])
            if ep not in seen_eps:
                seen_eps.add(ep)
                rdma_members.append(nid)
        if len(rdma_members) >= 2:
            c_rdma = _sanitize_node_id(f"{site}_rdma", set(discovered_clusters.keys()))
            discovered_clusters[c_rdma] = {
                "site": site,
                "nodes": rdma_members,
                "transport": "rocev2",
            }

    if not discovered_nodes:
        return {
            "schema": FLEET_DISCOVER_SCHEMA,
            "ok": False,
            "exit_code": 2,
            "fleet": None,
            "discovered_hosts": host_reports,
            "errors": errors,
        }

    draft: dict[str, Any] = {
        "schema": FLEET_SCHEMA,
        "sites": {site: {"interconnect_domain": f"{site}_local"}},
        "nodes": discovered_nodes,
        "clusters": discovered_clusters,
    }
    validated = load_fleet_config(draft)
    return {
        "schema": FLEET_DISCOVER_SCHEMA,
        "ok": len(errors) == 0,
        "exit_code": 0 if not errors else 2,
        "fleet": validated,
        "discovered_hosts": host_reports,
        "errors": errors,
    }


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


def _supervise(cmd, timeout, cancel, env, mark_empty, *, recheck=None):
    """Hold the claim until the entire session's original process group exits."""
    with _capture() as (writers, buffers):
        child = subprocess.Popen(cmd, start_new_session=True, shell=False, env=env,
                                 stdin=subprocess.DEVNULL, stdout=writers[0], stderr=writers[1])
        try:
            deadline = time.monotonic() + timeout
            next_check = time.monotonic() + 1
            # Leave the leader unreaped until cleanup begins so its PID stays owned.
            while os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                if cancel.exists():
                    raise RuntimeError("controller cancelled run")
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                if recheck is not None and time.monotonic() >= next_check:
                    recheck()
                    next_check = time.monotonic() + 1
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
    ready = "READY " + device if device else "READY"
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
            if device and _extract_flag_value(command, ("--device-uuid",)) != device:
                raise ValueError("preflight device mismatch")
            env = dict(os.environ)
            if device:
                env["CUDA_VISIBLE_DEVICES"] = device
            probe = _run_bounded(command, shell=False, stdin=subprocess.DEVNULL, timeout=timeout, env=env)
            status = _decode(_text(probe.stdout))
            if probe.returncode:
                status["safe_to_benchmark"] = False
            if _authorized(status, "--reservation-cmd" in command) and not cancel.exists():
                transition(ready)
            else:
                status["safe_to_benchmark"] = False
            return status
        if phase == "cleanup":
            if current not in (run_id + " " + ready, run_id + " EMPTY"):
                return dict(ok=False, reason="no owned claim with confirmed empty group")
            state.unlink()
            cancel.unlink(missing_ok=True)
            return dict(ok=True, run_id=run_id, group_empty=True, released=True)
        if (phase != "execute" or current != run_id + " " + ready or cancel.exists()
                or command[1] not in ("profile", "pick", "comm-bench", "__fleet-pick")):
            raise ValueError("unprepared or cancelled workload")
        env = dict(os.environ, CUDA_XRAY_GPU_LOCK=str(path))
        if device:
            env["CUDA_VISIBLE_DEVICES"] = device
        if command[1] == "__fleet-pick":
            from .fleet_dispatch import reservation_check
            contract = _decode(command[2])
            if (contract["run_id"] != run_id or contract["device_uuid"] != device
                    or resolve_gpu_lock_path(contract["gpu_lock_path"], device_key=device) != path):
                raise ValueError("dispatch binding mismatch")
            def recheck():
                reservation_check(contract)
            def mark_empty():
                if path.exists():
                    raise RuntimeError("GPU lock still present, quarantine required")
                transition("EMPTY")
            recheck()
            transition("RUNNING")
            return _supervise(command, timeout, cancel, env, mark_empty, recheck=recheck)
        transition("RUNNING")
        return _supervise(command, timeout, cancel, env, lambda: transition("EMPTY"))


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    print(json.dumps(_worker(*sys.argv[1:]), allow_nan=False))
