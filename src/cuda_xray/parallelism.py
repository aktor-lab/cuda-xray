"""Analytical multi-GPU parallelism planner (TP, PP, hybrid TPxPP, TPxEP) for inference & training.

Strictly offline and analytical (`runtime_verified: false`). Accepts either a
`cuda-xray-topo/1` JSON report (`--topo-file`) OR an offline GPU spec (`--gpus`)
resolved via the curated SKU catalog (`sku_catalog.py` / `chip_profiles.py`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .chip_profiles import resolve_chip_profile
from .topo import compute_optimal_gpu_ordering, pcie_effective_bw_gbs, visible_gpus

PARALLEL_PLAN_SCHEMA = "cuda-xray-parallel-plan/1"
VALID_OPTIMIZE_FOR = ("single_device_default", "multi_gpu_latency")

# Analytical interconnect profiles: (effective_unidir_bw_gbs, base_allreduce_alpha_us, p2p_handoff_alpha_us)
INTERCONNECT_PROFILES: dict[str, tuple[float, float, float]] = {
    "nvlink": (200.0, 5.0, 3.0),
    "nvlink4": (200.0, 5.0, 3.0),
    "nvlink5": (400.0, 4.0, 2.5),
    "pcie5_x16": (48.0, 12.0, 7.0),
    "pcie4_x16": (24.0, 15.0, 9.0),
    "pcie4_x8": (12.0, 18.0, 11.0),
    "pcie3_x16": (12.0, 18.0, 11.0),
    "pcie4_x4": (6.0, 28.0, 16.0),
    "pcie3_x4": (3.2, 42.0, 22.0),
    "pcie3_x1": (0.8, 70.0, 35.0),
    "shm": (8.0, 65.0, 35.0),
    "cross_numa": (14.0, 35.0, 18.0),
    "rocev2_100g": (11.0, 22.0, 14.0),
    "rocev2_200g": (22.0, 18.0, 12.0),
    "rocev2_400g": (44.0, 15.0, 10.0),
    "ib_200g": (23.0, 14.0, 9.0),
    "ib_400g": (46.0, 12.0, 8.0),
}

_GIB = float(1024 ** 3)
_DRAM_ROOFLINE_EFF = 0.78


def parse_gpu_spec(spec: str) -> list[dict[str, Any]]:
    """Parse an offline ``--gpus`` spec such as ``rtx5090:2``, ``rtx5090,rtx4090``, ``dgx-spark:4``.

    Resolves each token via `resolve_chip_profile` (curated SKU catalog).
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("GPU spec cannot be empty (example: 'rtx5090:2' or 'rtx5090,rtx4090').")

    gpus: list[dict[str, Any]] = []
    idx = 0
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" in tok:
            name_part, cnt_part = tok.rsplit(":", 1)
            try:
                count = int(cnt_part.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid GPU count in spec token {tok!r}") from exc
            if count < 1 or count > 64:
                raise ValueError(f"GPU count must be in 1..64, got {count} in {tok!r}")
        else:
            name_part = tok
            count = 1
        prof = resolve_chip_profile(name_part.strip())
        mem_gb = float(prof.memory_gb) if prof.memory_gb is not None else 24.0
        bw_gbs = float(prof.peak_dram_bw_gbs) if prof.peak_dram_bw_gbs is not None else 500.0
        default_pcie_gen = 5 if prof.arch in ("sm_120",) else 4
        default_pcie_width = 16
        for _ in range(count):
            gpus.append({
                "index": idx,
                "label": f"GPU{idx}",
                "name": prof.display_name,
                "chip": prof.chip_id,
                "arch": prof.arch,
                "compute_cap": prof.compute_capability,
                "memory_total_gib": round(mem_gb, 3),
                "peak_dram_bw_gbs": round(bw_gbs, 2),
                "is_uma": bool(prof.unified_memory),
                "pcie_gen_current": None if prof.unified_memory else default_pcie_gen,
                "pcie_width_current": None if prof.unified_memory else default_pcie_width,
                "pcie_bw_current_gbs": None if prof.unified_memory else pcie_effective_bw_gbs(default_pcie_gen, default_pcie_width),
                "numa_node": 0,
                "nvlink": None,
            })
            idx += 1

    if not gpus:
        raise ValueError(f"No valid GPUs parsed from spec {spec!r}.")
    return gpus


def _positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return value


def _gpus_from_topo(topo_info: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(topo_info, Mapping) or topo_info.get("ok") is False:
        raise ValueError("A successful topology report is required.")
    raw_gpus = topo_info.get("gpus")
    if not isinstance(raw_gpus, list) or not raw_gpus:
        raise ValueError("Topology report contains no GPUs.")

    out: list[dict[str, Any]] = []
    for pos, g in enumerate(raw_gpus):
        if not isinstance(g, Mapping):
            continue
        idx = int(g.get("index", pos))
        chip_id = g.get("chip")
        name = str(g.get("name") or f"GPU{idx}")
        prof = None
        for cand in (chip_id, name):
            if cand:
                try:
                    prof = resolve_chip_profile(str(cand))
                    break
                except Exception:
                    pass
        mem_gib = g.get("memory_total_gib")
        if mem_gib is None and prof is not None and prof.memory_gb is not None:
            mem_gib = float(prof.memory_gb)
        _positive(mem_gib, "GPU memory_total_gib")
        bw_gbs = float(prof.peak_dram_bw_gbs) if (prof is not None and prof.peak_dram_bw_gbs is not None) else 700.0
        is_uma = bool(g.get("is_uma")) or (prof is not None and bool(prof.unified_memory))
        out.append({
            "index": idx,
            "uuid": g.get("uuid"),
            "label": str(g.get("label") or f"GPU{idx}"),
            "name": name,
            "chip": prof.chip_id if prof is not None else chip_id,
            "arch": prof.arch if prof is not None else None,
            "compute_cap": g.get("compute_cap") or (prof.compute_capability if prof is not None else None),
            "memory_total_gib": float(mem_gib),
            "peak_dram_bw_gbs": round(bw_gbs, 2),
            "is_uma": is_uma,
            "pcie_gen_current": g.get("pcie_gen_current"),
            "pcie_width_current": g.get("pcie_width_current"),
            "pcie_bw_current_gbs": g.get("pcie_bw_current_gbs"),
            "numa_node": g.get("numa_node"),
            "nvlink": g.get("nvlink"),
        })
    if not out:
        raise ValueError("Topology report contains no valid GPU records.")
    return out


def _usable_vram_gib(gpu: Mapping[str, Any]) -> float:
    total = float(_positive(gpu.get("memory_total_gib"), "GPU memory_total_gib"))
    if gpu.get("is_uma"):
        # Reserve host OS / page cache / unified memory headroom on UMA SoCs (e.g. GB10 / DGX Spark)
        os_reserve = min(16.0, max(4.0, total * 0.15))
        return max(1.0, total - os_reserve)
    # Reserve small CUDA driver/context floor (~0.75 GiB)
    return max(1.0, total - 0.75)


def _effective_interconnect(
    gpus: Sequence[Mapping[str, Any]],
    topo_info: Mapping[str, Any] | None,
    interconnect: str | None,
) -> dict[str, Any]:
    """Determine effective inter-GPU bandwidth (GB/s) and base collective latencies (us)."""
    if interconnect and interconnect.strip().lower() != "auto":
        key = interconnect.strip().lower().replace("-", "_")
        if key not in INTERCONNECT_PROFILES:
            raise ValueError(
                f"Unknown interconnect {interconnect!r}; expected 'auto' or one of {sorted(INTERCONNECT_PROFILES)}."
            )
        bw, ar_lat, p2p_lat = INTERCONNECT_PROFILES[key]
        return {
            "kind": key,
            "effective_bw_gbs": bw,
            "allreduce_alpha_us": ar_lat,
            "p2p_handoff_alpha_us": p2p_lat,
            "p2p_degraded": key in ("shm", "pcie3_x4", "pcie3_x1", "pcie4_x4"),
        }

    # Auto-derive from topo_info and GPU specs
    diag_codes = set((topo_info or {}).get("diagnostic_codes") or [])
    p2p_status = str((topo_info or {}).get("p2p_status") or "").lower()

    if all(bool(g.get("is_uma")) for g in gpus) and len(gpus) >= 2:
        bw, ar_lat, p2p_lat = INTERCONNECT_PROFILES["rocev2_200g"]
        return {
            "kind": "rocev2_200g",
            "effective_bw_gbs": bw,
            "allreduce_alpha_us": ar_lat,
            "p2p_handoff_alpha_us": p2p_lat,
            "p2p_degraded": False,
        }

    if p2p_status == "shm_fallback" or "NCCL_P2P_FALLBACK_TO_SHM" in diag_codes:
        bw, ar_lat, p2p_lat = INTERCONNECT_PROFILES["shm"]
        return {
            "kind": "shm",
            "effective_bw_gbs": bw,
            "allreduce_alpha_us": ar_lat,
            "p2p_handoff_alpha_us": p2p_lat,
            "p2p_degraded": True,
        }

    if p2p_status == "acs_blocked" or "PCIE_ACS_P2P_BLOCKED" in diag_codes:
        bw, ar_lat, p2p_lat = INTERCONNECT_PROFILES["shm"]
        return {
            "kind": "acs_blocked_pcie",
            "effective_bw_gbs": bw,
            "allreduce_alpha_us": ar_lat,
            "p2p_handoff_alpha_us": p2p_lat,
            "p2p_degraded": True,
        }

    matrix = (topo_info or {}).get("topology_matrix") or {}
    labels = [f"GPU{g['index']}" for g in gpus]
    links = [str(matrix.get(a, {}).get(b) or matrix.get(b, {}).get(a) or "").upper()
             for a in labels for b in labels if a != b]
    if links and all(code.startswith("NV") for code in links):
        nv_bws = [
            float(g["nvlink"]["total_bw_gbs"])
            for g in gpus
            if isinstance(g.get("nvlink"), Mapping) and float(g["nvlink"].get("total_bw_gbs") or 0) > 0
        ]
        eff_nv = min(nv_bws) * 0.85 if nv_bws else 200.0
        return {
            "kind": "nvlink",
            "effective_bw_gbs": round(eff_nv, 2),
            "allreduce_alpha_us": 5.0,
            "p2p_handoff_alpha_us": 3.0,
            "p2p_degraded": False,
        }

    # PCIe min link bandwidth across selected GPUs
    pcie_bws = [float(g["pcie_bw_current_gbs"]) for g in gpus if g.get("pcie_bw_current_gbs") is not None]
    min_pcie = min(pcie_bws) if pcie_bws else 24.0
    numa = {g["numa_node"] for g in gpus if g.get("numa_node") not in (None, -1)}
    cross_numa = "SYS" in links or len(numa) > 1 or (
        not matrix and "CROSS_NUMA_GPU_TOPOLOGY" in diag_codes)
    low_bw = min_pcie < 8.0 or any(0 < (g.get("pcie_width_current") or 0) <= 4 for g in gpus)

    if low_bw:
        eff_bw = max(0.5, round(min_pcie * 0.72, 2))
        if cross_numa:
            eff_bw = min(eff_bw, 16.0)
        return {
            "kind": "low_bw_pcie",
            "effective_bw_gbs": eff_bw,
            "allreduce_alpha_us": 45.0,
            "p2p_handoff_alpha_us": 24.0,
            "p2p_degraded": True,
        }
    if cross_numa:
        eff_bw = min(round(min_pcie * 0.65, 2), 16.0)
        return {
            "kind": "cross_numa_pcie",
            "effective_bw_gbs": eff_bw,
            "allreduce_alpha_us": 35.0,
            "p2p_handoff_alpha_us": 18.0,
            "p2p_degraded": True,
        }
    if min_pcie >= 50.0:
        return {
            "kind": "pcie5_x16",
            "effective_bw_gbs": round(min_pcie * 0.78, 2),
            "allreduce_alpha_us": 12.0,
            "p2p_handoff_alpha_us": 7.0,
            "p2p_degraded": False,
        }
    return {
        "kind": "pcie4_x16",
        "effective_bw_gbs": round(min_pcie * 0.76, 2),
        "allreduce_alpha_us": 15.0,
        "p2p_handoff_alpha_us": 9.0,
        "p2p_degraded": False,
    }


def _proportional_layer_split(layers: int, stage_weights: Sequence[float]) -> list[int]:
    """Split ``layers`` across PP stages proportionally to stage capacity weights (every stage >= 1 if layers >= stages)."""
    p = len(stage_weights)
    if p <= 0:
        return []
    if p == 1:
        return [layers]
    total_w = sum(max(0.01, float(w)) for w in stage_weights)
    raw = [layers * max(0.01, float(w)) / total_w for w in stage_weights]
    floors = [max(1, int(math.floor(x))) if layers >= p else int(math.floor(x)) for x in raw]
    diff = layers - sum(floors)
    remainders = sorted(range(p), key=lambda i: (raw[i] - math.floor(raw[i]), stage_weights[i]), reverse=True)
    idx = 0
    while diff > 0:
        floors[remainders[idx % p]] += 1
        diff -= 1
        idx += 1
    while diff < 0:
        # Reduce from stages with most layers (keeping >= 1 when possible)
        donors = sorted(range(p), key=lambda i: floors[i], reverse=True)
        reduced = False
        for d in donors:
            if floors[d] > 1:
                floors[d] -= 1
                diff += 1
                reduced = True
                break
        if not reduced:
            break
    return floors


def _check_divisibility(
    *,
    tp: int,
    ep: int,
    kv_heads: int,
    num_heads: int | None,
    vocab_size: int | None,
    moe_experts: int | None,
) -> dict[str, Any]:
    issues: list[str] = []
    kv_div = (kv_heads % tp == 0) if tp > 0 else True
    kv_replicated_per_rank = int(math.ceil(kv_heads / float(tp))) if tp > 0 else kv_heads
    kv_overhead_factor = round((kv_replicated_per_rank * tp) / float(kv_heads), 4) if (tp > 0 and kv_heads > 0) else 1.0
    if not kv_div:
        issues.append(
            f"kv_heads={kv_heads} is not divisible by TP={tp}; requires KV-head replication/padding "
            f"({kv_replicated_per_rank} KV heads/rank -> {kv_overhead_factor:.2f}x KV memory)."
        )
    q_div = (num_heads % tp == 0) if (num_heads is not None and tp > 0) else None
    if q_div is False:
        issues.append(f"num_heads={num_heads} is not divisible by TP={tp}; requires head padding.")
    vocab_div = (vocab_size % tp == 0) if (vocab_size is not None and tp > 0) else None
    if vocab_div is False:
        issues.append(f"vocab_size={vocab_size} is not divisible by TP={tp}; LM-head/embedding must pad vocabulary.")
    ep_div = (moe_experts % ep == 0) if (moe_experts is not None and ep > 1) else None
    if ep_div is False:
        issues.append(f"moe_experts={moe_experts} is not divisible by EP={ep}; uneven expert placement across ranks.")

    return {
        "tp_power_of_two": tp <= 1 or (tp & (tp - 1)) == 0,
        "kv_heads_divisible": kv_div,
        "kv_heads_per_rank": kv_replicated_per_rank,
        "kv_memory_multiplier": kv_overhead_factor,
        "num_heads_divisible": q_div,
        "vocab_divisible": vocab_div,
        "moe_experts_divisible": ep_div,
        "clean": len(issues) == 0,
        "issues": issues,
    }


def _evaluate_candidate(
    *,
    layout: str,
    tp: int,
    pp: int,
    ep: int,
    selected_gpus: Sequence[Mapping[str, Any]],
    layers: int,
    hidden_size: int,
    kv_heads: int,
    num_heads: int | None,
    head_dim: int,
    vocab_size: int | None,
    params_b: float,
    quant_bits: float,
    kv_bits: float,
    context_len: int,
    concurrency: int,
    moe_experts: int | None,
    active_experts: int | None,
    topo_info: Mapping[str, Any] | None,
    interconnect: str | None,
) -> dict[str, Any]:
    """Analytically evaluate VRAM fit, decode latency, throughput, and warnings for one candidate layout."""
    n_used = len(selected_gpus)
    quant_overhead = 1.05 if quant_bits <= 8.0 else 1.0
    total_weights_gib = (params_b * 1e9 * (quant_bits / 8.0) * quant_overhead) / _GIB
    total_kv_gib = (
        2.0 * layers * kv_heads * head_dim * context_len * concurrency * (kv_bits / 8.0)
    ) / _GIB

    # Active params ratio for decode DRAM read (MoE reads only active experts + shared/attention layers)
    if moe_experts and active_experts and moe_experts > 0:
        active_frac = max(0.15, min(1.0, float(active_experts) / float(moe_experts)))
    else:
        active_frac = 1.0
    active_weights_gib = total_weights_gib * active_frac

    div = _check_divisibility(
        tp=tp,
        ep=ep,
        kv_heads=kv_heads,
        num_heads=num_heads,
        vocab_size=vocab_size,
        moe_experts=moe_experts,
    )

    # Order GPUs into PP stages (each stage holds `tp * ep_per_stage` GPUs)
    gpus_per_stage = max(1, n_used // pp)
    stage_gpu_groups: list[list[Mapping[str, Any]]] = [
        list(selected_gpus[s * gpus_per_stage:(s + 1) * gpus_per_stage])
        for s in range(pp)
    ]

    # Stage capacity weights: min usable VRAM inside each stage (TP is limited by smallest GPU in stage)
    stage_cap_weights = [
        min(_usable_vram_gib(g) for g in grp) * len(grp)
        for grp in stage_gpu_groups
    ]
    layer_split = _proportional_layer_split(layers, stage_cap_weights)

    per_gpu_rows: list[dict[str, Any]] = []
    stage_compute_ms_list: list[float] = []
    all_fit = True
    min_headroom_gib = float("inf")
    min_headroom_pct = float("inf")

    for stage_idx, grp in enumerate(stage_gpu_groups):
        stage_layers = layer_split[stage_idx]
        stage_frac = stage_layers / float(layers) if layers > 0 else (1.0 / float(pp))
        stage_weights_gib = total_weights_gib * stage_frac
        stage_active_w_gib = active_weights_gib * stage_frac
        stage_kv_gib = total_kv_gib * stage_frac

        # Inside a stage: dense/attention sharded by TP; MoE experts sharded by TP*EP (or EP)
        weight_shard_denom = float(max(1, tp * ep))
        if ep > 1 and moe_experts:
            # Shared attention (~20%) sharded by TP; experts (~80%) sharded by TP*EP
            gpu_weights_gib = (stage_weights_gib * 0.20) / float(max(1, tp)) + (stage_weights_gib * 0.80) / weight_shard_denom
            gpu_active_w_gib = (stage_active_w_gib * 0.20) / float(max(1, tp)) + (stage_active_w_gib * 0.80) / float(max(1, tp))
        else:
            gpu_weights_gib = stage_weights_gib / float(max(1, tp))
            gpu_active_w_gib = stage_active_w_gib / float(max(1, tp))

        gpu_kv_gib = (stage_kv_gib / float(max(1, tp))) * float(div["kv_memory_multiplier"])
        act_overhead_gib = round(max(0.75, 0.04 * gpu_weights_gib + (concurrency * hidden_size * 4.0) / _GIB), 3)
        gpu_used_gib = gpu_weights_gib + gpu_kv_gib + act_overhead_gib

        stage_max_comp_ms = 0.0
        for g in grp:
            usable = _usable_vram_gib(g)
            headroom = usable - gpu_used_gib
            headroom_pct = (100.0 * headroom / usable) if usable > 0 else -100.0
            fits_gpu = headroom >= 0.0
            if not fits_gpu:
                all_fit = False
            min_headroom_gib = min(min_headroom_gib, headroom)
            min_headroom_pct = min(min_headroom_pct, headroom_pct)

            dram_bw = float(g.get("peak_dram_bw_gbs") or 500.0) * _DRAM_ROOFLINE_EFF
            # Decode reads active weights once per batch step + full KV cache for active sequences
            read_gb = (gpu_active_w_gib + gpu_kv_gib) * (1024.0 ** 3 / 1e9)
            comp_ms = (read_gb / dram_bw) * 1000.0 if dram_bw > 0 else 999.0
            stage_max_comp_ms = max(stage_max_comp_ms, comp_ms)

            per_gpu_rows.append({
                "gpu_index": int(g["index"]),
                "label": g["label"],
                "chip": g.get("chip"),
                "stage": stage_idx,
                "stage_layers": stage_layers,
                "weights_gib": round(gpu_weights_gib, 3),
                "kv_cache_gib": round(gpu_kv_gib, 3),
                "activation_overhead_gib": act_overhead_gib,
                "used_vram_gib": round(gpu_used_gib, 3),
                "usable_vram_gib": round(usable, 3),
                "headroom_gib": round(headroom, 3),
                "headroom_pct": round(headroom_pct, 2),
                "fits": fits_gpu,
            })
        stage_compute_ms_list.append(stage_max_comp_ms)

    # Compute communication overhead (TP AllReduce, EP AllToAll, PP P2P handoffs)
    def bottleneck(groups):
        profiles = [_effective_interconnect(group, topo_info, interconnect) for group in groups]
        slowest = min(profiles, key=lambda x: x["effective_bw_gbs"])
        return {**slowest, "allreduce_alpha_us": max(x["allreduce_alpha_us"] for x in profiles),
                "p2p_handoff_alpha_us": max(x["p2p_handoff_alpha_us"] for x in profiles),
                "p2p_degraded": any(x["p2p_degraded"] for x in profiles)}

    tp_link = bottleneck(group[i:i+tp] for group in stage_gpu_groups for i in range(0, len(group), tp)) if tp > 1 else None
    ep_link = bottleneck(group[i::tp] for group in stage_gpu_groups for i in range(tp)) if ep > 1 else None
    pp_link = bottleneck(pair for left, right in zip(stage_gpu_groups, stage_gpu_groups[1:])
                         for pair in zip(left, right)) if pp > 1 else None
    link_info = tp_link or ep_link or pp_link or _effective_interconnect(selected_gpus, topo_info, interconnect)
    eff_bw_gbs = link_info["effective_bw_gbs"]
    ar_alpha_us = link_info["allreduce_alpha_us"]

    # TP AllReduce: 2 per layer (attention + MLP), ring algorithm volume 2*(tp-1)/tp * msg_bytes
    tp_comm_ms = 0.0
    if tp > 1:
        ar_msg_bytes = float(concurrency * hidden_size * 2)  # BF16/FP16 activations
        ring_factor = 2.0 * (tp - 1) / float(tp)
        # Non-power-of-two ring/tree overhead penalty (~10%)
        npot_penalty = 1.10 if not div["tp_power_of_two"] else 1.0
        per_ar_us = (ar_alpha_us + (ring_factor * ar_msg_bytes / (eff_bw_gbs * 1e9)) * 1e6) * npot_penalty
        tp_comm_ms = (2.0 * layers * per_ar_us) / 1000.0

    # EP AllToAll: 2 per layer (dispatch + combine)
    ep_comm_ms = 0.0
    if ep > 1:
        top_k = float(active_experts or 2)
        a2a_msg_bytes = float(concurrency * hidden_size * 2) * top_k * ((ep - 1) / float(ep))
        per_a2a_us = (ep_link["allreduce_alpha_us"] * 1.25) + (a2a_msg_bytes / (ep_link["effective_bw_gbs"] * 1e9)) * 1e6
        ep_comm_ms = (2.0 * layers * per_a2a_us) / 1000.0

    # PP P2P stage handoffs: (pp - 1) per token
    pp_comm_ms = 0.0
    pp_bubble_fraction = 0.0
    if pp > 1:
        handoff_bytes = float(hidden_size * 2)  # per sequence token activation
        per_handoff_us = pp_link["p2p_handoff_alpha_us"] + (handoff_bytes / (pp_link["effective_bw_gbs"] * 1e9)) * 1e6
        pp_comm_ms = ((pp - 1) * per_handoff_us) / 1000.0
        # GPipe / 1F1B pipeline bubble for m = concurrency microbatches across p = pp stages
        m_eff = max(1, concurrency)
        pp_bubble_fraction = round((pp - 1) / float(m_eff + pp - 1), 4)

    # Decode latency (single token wall time per request) & aggregate throughput
    total_stage_comp_ms = sum(stage_compute_ms_list)
    per_token_latency_ms = total_stage_comp_ms + tp_comm_ms + ep_comm_ms + pp_comm_ms
    if pp > 1 and concurrency > 1:
        # Steady-state continuous-batching PP: split concurrency B into m_micro = min(B, pp) concurrent microbatches
        # flowing across the pp stages (each microbatch reads stage weights once + 1/m_micro of stage KV).
        m_micro = min(concurrency, pp)
        max_micro_stage_ms = 0.0
        for stage_idx, grp in enumerate(stage_gpu_groups):
            stage_layers = layer_split[stage_idx]
            stage_frac = stage_layers / float(layers) if layers > 0 else (1.0 / float(pp))
            stage_active_w_gib = active_weights_gib * stage_frac
            stage_kv_gib = total_kv_gib * stage_frac
            gpu_active_w = stage_active_w_gib / float(max(1, tp))
            gpu_kv_micro = ((stage_kv_gib / float(max(1, tp))) * float(div["kv_memory_multiplier"])) / float(m_micro)
            for g in grp:
                dram_bw = float(g.get("peak_dram_bw_gbs") or 500.0) * _DRAM_ROOFLINE_EFF
                read_gb = (gpu_active_w + gpu_kv_micro) * (1024.0 ** 3 / 1e9)
                ms_g = (read_gb / dram_bw) * 1000.0 if dram_bw > 0 else 999.0
                max_micro_stage_ms = max(max_micro_stage_ms, ms_g)
        # Bubble amortization factor for finite concurrency m = concurrency across pp stages
        bubble_factor = 1.0 + (pp - 1) / float(concurrency + pp - 1)
        batch_step_ms = (m_micro * max_micro_stage_ms + (tp_comm_ms + ep_comm_ms) / float(pp) + pp_comm_ms) * bubble_factor
        agg_tok_per_s = (1000.0 * concurrency / batch_step_ms) if batch_step_ms > 0 else 0.0
    else:
        agg_tok_per_s = (1000.0 * concurrency / per_token_latency_ms) if per_token_latency_ms > 0 else 0.0
    per_stream_tok_per_s = (1000.0 / per_token_latency_ms) if per_token_latency_ms > 0 else 0.0

    # Candidate-specific warnings
    cand_warnings: list[str] = []
    if not all_fit:
        cand_warnings.append(f"OOM: minimum GPU VRAM headroom is {min_headroom_gib:.2f} GiB.")
    if tp > 1 and link_info.get("p2p_degraded"):
        cand_warnings.append(
            f"TP={tp} over degraded/low-BW interconnect ({link_info['kind']}, ~{eff_bw_gbs} GB/s) "
            f"incurs ~{tp_comm_ms:.2f} ms/tok AllReduce overhead."
        )
    if tp > 1 and not div["clean"]:
        cand_warnings.extend(div["issues"])
    if tp > 1 and len({round(float(g["memory_total_gib"]), 1) for g in selected_gpus}) >= 2:
        min_v = min(float(g["memory_total_gib"]) for g in selected_gpus)
        cand_warnings.append(
            f"Heterogeneous VRAM under TP={tp}: symmetric sharding is capped at smallest GPU ({min_v:.1f} GiB)."
        )
    if tp > 1 and len({str(g.get("compute_cap")) for g in selected_gpus if g.get("compute_cap")}) >= 2:
        cand_warnings.append(
            f"Mixed compute capabilities under synchronous TP={tp}: slower GPU acts as straggler on every AllReduce."
        )

    return {
        "layout": layout,
        "tp": tp,
        "pp": pp,
        "ep": ep,
        "gpus_used": n_used,
        "gpu_indices": [int(g["index"]) for g in selected_gpus],
        "cuda_visible_devices": ",".join(str(g["index"]) for g in selected_gpus),
        "interconnect": link_info,
        "group_interconnects": {"tp": tp_link, "pp": pp_link, "ep": ep_link},
        "layer_split": layer_split,
        "fits": all_fit,
        "min_headroom_gib": round(min_headroom_gib, 3) if math.isfinite(min_headroom_gib) else None,
        "min_headroom_pct": round(min_headroom_pct, 2) if math.isfinite(min_headroom_pct) else None,
        "divisibility": div,
        "analytical_perf": {
            "compute_ms_per_tok": round(total_stage_comp_ms, 3),
            "tp_comm_ms_per_tok": round(tp_comm_ms, 3),
            "ep_comm_ms_per_tok": round(ep_comm_ms, 3),
            "pp_comm_ms_per_tok": round(pp_comm_ms, 3),
            "pp_bubble_fraction": pp_bubble_fraction,
            "decode_latency_ms_per_tok": round(per_token_latency_ms, 3),
            "per_stream_tok_per_s": round(per_stream_tok_per_s, 2),
            "aggregate_tok_per_s": round(agg_tok_per_s, 2),
        },
        "per_gpu": per_gpu_rows,
        "warnings": cand_warnings,
    }


def plan_parallelism(
    *,
    topo_info: Mapping[str, Any] | Path | str | None = None,
    gpus_spec: str | None = None,
    layers: int = 32,
    hidden_size: int = 4096,
    kv_heads: int = 8,
    params_b: float = 8.0,
    quant_bits: float = 4.0,
    context_len: int = 4096,
    concurrency: int = 1,
    num_heads: int | None = None,
    head_dim: int | None = None,
    vocab_size: int | None = 128256,
    kv_bits: float = 16.0,
    moe_experts: int | None = None,
    active_experts: int | None = None,
    interconnect: str | None = "auto",
    optimize_for: str = "single_device_default",
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build an offline analytical `cuda-xray-parallel-plan/1` (`runtime_verified: false`)."""
    if topo_info is None and not gpus_spec:
        raise ValueError("Provide either topo_info (--topo-file) or gpus_spec (--gpus).")
    if optimize_for not in VALID_OPTIMIZE_FOR:
        raise ValueError(f"Invalid optimize_for {optimize_for!r}; expected one of {VALID_OPTIMIZE_FOR}.")
    for label, value in (("params_b", params_b), ("quant_bits", quant_bits), ("kv_bits", kv_bits)):
        _positive(value, label)
    for label, value in (("layers", layers), ("hidden_size", hidden_size), ("kv_heads", kv_heads),
                         ("context_len", context_len), ("concurrency", concurrency),
                         ("num_heads", num_heads), ("head_dim", head_dim), ("vocab_size", vocab_size),
                         ("moe_experts", moe_experts), ("active_experts", active_experts)):
        if value is None and label in {"num_heads", "head_dim", "vocab_size", "moe_experts", "active_experts"}:
            continue
        if type(value) is not int or value < (64 if label == "hidden_size" else 1):
            raise ValueError(f"Invalid model dimension {label}={value!r}")
    if active_experts is not None and (not moe_experts or active_experts > moe_experts):
        raise ValueError("active_experts requires at least that many moe_experts")

    topo_obj: Mapping[str, Any] | None = None
    if topo_info is not None:
        if isinstance(topo_info, (str, Path)):
            topo_obj = json.loads(Path(topo_info).read_text(encoding="utf-8"))
        elif isinstance(topo_info, Mapping):
            topo_obj = topo_info
        else:
            raise ValueError("topo_info must be a path or mapping.")
        gpus = _gpus_from_topo(topo_obj)
        hardware_source = "topo_file"
    else:
        gpus = parse_gpu_spec(str(gpus_spec))
        hardware_source = "sku_catalog_spec"

    topo_matrix = topo_obj.get("topology_matrix") if isinstance(topo_obj, Mapping) else None
    physical_gpus = gpus
    mask = ((topo_obj or {}).get("environment") or {}).get("cuda_visible_devices")
    gpus = visible_gpus(physical_gpus, mask)
    if not gpus:
        raise ValueError("CUDA_VISIBLE_DEVICES selects no identifiable GPUs")
    ordering = compute_optimal_gpu_ordering(gpus, topo_matrix)
    by_idx = {int(g["index"]): g for g in gpus}
    ordered_gpus = [by_idx[i] for i in ordering["ordered_indices"]]
    n_gpus = len(ordered_gpus)

    eff_head_dim = int(head_dim) if head_dim is not None else (
        max(64, hidden_size // num_heads) if (num_heads is not None and num_heads > 0) else 128
    )

    link_info = _effective_interconnect(ordered_gpus, topo_obj, interconnect)
    global_warnings: list[dict[str, Any]] = []

    def _warn(code: str, message: str) -> None:
        if not any(w["code"] == code for w in global_warnings):
            global_warnings.append({"code": code, "message": message})

    # Propagate topology warnings or infer from offline GPU spec
    topo_diag_codes = set((topo_obj or {}).get("diagnostic_codes") or [])
    if gpus != physical_gpus or "CUDA_VISIBLE_DEVICES_SUBSET" in topo_diag_codes:
        _warn("CUDA_VISIBLE_DEVICES_SUBSET", "Candidate layouts use only GPUs visible in the captured environment.")
    for code, msg in (
        ("LOW_BANDWIDTH_PCIE_LINK", "Low-bandwidth PCIe link/riser detected: TP AllReduce will choke; prefer PP or exclude narrow-link GPUs."),
        ("PCIE_ACS_P2P_BLOCKED", "PCIe ACS blocks direct GPU-to-GPU P2P: TP latency/BW severely degraded until ACS is disabled."),
        ("NCCL_P2P_FALLBACK_TO_SHM", "NCCL fell back to SHM over host memory: fix P2P before deploying TP."),
        ("CROSS_NUMA_GPU_TOPOLOGY", "Cross-NUMA GPU topology detected: keep TP groups within one NUMA socket or use PP across sockets."),
    ):
        if code in topo_diag_codes:
            _warn(code, msg)

    if link_info.get("p2p_degraded") and link_info["kind"] in ("shm", "pcie3_x4", "pcie3_x1", "pcie4_x4", "low_bw_pcie"):
        _warn("DEGRADED_INTERCONNECT", f"Interconnect {link_info['kind']} (~{link_info['effective_bw_gbs']} GB/s) limits TP scaling.")

    vrams = [float(g["memory_total_gib"]) for g in ordered_gpus]
    is_hetero_vram = len(vrams) >= 2 and (max(vrams) - min(vrams)) / max(vrams) > 0.05
    if is_hetero_vram:
        total_v = sum(vrams)
        weights = [round(v / total_v, 4) for v in vrams]
        _warn(
            "HETEROGENEOUS_VRAM",
            f"Heterogeneous VRAM ({[round(v, 1) for v in vrams]} GiB): TP capped at {min(vrams):.1f} GiB/GPU; "
            f"PP proportional layer weights = {weights}.",
        )

    ccs = sorted({str(g["compute_cap"]) for g in ordered_gpus if g.get("compute_cap")})
    if len(ccs) >= 2:
        _warn(
            "MIXED_COMPUTE_CAPABILITY",
            f"Mixed compute capabilities ({', '.join(ccs)}): synchronous TP suffers cross-gen straggler/P2P caveats; prefer PP.",
        )

    if any(bool(g.get("is_uma")) for g in ordered_gpus):
        _warn(
            "UMA_MEMORY_CONSTRAINTS",
            "UMA GPU(s) detected: host OS memory reserve (~15%, max 16 GiB) subtracted from usable memory budget.",
        )

    if n_gpus >= 3 and (n_gpus & (n_gpus - 1)) != 0:
        _warn(
            "NON_POWER_OF_TWO_GPU_COUNT",
            f"Non-power-of-two GPU count ({n_gpus}): verify KV-head ({kv_heads}) and vocab divisibility for TP={n_gpus}.",
        )

    # Enumerate candidate layouts
    candidates: list[dict[str, Any]] = []
    common_kw = dict(
        layers=layers,
        hidden_size=hidden_size,
        kv_heads=kv_heads,
        num_heads=num_heads,
        head_dim=eff_head_dim,
        vocab_size=vocab_size,
        params_b=params_b,
        quant_bits=quant_bits,
        kv_bits=kv_bits,
        context_len=context_len,
        concurrency=concurrency,
        moe_experts=moe_experts,
        active_experts=active_experts,
        topo_info=topo_obj,
        interconnect=interconnect,
    )

    # 1. single_gpu: pick the fitting single GPU with best memory bandwidth / headroom
    #    (falling back to largest usable VRAM / bandwidth if no single GPU fits).
    single_gpu_evals = [
        (
            g,
            _evaluate_candidate(
                layout="single_gpu",
                tp=1, pp=1, ep=1,
                selected_gpus=[g],
                **common_kw,
            ),
        )
        for g in ordered_gpus
    ]
    fitting_singles = [(g, c) for g, c in single_gpu_evals if c["fits"]]
    if fitting_singles:
        _, best_single_cand = max(
            fitting_singles,
            key=lambda pair: (
                float(pair[0].get("peak_dram_bw_gbs") or 0.0),
                float(pair[1].get("min_headroom_gib") or 0.0),
                _usable_vram_gib(pair[0]),
            ),
        )
    else:
        _, best_single_cand = max(
            single_gpu_evals,
            key=lambda pair: (
                _usable_vram_gib(pair[0]),
                float(pair[0].get("peak_dram_bw_gbs") or 0.0),
            ),
        )
    candidates.append(best_single_cand)

    if n_gpus >= 2:
        # 2. Full TP=N
        candidates.append(_evaluate_candidate(
            layout="tp",
            tp=n_gpus, pp=1, ep=1,
            selected_gpus=ordered_gpus,
            **common_kw,
        ))

        # 2b. If low-BW GPUs should be excluded from TP OR N is non-power-of-two, also evaluate clean TP subset
        tp_elig = [by_idx[i] for i in ordering["tp_eligible_indices"]]
        if len(tp_elig) >= 2 and len(tp_elig) < n_gpus:
            candidates.append(_evaluate_candidate(
                layout="tp",
                tp=len(tp_elig), pp=1, ep=1,
                selected_gpus=tp_elig,
                **common_kw,
            ))
        elif n_gpus >= 3 and (n_gpus & (n_gpus - 1)) != 0:
            pow2 = 1 << (n_gpus.bit_length() - 1)
            if pow2 >= 2:
                candidates.append(_evaluate_candidate(
                    layout="tp",
                    tp=pow2, pp=1, ep=1,
                    selected_gpus=ordered_gpus[:pow2],
                    **common_kw,
                ))

        # 3. Full PP=N (with proportional weighted layer splits)
        candidates.append(_evaluate_candidate(
            layout="pp",
            tp=1, pp=n_gpus, ep=1,
            selected_gpus=ordered_gpus,
            **common_kw,
        ))

        # 4. Hybrid TP x PP (all factorizations tp>=2, pp>=2, tp*pp == n_gpus)
        for tp_c in range(2, n_gpus):
            if n_gpus % tp_c == 0:
                pp_c = n_gpus // tp_c
                if pp_c >= 2:
                    candidates.append(_evaluate_candidate(
                        layout="hybrid_tp_pp",
                        tp=tp_c, pp=pp_c, ep=1,
                        selected_gpus=ordered_gpus,
                        **common_kw,
                    ))

        # 5. MoE TP x EP layouts when moe_experts is specified
        if moe_experts is not None and moe_experts >= 2:
            # Pure EP=N (TP=1, EP=N)
            candidates.append(_evaluate_candidate(
                layout="tp_ep",
                tp=1, pp=1, ep=n_gpus,
                selected_gpus=ordered_gpus,
                **common_kw,
            ))
            # Hybrid TP x EP factorizations
            for tp_c in range(2, n_gpus):
                if n_gpus % tp_c == 0:
                    ep_c = n_gpus // tp_c
                    if ep_c >= 2:
                        candidates.append(_evaluate_candidate(
                            layout="tp_ep",
                            tp=tp_c, pp=1, ep=ep_c,
                            selected_gpus=ordered_gpus,
                            **common_kw,
                        ))

    # Compute analytical TP vs PP crossover concurrency
    tp_full = next((c for c in candidates if c["layout"] == "tp" and c["gpus_used"] == n_gpus), None)
    pp_full = next((c for c in candidates if c["layout"] == "pp" and c["gpus_used"] == n_gpus), None)
    crossover: dict[str, Any] | None = None
    if tp_full is not None and pp_full is not None:
        crossover_m: int | None = None
        for m_test in (1, 2, 4, 8, 16, 32, 64, 128):
            c_tp = _evaluate_candidate(
                layout="tp", tp=n_gpus, pp=1, ep=1,
                selected_gpus=ordered_gpus,
                **{**common_kw, "concurrency": m_test},
            )
            c_pp = _evaluate_candidate(
                layout="pp", tp=1, pp=n_gpus, ep=1,
                selected_gpus=ordered_gpus,
                **{**common_kw, "concurrency": m_test},
            )
            if c_pp["analytical_perf"]["aggregate_tok_per_s"] >= c_tp["analytical_perf"]["aggregate_tok_per_s"]:
                crossover_m = m_test
                break
        crossover = {
            "tp_decode_latency_ms": tp_full["analytical_perf"]["decode_latency_ms_per_tok"],
            "pp_decode_latency_ms": pp_full["analytical_perf"]["decode_latency_ms_per_tok"],
            "tp_aggregate_tok_per_s": tp_full["analytical_perf"]["aggregate_tok_per_s"],
            "pp_aggregate_tok_per_s": pp_full["analytical_perf"]["aggregate_tok_per_s"],
            "pp_throughput_crossover_concurrency": crossover_m,
            "summary": (
                f"PP matches/exceeds TP aggregate throughput at concurrency >= {crossover_m}; "
                "TP minimizes single-stream latency on healthy high-BW P2P links."
                if crossover_m is not None
                else "TP maintains higher decode throughput across tested concurrencies (1..128) on this interconnect."
            ),
        }

    # Rank feasible candidates deterministically
    def _rank_score(c: Mapping[str, Any]) -> tuple[int, int, float, float]:
        if not c["fits"]:
            return (0, 0, float(c.get("min_headroom_gib") or -1e9), 0.0)
        perf = c["analytical_perf"]
        # Favor low latency at low concurrency (<=2), aggregate throughput at higher concurrency
        primary = perf["per_stream_tok_per_s"] if concurrency <= 2 else perf["aggregate_tok_per_s"]
        penalty = 1.0
        if c["tp"] > 1 and c["interconnect"].get("p2p_degraded"):
            penalty *= 0.45
        if c["tp"] > 1 and (is_hetero_vram or len(ccs) >= 2):
            penalty *= 0.65
        if c["tp"] > 1 and not c["divisibility"]["clean"]:
            penalty *= 0.80
        prefer_single = 1 if (optimize_for == "single_device_default" and c["layout"] == "single_gpu") else 0
        return (1, prefer_single, round(primary * penalty, 4), float(c.get("min_headroom_pct") or 0.0))

    feasible = [c for c in candidates if c["fits"]]
    ranked = sorted(candidates, key=_rank_score, reverse=True)
    recommended = ranked[0] if feasible else None
    if recommended is None:
        _warn("NO_LAYOUT_FITS_VRAM", "None of the evaluated layouts fit in available GPU VRAM at the requested quant/context/concurrency.")

    parallel_utilization_advice: str | None = None
    if n_gpus > 1 and recommended is not None and recommended["layout"] == "single_gpu":
        rec_gpu = recommended["per_gpu"][0]
        used_gib = float(rec_gpu["used_vram_gib"])
        usable_gib = float(rec_gpu["usable_vram_gib"])
        headroom_pct = float(rec_gpu["headroom_pct"])
        spare_gpus = n_gpus - 1
        parallel_utilization_advice = (
            f"Model fits on 1 GPU ({used_gib:.1f} / {usable_gib:.1f} GiB, {headroom_pct:.1f}% headroom): "
            f"default to single-device optimization (tp=1) and use the remaining {spare_gpus} GPU(s) "
            f"for parallel orthogonal kernel search / independent replicas (split-plan / fleet dispatch). "
            f"Pass --optimize-for multi_gpu_latency only when explicitly asked to shard a fitting model "
            f"across GPUs for lower single-stream latency."
        )

    result: dict[str, Any] = {
        "schema": PARALLEL_PLAN_SCHEMA,
        "ok": True,
        "runtime_verified": False,
        "exit_code": 0,
        "hardware_source": hardware_source,
        "optimize_for": optimize_for,
        "gpu_count": n_gpus,
        "gpus": ordered_gpus,
        "interconnect": link_info,
        "physical_gpus": physical_gpus,
        "recommended_cuda_visible_devices": recommended["cuda_visible_devices"] if recommended else None,
        "tp_eligible_gpu_indices": ordering["tp_eligible_indices"],
        "tp_excluded_low_bw_gpu_indices": ordering["tp_excluded_low_bw_indices"],
        "model": {
            "layers": layers,
            "hidden_size": hidden_size,
            "kv_heads": kv_heads,
            "num_heads": num_heads,
            "head_dim": eff_head_dim,
            "vocab_size": vocab_size,
            "params_b": params_b,
            "quant_bits": quant_bits,
            "kv_bits": kv_bits,
            "context_len": context_len,
            "concurrency": concurrency,
            "moe_experts": moe_experts,
            "active_experts": active_experts,
        },
        "recommended": recommended,
        "parallel_utilization_advice": parallel_utilization_advice,
        "tp_vs_pp_crossover": crossover,
        "candidates": ranked,
        "warnings": global_warnings,
        "warning_codes": [w["code"] for w in global_warnings],
    }

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
