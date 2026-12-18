"""MAP-Elites multi-island evolutionary archive (`cuda-xray evolve`).

Inspired by KernelFoundry, EvoEngineer, AlphaEvolve/OpenEvolve, and CUDA-L1/Kevin:
- Maintains a 3D hardware-aware Quality-Diversity grid indexed by
  `(strategy_island, reg_bucket, smem_bucket)` in a zero-bloat JSONL archive.
- Replaces a niche occupant strictly when a verified (`parity_pass=True`) candidate
  achieves lower latency (`us`), while preserving failed and slower candidates in a
  contrastive reflection pool.
- Synthesizes structured LLM optimization prompts combining cross-island elite
  crossover, CUDA-L1/Kevin contrastive winner-vs-loser diffs, and matching lessons
  from the local hardware experience library.
"""
from __future__ import annotations

from datetime import datetime, timezone
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

from .chip_profiles import normalize_arch
from .experience import VALID_BOTTLENECKS, query_experiences

EVOLUTION_SCHEMA = "cuda-xray-evolve/1"

REG_BUCKETS: tuple[str, ...] = ("<=32", "33-64", "65-96", "97-128", ">128")
SMEM_BUCKETS: tuple[str, ...] = ("0KB", "1-16KB", "17-48KB", ">48KB")
STRATEGY_ISLANDS: tuple[str, ...] = (
    "tiling",
    "warp_shuffle",
    "tma_pipeline",
    "persistent_cta",
    "pdl_fused",
    "vectorized_ldst",
)

PROMPT_MODES: tuple[str, ...] = ("crossover", "mutate", "contrastive")

_ISLAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pdl_fused",
        re.compile(
            r"(?:griddepcontrol|cudaGridDependency|pdl_wait|pdl_launch_dependents|"
            r"cudaTriggerProgrammaticLaunchCompletion|cudaLaunchAttributeProgrammaticStreamSerialization)",
            re.IGNORECASE,
        ),
    ),
    (
        "tma_pipeline",
        re.compile(
            r"(?:cp\.async\.bulk|cp_async_bulk|tma_load|SM90_TMA|mbarrier|cuda::barrier|"
            r"ptx::cp_async_bulk|cute::TMA)",
            re.IGNORECASE,
        ),
    ),
    (
        "persistent_cta",
        re.compile(
            r"(?:persistent_cta|persistent_kernel|tile_idx\s*\+=\s*gridDim|work_steal|"
            r"atomicAdd\s*\(\s*&?\w*(?:work|tile|sched)\w*)",
            re.IGNORECASE,
        ),
    ),
    (
        "warp_shuffle",
        re.compile(
            r"(?:__shfl_xor_sync|__shfl_down_sync|__shfl_up_sync|__shfl_sync|shfl\.sync)",
            re.IGNORECASE,
        ),
    ),
    (
        "vectorized_ldst",
        re.compile(
            r"(?:float4|uint4|int4|ld\.global(?:\.[a-z0-9_:]+)*\.v4\.|"
            r"st\.global(?:\.[a-z0-9_:]+)*\.v4\.|reinterpret_cast\s*<\s*(?:const\s+)?(?:float4|uint4|int4))",
            re.IGNORECASE,
        ),
    ),
    (
        "tiling",
        re.compile(
            r"(?:__shared__|cp\.async|mma\.sync|wmma::|ldmatrix|BLOCK_M|TILE_M|TILE_K)",
            re.IGNORECASE,
        ),
    ),
)

_MAX_STORED_SOURCE_CHARS = 12000


def bucket_registers(regs: int) -> str:
    """Map registers/thread into the 5 hardware-aware MAP-Elites register buckets."""
    r = int(regs)
    if r < 0:
        raise ValueError(f"regs must be >= 0, got {regs!r}")
    if r <= 32:
        return "<=32"
    if r <= 64:
        return "33-64"
    if r <= 96:
        return "65-96"
    if r <= 128:
        return "97-128"
    return ">128"


def bucket_smem(smem_bytes: int) -> str:
    """Map shared memory bytes/CTA into the 4 MAP-Elites SMEM buckets."""
    s = int(smem_bytes)
    if s < 0:
        raise ValueError(f"smem_bytes must be >= 0, got {smem_bytes!r}")
    if s == 0:
        return "0KB"
    if s <= 16384:
        return "1-16KB"
    if s <= 49152:
        return "17-48KB"
    return ">48KB"


def normalize_island(island: str) -> str:
    """Normalize an explicit strategy island name."""
    raw = re.sub(r"[\s\-]+", "_", str(island or "").strip().lower())
    if not raw or not re.fullmatch(r"[a-z0-9_]+", raw):
        raise ValueError(
            f"Invalid strategy island {island!r}; canonical islands are {', '.join(STRATEGY_ISLANDS)}"
        )
    return raw


def classify_strategy_island(source_text: str | None = None, *, smem_bytes: int = 0) -> str:
    """Deterministically classify a kernel's primary strategy island from CUDA/PTX text."""
    text = source_text or ""
    for island, pattern in _ISLAND_PATTERNS:
        if pattern.search(text):
            return island
    return "tiling" if int(smem_bytes) > 0 else "vectorized_ldst"


def niche_key(island: str, reg_bucket: str, smem_bucket: str) -> str:
    return f"{island}|{reg_bucket}|{smem_bucket}"


def default_archive_path(kernel_name: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(kernel_name or "kernel")).strip("_") or "kernel"
    return Path(".cuda-xray") / "archive" / f"{slug}.jsonl"


def load_archive_records(archive_path: Path | str) -> list[dict[str, Any]]:
    """Read append-only candidate records from a MAP-Elites JSONL archive."""
    path = Path(archive_path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL in archive {path}:{line_no}: {exc}") from exc
        if isinstance(obj, dict):
            records.append(obj)
    return records


def build_grid_state(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Reconstruct the MAP-Elites behavioral grid and contrastive pool from records."""
    cells: dict[str, dict[str, Any]] = {}
    contrastive_pool: list[dict[str, Any]] = []
    parity_pass_count = 0
    parity_fail_count = 0

    for rec in records:
        p_pass = bool(rec.get("parity_pass", False))
        us = float(rec.get("us", 0.0))
        nkey = str(rec.get("niche_key") or niche_key(
            str(rec.get("island", "tiling")),
            str(rec.get("reg_bucket") or bucket_registers(int(rec.get("regs", 0)))),
            str(rec.get("smem_bucket") or bucket_smem(int(rec.get("smem_bytes", 0)))),
        ))
        if p_pass and math.isfinite(us) and us > 0.0:
            parity_pass_count += 1
            cur = cells.get(nkey)
            if cur is None or us < float(cur["us"]):
                if cur is not None:
                    contrastive_pool.append(cur)
                cells[nkey] = rec
            else:
                contrastive_pool.append(rec)
        else:
            parity_fail_count += 1
            contrastive_pool.append(rec)

    sorted_elites = sorted(
        cells.values(),
        key=lambda r: (float(r["us"]), str(r.get("variant_id", ""))),
    )
    best_overall = sorted_elites[0] if sorted_elites else None

    island_champions: dict[str, dict[str, Any]] = {}
    for elite in sorted_elites:
        isl = str(elite.get("island", "tiling"))
        if isl not in island_champions:
            island_champions[isl] = elite

    return {
        "cells": cells,
        "sorted_elites": sorted_elites,
        "best_overall": best_overall,
        "island_champions": island_champions,
        "contrastive_pool": contrastive_pool,
        "parity_pass_count": parity_pass_count,
        "parity_fail_count": parity_fail_count,
    }


def _suggest_unexplored_niches(
    cells: dict[str, dict[str, Any]],
    island_champions: dict[str, dict[str, Any]],
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Suggest high-leverage unexplored (island, reg_bucket, smem_bucket) niches."""
    occupied = set(cells.keys())
    # Sweet-spot ordering prefers moderate/low register pressure and realistic SMEM tiers
    preferred_regs = ("33-64", "<=32", "65-96", "97-128", ">128")
    preferred_smem = ("1-16KB", "0KB", "17-48KB", ">48KB")

    suggestions: list[dict[str, Any]] = []
    # 1. Prioritize completely unexplored strategy islands first (maximum diversity)
    for island in STRATEGY_ISLANDS:
        if island not in island_champions:
            rec_smem = "0KB" if island in ("warp_shuffle", "vectorized_ldst") else "1-16KB"
            rec_reg = "33-64" if island not in ("tma_pipeline", "persistent_cta") else "65-96"
            nk = niche_key(island, rec_reg, rec_smem)
            if nk not in occupied:
                suggestions.append({
                    "niche_key": nk,
                    "island": island,
                    "reg_bucket": rec_reg,
                    "smem_bucket": rec_smem,
                    "priority": "high",
                    "reason": f"Unexplored strategy island '{island}' — expands behavioral diversity.",
                })
                if len(suggestions) >= limit:
                    return suggestions

    # 2. Next suggest lower-register or adjacent-SMEM niches on already-promising islands
    ranked_islands = list(island_champions.keys()) + [
        isl for isl in STRATEGY_ISLANDS if isl not in island_champions
    ]
    seen_nk = {s["niche_key"] for s in suggestions}
    for island in ranked_islands:
        for rb in preferred_regs:
            for sb in preferred_smem:
                nk = niche_key(island, rb, sb)
                if nk in occupied or nk in seen_nk:
                    continue
                seen_nk.add(nk)
                suggestions.append({
                    "niche_key": nk,
                    "island": island,
                    "reg_bucket": rb,
                    "smem_bucket": sb,
                    "priority": "medium",
                    "reason": (
                        f"Unoccupied niche on island '{island}' targeting reg={rb}, smem={sb} "
                        "for higher occupancy or deeper staging."
                    ),
                })
                if len(suggestions) >= limit:
                    return suggestions
    return suggestions


def record_candidate(
    *,
    archive_path: Path | str,
    variant_id: str,
    us: float,
    regs: int,
    smem_bytes: int,
    spills: int = 0,
    parity_pass: bool = True,
    source_path: Path | str | None = None,
    island: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Record a verified or failed kernel candidate into the MAP-Elites archive."""
    vid = str(variant_id or "").strip()
    if not vid:
        raise ValueError("--variant-id must be non-empty")
    us_val = float(us)
    if not math.isfinite(us_val) or us_val < 0.0:
        raise ValueError(f"--us must be a finite non-negative float, got {us!r}")
    if parity_pass and us_val <= 0.0:
        raise ValueError(f"--us must be > 0 for parity-passing candidates, got {us!r}")
    regs_i = int(regs)
    smem_i = int(smem_bytes)
    spills_i = int(spills)
    if regs_i < 0 or smem_i < 0 or spills_i < 0:
        raise ValueError("regs, smem_bytes, and spills must be non-negative integers")

    src_text = ""
    src_sha256: str | None = None
    src_path_str: str | None = None
    if source_path is not None:
        sp = Path(source_path)
        if not sp.is_file():
            raise FileNotFoundError(f"Source file not found: {sp}")
        src_text = sp.read_text(encoding="utf-8", errors="replace")
        src_sha256 = hashlib.sha256(src_text.encode("utf-8")).hexdigest()
        src_path_str = str(sp)

    if island is not None and str(island).strip():
        eff_island = normalize_island(island)
        island_source = "explicit"
    else:
        eff_island = classify_strategy_island(src_text, smem_bytes=smem_i)
        island_source = "auto"

    rb = bucket_registers(regs_i)
    sb = bucket_smem(smem_i)
    nk = niche_key(eff_island, rb, sb)

    arch_p = Path(archive_path)
    existing_records = load_archive_records(arch_p)
    before = build_grid_state(existing_records)
    prev_elite = before["cells"].get(nk)

    replaced_variant_id: str | None = None
    speedup_vs_prev_pct: float | None = None
    if not parity_pass:
        action = "kept_as_contrastive_failure"
        status = "contrastive_failure"
    elif prev_elite is None:
        action = "inserted_new_niche"
        status = "elite_inserted"
    elif us_val < float(prev_elite["us"]):
        action = "replaced_niche_elite"
        status = "elite_replaced"
        replaced_variant_id = str(prev_elite.get("variant_id"))
        prev_us = float(prev_elite["us"])
        if prev_us > 0.0:
            speedup_vs_prev_pct = round(100.0 * (prev_us - us_val) / prev_us, 2)
    else:
        action = "kept_as_contrastive_slower"
        status = "dominated"
        prev_us = float(prev_elite["us"])
        if prev_us > 0.0:
            speedup_vs_prev_pct = round(100.0 * (prev_us - us_val) / prev_us, 2)

    record: dict[str, Any] = {
        "schema": EVOLUTION_SCHEMA,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "variant_id": vid,
        "source_path": src_path_str,
        "source_sha256": src_sha256,
        "source_snippet": src_text[:_MAX_STORED_SOURCE_CHARS] if src_text else "",
        "us": round(us_val, 6),
        "regs": regs_i,
        "smem_bytes": smem_i,
        "spills": spills_i,
        "parity_pass": bool(parity_pass),
        "island": eff_island,
        "island_source": island_source,
        "reg_bucket": rb,
        "smem_bucket": sb,
        "niche_key": nk,
        "notes": str(notes or "").strip(),
        "status": status,
        "replaced_variant_id": replaced_variant_id,
        "speedup_vs_prev_pct": speedup_vs_prev_pct,
    }

    arch_p.parent.mkdir(parents=True, exist_ok=True)
    with arch_p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")

    after = build_grid_state([*existing_records, record])
    cur_elite = after["cells"].get(nk)

    return {
        "schema": EVOLUTION_SCHEMA,
        "ok": True,
        "archive": str(arch_p),
        "action": action,
        "niche": {
            "niche_key": nk,
            "island": eff_island,
            "island_source": island_source,
            "reg_bucket": rb,
            "smem_bucket": sb,
        },
        "candidate": _compact_record(record),
        "previous_elite": _compact_record(prev_elite) if prev_elite else None,
        "current_elite": _compact_record(cur_elite) if cur_elite else None,
        "speedup_vs_prev_pct": speedup_vs_prev_pct,
        "archive_stats": {
            "total_records": len(existing_records) + 1,
            "occupied_cells": len(after["cells"]),
            "best_overall_us": after["best_overall"]["us"] if after["best_overall"] else None,
            "best_overall_variant": (
                after["best_overall"]["variant_id"] if after["best_overall"] else None
            ),
        },
    }


def _compact_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "variant_id": rec.get("variant_id"),
        "us": rec.get("us"),
        "regs": rec.get("regs"),
        "smem_bytes": rec.get("smem_bytes"),
        "spills": rec.get("spills"),
        "parity_pass": rec.get("parity_pass"),
        "island": rec.get("island"),
        "reg_bucket": rec.get("reg_bucket"),
        "smem_bucket": rec.get("smem_bucket"),
        "niche_key": rec.get("niche_key"),
        "source_path": rec.get("source_path"),
        "source_sha256": rec.get("source_sha256"),
        "notes": rec.get("notes"),
        "status": rec.get("status"),
    }


def inspect_grid(archive_path: Path | str, *, unexplored_limit: int = 8) -> dict[str, Any]:
    """Return a full summary of the MAP-Elites grid, island champions, and unexplored niches."""
    arch_p = Path(archive_path)
    records = load_archive_records(arch_p)
    state = build_grid_state(records)
    total_possible = len(STRATEGY_ISLANDS) * len(REG_BUCKETS) * len(SMEM_BUCKETS)
    occupied_count = len(state["cells"])

    return {
        "schema": EVOLUTION_SCHEMA,
        "ok": True,
        "archive": str(arch_p),
        "exists": arch_p.is_file(),
        "total_records": len(records),
        "parity_pass_count": state["parity_pass_count"],
        "parity_fail_count": state["parity_fail_count"],
        "contrastive_pool_size": len(state["contrastive_pool"]),
        "occupied_cells": occupied_count,
        "total_possible_cells": total_possible,
        "coverage_pct": round(100.0 * occupied_count / float(total_possible), 2),
        "best_overall": _compact_record(state["best_overall"]) if state["best_overall"] else None,
        "island_champions": {
            isl: _compact_record(rec)
            for isl, rec in sorted(state["island_champions"].items(), key=lambda kv: float(kv[1]["us"]))
        },
        "cells": [_compact_record(rec) for rec in state["sorted_elites"]],
        "unexplored_niches": _suggest_unexplored_niches(
            state["cells"],
            state["island_champions"],
            limit=unexplored_limit,
        ),
    }


def _select_crossover_parents(
    state: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Pick Elite A (best overall) and Elite B (best from a different island, else different niche)."""
    elites = state["sorted_elites"]
    if not elites:
        return None, None, "no_elites"
    elite_a = elites[0]
    if len(elites) == 1:
        return elite_a, None, "single_elite_only"

    # Prefer different strategy island first for true multi-island crossover
    for cand in elites[1:]:
        if cand.get("island") != elite_a.get("island"):
            return elite_a, cand, "cross_island"

    # Otherwise pick fastest elite from a different register/smem niche
    for cand in elites[1:]:
        if cand.get("niche_key") != elite_a.get("niche_key"):
            return elite_a, cand, "cross_niche_same_island"

    return elite_a, elites[1], "fallback"


def _select_contrastive_loser(
    best_elite: dict[str, Any] | None,
    contrastive_pool: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select the most informative failed or regressed candidate closest to the best elite."""
    if not contrastive_pool:
        return None
    if best_elite is None:
        return contrastive_pool[-1]

    best_island = str(best_elite.get("island", ""))
    best_niche = str(best_elite.get("niche_key", ""))
    best_regs = int(best_elite.get("regs", 0))
    best_smem = int(best_elite.get("smem_bytes", 0))

    def _dist_key(cand: dict[str, Any]) -> tuple[int, int, int, float, str]:
        same_niche = 0 if str(cand.get("niche_key", "")) == best_niche else 1
        same_island = 0 if str(cand.get("island", "")) == best_island else 1
        has_clear_lesson = 0 if (
            not bool(cand.get("parity_pass", True)) or int(cand.get("spills", 0)) > 0
        ) else 1
        metric_dist = abs(int(cand.get("regs", 0)) - best_regs) + abs(
            int(cand.get("smem_bytes", 0)) - best_smem
        ) / 1024.0
        return (same_island, same_niche, has_clear_lesson, metric_dist, str(cand.get("variant_id", "")))

    return min(contrastive_pool, key=_dist_key)


def _diagnose_contrastive_loss(
    winner: dict[str, Any],
    loser: dict[str, Any],
) -> list[str]:
    """Explain hardware/correctness reasons why the loser lost to the winner."""
    reasons: list[str] = []
    if not bool(loser.get("parity_pass", True)):
        reasons.append(
            "Parity verification FAILED — numerical/indexing/synchronization bug invalidated this variant."
        )
    w_spills = int(winner.get("spills", 0))
    l_spills = int(loser.get("spills", 0))
    if l_spills > w_spills:
        reasons.append(
            f"Register spills regressed ({w_spills} -> {l_spills} spill bytes/ops), adding high-latency LMEM traffic."
        )
    w_regs = int(winner.get("regs", 0))
    l_regs = int(loser.get("regs", 0))
    if l_regs > w_regs + 8:
        reasons.append(
            f"Higher register pressure ({w_regs} -> {l_regs} regs/thread) likely crossed an SM occupancy cliff."
        )
    w_smem = int(winner.get("smem_bytes", 0))
    l_smem = int(loser.get("smem_bytes", 0))
    if l_smem > w_smem + 8192:
        reasons.append(
            f"Higher shared memory footprint ({w_smem} -> {l_smem} B/CTA) reduced active blocks/SM or added bank conflicts."
        )
    w_us = float(winner.get("us", 0.0))
    l_us = float(loser.get("us", 0.0))
    if bool(loser.get("parity_pass", True)) and l_us > w_us > 0.0:
        slowdown = 100.0 * (l_us - w_us) / w_us
        reasons.append(
            f"Measured latency regressed by +{slowdown:.1f}% ({w_us:.2f} us -> {l_us:.2f} us)."
        )
    if loser.get("notes"):
        reasons.append(f"Recorded note: {loser['notes']}")
    if not reasons:
        reasons.append("Candidate was dominated by a faster verified elite in the same behavioral niche.")
    return reasons


def _load_source_text(rec: dict[str, Any]) -> str:
    snippet = str(rec.get("source_snippet") or "")
    if snippet:
        return snippet
    sp = rec.get("source_path")
    if sp:
        p = Path(str(sp))
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")[:_MAX_STORED_SOURCE_CHARS]
    return ""


def _build_unified_diff(winner: dict[str, Any], loser: dict[str, Any], *, max_lines: int = 40) -> str:
    w_src = _load_source_text(winner)
    l_src = _load_source_text(loser)
    if not w_src or not l_src or w_src == l_src:
        return ""
    diff_lines = list(
        difflib.unified_diff(
            w_src.splitlines(),
            l_src.splitlines(),
            fromfile=f"winner:{winner.get('variant_id')}",
            tofile=f"loser:{loser.get('variant_id')}",
            lineterm="",
            n=2,
        )
    )
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + ["... (diff truncated)"]
    return "\n".join(diff_lines)


def _infer_bottleneck(best_elite: dict[str, Any] | None, arch: str) -> str:
    if arch.startswith("sm_121"):
        return "memory_bound"
    if best_elite is None:
        return "memory_bound"
    isl = str(best_elite.get("island", ""))
    if isl in ("pdl_fused", "persistent_cta"):
        return "latency_bound"
    if isl == "warp_shuffle":
        return "sync_bound"
    return "memory_bound"


def build_evolution_prompt(
    *,
    archive_path: Path | str,
    mode: str = "crossover",
    arch: str = "sm_120a",
    bottleneck: str | None = None,
    family: str | None = None,
    experience_db_path: Path | str | None = None,
    top_k_tricks: int = 4,
) -> dict[str, Any]:
    """Generate a structured LLM optimization prompt from the MAP-Elites archive + experience DB."""
    norm_mode = str(mode or "crossover").strip().lower()
    if norm_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {', '.join(PROMPT_MODES)}")
    norm_arch = normalize_arch(arch)

    arch_p = Path(archive_path)
    records = load_archive_records(arch_p)
    state = build_grid_state(records)
    elite_a, elite_b, pairing_kind = _select_crossover_parents(state)
    loser = _select_contrastive_loser(elite_a, state["contrastive_pool"])

    eff_bn = bottleneck if bottleneck in VALID_BOTTLENECKS else _infer_bottleneck(elite_a, norm_arch)
    q_extra = " ".join(
        str(x)
        for x in (
            elite_a.get("island") if elite_a else "",
            elite_b.get("island") if elite_b else "",
            loser.get("notes") if loser else "",
        )
        if x
    )
    exp_res = query_experiences(
        arch=norm_arch,
        bottleneck=eff_bn,
        family=family,
        query_text=q_extra,
        top_k=top_k_tricks,
        db_path=experience_db_path,
    )
    tricks = exp_res.get("results") or []
    unexplored = _suggest_unexplored_niches(state["cells"], state["island_champions"], limit=4)

    contrastive_block: dict[str, Any] | None = None
    if elite_a is not None and loser is not None:
        reasons = _diagnose_contrastive_loss(elite_a, loser)
        diff_text = _build_unified_diff(elite_a, loser)
        contrastive_block = {
            "winner": _compact_record(elite_a),
            "loser": _compact_record(loser),
            "deltas": {
                "delta_us": round(float(loser.get("us", 0.0)) - float(elite_a.get("us", 0.0)), 4),
                "delta_regs": int(loser.get("regs", 0)) - int(elite_a.get("regs", 0)),
                "delta_smem_bytes": int(loser.get("smem_bytes", 0)) - int(elite_a.get("smem_bytes", 0)),
                "delta_spills": int(loser.get("spills", 0)) - int(elite_a.get("spills", 0)),
                "loser_parity_pass": bool(loser.get("parity_pass", False)),
            },
            "diagnosis": reasons,
            "source_diff": diff_text,
        }

    # Assemble crisp, high-signal markdown prompt for an LLM kernel agent
    lines: list[str] = [
        f"# Evolutionary Kernel Optimization Prompt ({norm_mode.upper()} | target={norm_arch})",
        "",
    ]
    if elite_a is None:
        lines.append(
            "Archive has no parity-passing elites yet. Establish a verified baseline candidate "
            "first and record it via `cuda-xray evolve record`."
        )
    else:
        if norm_mode == "crossover":
            lines.append("## 1. Multi-Island Crossover Parents (MAP-Elites)")
            lines.append(
                f"- **Elite A (Best Overall)**: `{elite_a['variant_id']}` — "
                f"{elite_a['us']:.3f} us | island=`{elite_a['island']}` | "
                f"regs={elite_a['regs']} ({elite_a['reg_bucket']}) | "
                f"smem={elite_a['smem_bytes']} B ({elite_a['smem_bucket']}) | "
                f"spills={elite_a['spills']}"
            )
            if elite_a.get("notes"):
                lines.append(f"  - Notes: {elite_a['notes']}")
            if elite_b is not None:
                lines.append(
                    f"- **Elite B (Diverse Niche — {pairing_kind})**: `{elite_b['variant_id']}` — "
                    f"{elite_b['us']:.3f} us | island=`{elite_b['island']}` | "
                    f"regs={elite_b['regs']} ({elite_b['reg_bucket']}) | "
                    f"smem={elite_b['smem_bytes']} B ({elite_b['smem_bucket']}) | "
                    f"spills={elite_b['spills']}"
                )
                if elite_b.get("notes"):
                    lines.append(f"  - Notes: {elite_b['notes']}")
                lines.append(
                    f"- **Crossover Objective**: Synthesize a child kernel that combines "
                    f"`{elite_a['variant_id']}` ({elite_a['island']}, {elite_a['reg_bucket']} regs) "
                    f"with `{elite_b['variant_id']}` ({elite_b['island']}, {elite_b['smem_bucket']} smem) "
                    f"to beat {elite_a['us']:.3f} us with 0 spills and exact parity."
                )
            else:
                lines.append(
                    "- Only one elite niche is currently occupied; mutate into an unexplored island "
                    "below to unlock cross-island crossover."
                )
        elif norm_mode == "mutate":
            lines.append("## 1. Mutation Parent (Best Elite)")
            lines.append(
                f"- **Parent**: `{elite_a['variant_id']}` — {elite_a['us']:.3f} us | "
                f"island=`{elite_a['island']}` | regs={elite_a['regs']} | "
                f"smem={elite_a['smem_bytes']} B | spills={elite_a['spills']}"
            )
            lines.append(
                "- **Mutation Objective**: Apply one focused structural optimization targeting "
                f"lower latency (<{elite_a['us']:.3f} us) or an unoccupied hardware niche."
            )
        else:
            lines.append("## 1. Contrastive Champion Anchor")
            lines.append(
                f"- **Champion**: `{elite_a['variant_id']}` — {elite_a['us']:.3f} us | "
                f"island=`{elite_a['island']}` | regs={elite_a['regs']} | "
                f"smem={elite_a['smem_bytes']} B | spills={elite_a['spills']}"
            )

        lines.append("")
        lines.append("## 2. Contrastive Reflection (Winner vs Closest Loser)")
        if contrastive_block is not None:
            lw = contrastive_block["loser"]
            d = contrastive_block["deltas"]
            lines.append(
                f"- **Loser**: `{lw['variant_id']}` (island=`{lw['island']}`, "
                f"parity_pass={lw['parity_pass']}, us={lw['us']:.3f}, "
                f"delta_us={d['delta_us']:+.3f}, delta_regs={d['delta_regs']:+d}, "
                f"delta_smem={d['delta_smem_bytes']:+d} B, delta_spills={d['delta_spills']:+d})"
            )
            for reason in contrastive_block["diagnosis"]:
                lines.append(f"  - Why it lost: {reason}")
            if contrastive_block["source_diff"]:
                lines.append("```diff")
                lines.append(contrastive_block["source_diff"])
                lines.append("```")
        else:
            lines.append("- No failed or regressed candidates recorded yet.")

    if unexplored:
        lines.append("")
        lines.append("## 3. High-Value Unexplored Niches")
        for u in unexplored[:3]:
            lines.append(
                f"- `{u['niche_key']}` ({u['priority']}): {u['reason']}"
            )

    if tricks:
        lines.append("")
        lines.append(f"## 4. Matching Hardware Experience Lessons ({norm_arch}, {eff_bn})")
        for idx, tr in enumerate(tricks, start=1):
            lines.append(f"- **{idx}. {tr['title']}** (+{tr.get('gain_pct', 0):.0f}% typ)")
            lines.append(f"  - DO: {tr['do']}")
            lines.append(f"  - AVOID: {tr['avoid']}")

    prompt_text = "\n".join(lines) + "\n"

    return {
        "schema": EVOLUTION_SCHEMA,
        "ok": True,
        "archive": str(arch_p),
        "mode": norm_mode,
        "arch": norm_arch,
        "bottleneck": eff_bn,
        "family": family,
        "pairing_kind": pairing_kind,
        "parents": {
            "elite_a": _compact_record(elite_a) if elite_a else None,
            "elite_b": _compact_record(elite_b) if elite_b else None,
        },
        "contrastive_reflection": contrastive_block,
        "unexplored_niches": unexplored,
        "experience_tricks": [
            {
                "id": t.get("id"),
                "title": t.get("title"),
                "do": t.get("do"),
                "avoid": t.get("avoid"),
                "gain_pct": t.get("gain_pct"),
                "score": t.get("score"),
            }
            for t in tricks
        ],
        "prompt_text": prompt_text,
    }


def format_grid_text(grid: dict[str, Any]) -> str:
    """Render concise human-readable summary for `cuda-xray evolve grid`."""
    lines = [
        f"MAP-Elites Archive: {grid.get('archive')}",
        f"  Records: {grid.get('total_records', 0)} "
        f"(pass={grid.get('parity_pass_count', 0)}, fail={grid.get('parity_fail_count', 0)}) | "
        f"Occupied niches: {grid.get('occupied_cells', 0)}/{grid.get('total_possible_cells', 120)} "
        f"({grid.get('coverage_pct', 0.0):.1f}%)",
    ]
    best = grid.get("best_overall")
    if best:
        lines.append(
            f"  Best overall: {best['variant_id']} — {best['us']:.3f} us "
            f"[{best['niche_key']}] (regs={best['regs']}, smem={best['smem_bytes']}B, spills={best['spills']})"
        )
    champs = grid.get("island_champions") or {}
    if champs:
        lines.append("  Island champions:")
        for isl, rec in champs.items():
            lines.append(
                f"    - {isl:16s} {rec['variant_id']:20s} {rec['us']:8.3f} us  "
                f"regs={rec['regs']:3d} ({rec['reg_bucket']})  smem={rec['smem_bytes']:6d}B ({rec['smem_bucket']})"
            )
    unexp = grid.get("unexplored_niches") or []
    if unexp:
        lines.append("  Suggested next unexplored niches:")
        for u in unexp[:5]:
            lines.append(f"    - {u['niche_key']} ({u['priority']}): {u['reason']}")
    return "\n".join(lines)
