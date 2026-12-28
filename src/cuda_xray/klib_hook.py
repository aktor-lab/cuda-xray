"""Silent-when-unconfigured external kernel library lookup hook for `cuda-xray inspect`.

Completely inert by default: when neither `CUDA_XRAY_KLIB_BIN` nor
`~/.config/cuda-xray/klib.json` is configured, performs zero subprocess calls,
zero directory scanning, and emits no keys or text.

When explicitly configured locally, invokes the configured binary with a hard
2-second timeout and fail-open behavior strictly for `PRIORITY: HIGH` bottlenecks
(never for `AMDAHL_SKIP_MICRO` or Tier 3 flag sweeps, and on `ROOFLINE_STOP` only
when the inferred op maps to `fusion`, `megakernel`, or `pdl`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Callable, Mapping, Sequence

DEFAULT_TIMEOUT_S = 2.0
FUSION_PDL_OPS: frozenset[str] = frozenset({"fusion", "megakernel", "pdl"})

_OP_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pdl", ("pdl", "griddepcontrol")),
    ("megakernel", ("megakernel", "mega_fusion")),
    ("fusion", ("fused", "fusion", "sandwich", "ihc")),
    ("flashmla", ("flashmla", "mla")),
    ("moe", ("moe", "expert", "router")),
    ("gemv", ("gemv", "mmvq", "lm_head")),
    ("gemm", ("gemm", "wgemm", "matmul", "cutlass", "cublas")),
    ("attention", ("gqa", "attn", "attention", "flash", "sdpa")),
    ("rmsnorm", ("rmsnorm", "rms_norm", "layernorm", "norm")),
    ("softmax", ("softmax",)),
    ("rope", ("rope", "rotary")),
    ("swiglu", ("swiglu", "silu", "geglu")),
    ("quant", ("quant", "dequant", "exl3", "nvfp4", "mxfp8", "fp4", "fp8", "trellis", "fitq")),
    ("speculative", ("draft", "dflash", "spec", "verify")),
)

_COMPACT_HIT_KEYS: tuple[str, ...] = (
    "id",
    "title",
    "name",
    "op",
    "arch",
    "score",
    "status",
    "donor_status",
    "summary",
    "path",
    "source",
)


def _resolve_home_dir(env: Mapping[str, str] | None = None) -> Path | None:
    if env is not None and "HOME" in env:
        raw = str(env.get("HOME") or "").strip()
        return Path(raw) if raw else None
    try:
        return Path.home()
    except RuntimeError:
        return None


def _expand_path(raw: str, home_dir: Path | None) -> str:
    s = raw.strip()
    if s.startswith("~/") and home_dir is not None:
        return str(home_dir / s[2:])
    return str(Path(s).expanduser())


def resolve_klib_config(env: Mapping[str, str] | None = None) -> dict[str, str | None] | None:
    """Resolve optional local external library configuration.

    Lookup order:
      1. `CUDA_XRAY_KLIB_BIN` (with optional `CUDA_XRAY_KLIB_ROOT`)
      2. `~/.config/cuda-xray/klib.json` (`{"bin": "...", "root": "..."}`)

    Returns `None` immediately when unconfigured.
    """
    e = os.environ if env is None else env
    home_dir = _resolve_home_dir(env)

    raw_bin = str(e.get("CUDA_XRAY_KLIB_BIN") or "").strip()
    if raw_bin:
        raw_root = str(e.get("CUDA_XRAY_KLIB_ROOT") or "").strip()
        return {
            "bin": _expand_path(raw_bin, home_dir),
            "root": _expand_path(raw_root, home_dir) if raw_root else None,
            "source": "env",
        }

    if home_dir is None:
        return None

    cfg_path = home_dir / ".config" / "cuda-xray" / "klib.json"
    try:
        if not cfg_path.is_file():
            return None
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    if not isinstance(loaded, dict):
        return None
    cfg_bin = loaded.get("bin")
    if not isinstance(cfg_bin, str) or not cfg_bin.strip():
        return None
    cfg_root = loaded.get("root")
    root_val = (
        _expand_path(cfg_root, home_dir)
        if isinstance(cfg_root, str) and cfg_root.strip()
        else None
    )
    return {
        "bin": _expand_path(cfg_bin, home_dir),
        "root": root_val,
        "source": "config",
    }


def infer_external_op(
    bottleneck: Mapping[str, Any],
    *,
    tier0_fusion_pdl: bool = False,
    mega_fusion_candidates: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Infer a concise `--op` token from the active bottleneck or fusion/PDL detector."""
    if tier0_fusion_pdl or mega_fusion_candidates:
        if mega_fusion_candidates and isinstance(mega_fusion_candidates[0], Mapping):
            triggers = list(mega_fusion_candidates[0].get("triggers") or [])
            if triggers == ["zero_pdl_repeated_layers"]:
                return "pdl"
        return "megakernel"

    blob = " ".join(
        str(bottleneck.get(k) or "")
        for k in ("short_name", "base_name", "kernel")
    ).lower()
    for op_name, needles in _OP_PATTERNS:
        if any(needle in blob for needle in needles):
            return op_name

    fallback = re.sub(r"[^a-z0-9_]+", "_", str(bottleneck.get("short_name") or "").lower()).strip("_")
    return fallback[:48] if fallback else "kernel"


def should_query_external_library(
    *,
    bottleneck: Mapping[str, Any],
    tier: str,
    roofline_stop: bool,
    op: str,
) -> bool:
    """Enforce strict gating: PRIORITY: HIGH only, no AMDAHL_SKIP_MICRO / Tier 3, fusion/pdl on ROOFLINE_STOP."""
    if "TIER 3" in str(tier or "").upper():
        return False
    if bool(bottleneck.get("amdahl_skip_micro", False)):
        return False
    prio = str(bottleneck.get("priority") or "").strip()
    if roofline_stop:
        return op in FUSION_PDL_OPS and prio in ("PRIORITY: HIGH", "PRIORITY: ROOF_PRESSURE_ROTATE")
    return prio == "PRIORITY: HIGH"


def _compact_hits(payload: Any, *, top_n: int = 3) -> list[dict[str, Any]]:
    raw_items: Any = None
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        for key in ("matches", "hits", "results", "entries"):
            val = payload.get(key)
            if isinstance(val, list):
                raw_items = val
                break
    if not isinstance(raw_items, list):
        return []

    compact: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        entry: dict[str, Any] = {}
        for k in _COMPACT_HIT_KEYS:
            val = item.get(k)
            if val is not None and val != "":
                entry[k] = val
        if not entry:
            for k, val in list(item.items())[:6]:
                if isinstance(val, (str, int, float, bool)):
                    entry[str(k)] = val
        if entry:
            compact.append(entry)
        if len(compact) >= top_n:
            break
    return compact


def query_external_library(
    *,
    arch: str,
    bottleneck: Mapping[str, Any],
    tier: str,
    roofline_stop: bool = False,
    tier0_fusion_pdl: bool = False,
    mega_fusion_candidates: Sequence[Mapping[str, Any]] = (),
    timeout_s: float = DEFAULT_TIMEOUT_S,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[dict[str, Any]] | None:
    """Query an explicitly configured external kernel library with fail-open 2s timeout.

    Returns `None` whenever unconfigured, gated off, empty, timed out, or errored.
    """
    cfg = resolve_klib_config(env=env)
    if cfg is None:
        return None

    op = infer_external_op(
        bottleneck,
        tier0_fusion_pdl=tier0_fusion_pdl,
        mega_fusion_candidates=mega_fusion_candidates,
    )
    if not should_query_external_library(
        bottleneck=bottleneck,
        tier=tier,
        roofline_stop=roofline_stop,
        op=op,
    ):
        return None

    cmd = [
        str(cfg["bin"]),
        "match",
        "--backend",
        "cuda",
        "--arch",
        str(arch),
        "--op",
        op,
        "--top",
        "3",
        "--json",
    ]
    if cfg.get("root"):
        cmd.extend(["--root", str(cfg["root"])])

    sub_env = dict(os.environ if env is None else env)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    runner = subprocess.run if run_fn is None else run_fn

    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
            env=sub_env,
        )
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None

    if getattr(proc, "returncode", 1) != 0:
        return None
    raw_out = getattr(proc, "stdout", "") or ""
    if not raw_out.strip():
        return None

    try:
        parsed = json.loads(raw_out)
    except ValueError:
        return None

    hits = _compact_hits(parsed, top_n=3)
    return hits if hits else None


def format_external_library_hits_line(hits: Sequence[Mapping[str, Any]] | None) -> str | None:
    """Format a concise 1-line summary of external library hits for text output."""
    if not hits:
        return None
    parts: list[str] = []
    for h in hits[:3]:
        label = str(h.get("id") or h.get("title") or h.get("name") or "").strip()
        if not label:
            continue
        meta_bits: list[str] = []
        status = h.get("status") or h.get("donor_status")
        if status:
            meta_bits.append(str(status))
        if h.get("score") is not None:
            meta_bits.append(f"score={h['score']}")
        parts.append(f"{label} ({', '.join(meta_bits)})" if meta_bits else label)
    if not parts:
        return None
    return f"External Library Hits: {'; '.join(parts)}"
