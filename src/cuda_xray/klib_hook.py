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
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_TIMEOUT_S = 2.0
FUSION_PDL_OPS: frozenset[str] = frozenset({"fusion", "megakernel", "pdl"})

_OP_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("flashmla", ("flashmla", "mla")),
    ("speculative", ("draft", "dflash", "dfly", "spec", "verify")),
    ("moe", ("moe", "expert", "router")),
    ("attention", ("gqa", "attn", "attention", "flash", "sdpa", "swa", "indexer")),
    ("fusion", ("sandwich", "ihc")),
    ("gemv", ("gemv", "mmvq", "lm_head")),
    ("gemm", ("gemm", "wgemm", "matmul", "cutlass", "cublas")),
    ("rmsnorm", ("rmsnorm", "rms_norm", "layernorm", "norm")),
    ("softmax", ("softmax",)),
    ("rope", ("rope", "rotary")),
    ("swiglu", ("swiglu", "silu", "geglu")),
    ("quant", ("quant", "dequant", "exl3", "nvfp4", "mxfp8", "fp4", "fp8", "trellis", "fitq", "hadamard", "fwht")),
    ("pdl", ("pdl", "griddepcontrol")),
    ("megakernel", ("megakernel", "mega_fusion")),
    ("fusion", ("fused", "fusion")),
)

_QUANT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("exl3", ("exl3", "trellis")),
    ("nvfp4", ("nvfp4", "fp4")),
    ("mxfp8", ("mxfp8",)),
    ("fp8", ("fp8",)),
    ("bf16", ("bf16",)),
    ("int4", ("int4", "w4a")),
    ("int8", ("int8", "w8a")),
)

_COMPACT_HIT_KEYS: tuple[str, ...] = (
    "id",
    "title",
    "name",
    "op",
    "op_family",
    "arch",
    "arch_status",
    "maturity",
    "score",
    "status",
    "donor_status",
    "regs",
    "lmem_spill_bytes",
    "summary",
    "path",
    "source_rel",
    "source",
    "license",
    "exportable_to_public",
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


def _parse_bool_flag(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return False


def resolve_klib_config(env: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """Resolve optional local external library configuration.

    Lookup order:
      1. `CUDA_XRAY_KLIB_BIN` (with optional `CUDA_XRAY_KLIB_ROOT`, `CUDA_XRAY_KLIB_WRITEBACK`)
      2. `~/.config/cuda-xray/klib.json` (`{"bin": "...", "root": "...", "writeback": false}`)

    Returns `None` immediately when unconfigured. Write-back defaults strictly to `False`.
    """
    e = os.environ if env is None else env
    home_dir = _resolve_home_dir(env)

    raw_bin = str(e.get("CUDA_XRAY_KLIB_BIN") or "").strip()
    if raw_bin:
        raw_root = str(e.get("CUDA_XRAY_KLIB_ROOT") or "").strip()
        return {
            "bin": _expand_path(raw_bin, home_dir),
            "root": _expand_path(raw_root, home_dir) if raw_root else None,
            "writeback": _parse_bool_flag(e.get("CUDA_XRAY_KLIB_WRITEBACK")),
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
    wb_env = e.get("CUDA_XRAY_KLIB_WRITEBACK")
    writeback = _parse_bool_flag(wb_env) if wb_env is not None else bool(loaded.get("writeback") is True)
    return {
        "bin": _expand_path(cfg_bin, home_dir),
        "root": root_val,
        "writeback": writeback,
        "source": "config",
    }


def _item_blob(item: Mapping[str, Any]) -> str:
    return " ".join(
        str(item.get(k) or "")
        for k in ("short_name", "base_name", "kernel")
    ).lower()


def _match_op_patterns(item: Mapping[str, Any]) -> str | None:
    blob = _item_blob(item)
    for op_name, needles in _OP_PATTERNS:
        if any(needle in blob for needle in needles):
            return op_name
    return None


def _structural_tier0_op(
    tier0_fusion_pdl: bool,
    mega_fusion_candidates: Sequence[Mapping[str, Any]],
) -> str | None:
    if not (tier0_fusion_pdl or mega_fusion_candidates):
        return None
    if mega_fusion_candidates and isinstance(mega_fusion_candidates[0], Mapping):
        triggers = list(mega_fusion_candidates[0].get("triggers") or [])
        if triggers == ["zero_pdl_repeated_layers"]:
            return "pdl"
    return "megakernel"


def infer_external_quant(bottleneck: Mapping[str, Any]) -> str | None:
    """Infer an optional concise `--quant` token from a kernel name."""
    blob = _item_blob(bottleneck)
    for quant_name, needles in _QUANT_PATTERNS:
        if any(needle in blob for needle in needles):
            return quant_name
    return None


def infer_external_op(
    bottleneck: Mapping[str, Any],
    *,
    tier0_fusion_pdl: bool = False,
    mega_fusion_candidates: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Infer a concise `--op` token from the active bottleneck or fusion/PDL detector."""
    matched = _match_op_patterns(bottleneck)
    if matched is not None and matched not in ("fusion", "megakernel", "pdl"):
        return matched
    structural = _structural_tier0_op(tier0_fusion_pdl, mega_fusion_candidates)
    if structural is not None:
        return structural
    if matched is not None:
        return matched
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


def _run_one_klib_query(
    *,
    cfg: Mapping[str, str | None],
    arch: str,
    op: str,
    quant: str | None,
    timeout_s: float,
    sub_env: Mapping[str, str],
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> list[dict[str, Any]]:
    cmd = [
        str(cfg["bin"]),
        "match",
        "--backend",
        "cuda",
        "--arch",
        str(arch),
        "--op",
        op,
    ]
    if quant:
        cmd.extend(["--quant", str(quant)])
    cmd.extend(["--top", "3", "--json"])
    if cfg.get("root"):
        cmd.extend(["--root", str(cfg["root"])])

    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(0.05, float(timeout_s)),
            check=False,
            env=dict(sub_env),
        )
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return []

    if getattr(proc, "returncode", 1) != 0:
        return []
    raw_out = getattr(proc, "stdout", "") or ""
    if not raw_out.strip():
        return []

    try:
        parsed = json.loads(raw_out)
    except ValueError:
        return []
    return _compact_hits(parsed, top_n=3)


def _build_external_queries(
    *,
    bottleneck: Mapping[str, Any],
    tier0_fusion_pdl: bool,
    mega_fusion_candidates: Sequence[Mapping[str, Any]],
    top_kernels: Sequence[Mapping[str, Any]],
    prefill_dequant_once: Mapping[str, Any] | None,
    drafter_audit: Mapping[str, Any] | None,
    primary_op: str,
) -> list[tuple[str, str | None]]:
    queries: list[tuple[str, str | None]] = []
    seen: set[tuple[str, str | None]] = set()

    def _add(op: str, quant: str | None) -> None:
        key = (str(op), str(quant) if quant else None)
        if not key[0] or key in seen or len(queries) >= 3:
            return
        seen.add(key)
        queries.append(key)

    _add(primary_op, infer_external_quant(bottleneck))

    structural_op = _structural_tier0_op(tier0_fusion_pdl, mega_fusion_candidates)
    if structural_op is not None:
        _add(structural_op, None)

    for k in top_kernels[:3]:
        if not isinstance(k, Mapping):
            continue
        if bool(k.get("amdahl_skip_micro", False)):
            continue
        if str(k.get("priority") or "").strip() != "PRIORITY: HIGH":
            continue
        _add(infer_external_op(k), infer_external_quant(k))

    if isinstance(drafter_audit, Mapping) and bool(drafter_audit.get("detected")) and (drafter_audit.get("flags") or []):
        _add("speculative", None)

    if isinstance(prefill_dequant_once, Mapping) and bool(prefill_dequant_once.get("triggered")):
        dq_quant: str | None = None
        for fk in (prefill_dequant_once.get("flagged_kernels") or []):
            if isinstance(fk, Mapping):
                dq_quant = infer_external_quant(fk)
                if dq_quant:
                    break
        _add("quant", dq_quant)

    return queries


def query_external_library(
    *,
    arch: str,
    bottleneck: Mapping[str, Any],
    tier: str,
    roofline_stop: bool = False,
    tier0_fusion_pdl: bool = False,
    mega_fusion_candidates: Sequence[Mapping[str, Any]] = (),
    top_kernels: Sequence[Mapping[str, Any]] = (),
    prefill_dequant_once: Mapping[str, Any] | None = None,
    drafter_audit: Mapping[str, Any] | None = None,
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

    primary_op = infer_external_op(
        bottleneck,
        tier0_fusion_pdl=tier0_fusion_pdl,
        mega_fusion_candidates=mega_fusion_candidates,
    )
    if not should_query_external_library(
        bottleneck=bottleneck,
        tier=tier,
        roofline_stop=roofline_stop,
        op=primary_op,
    ):
        return None

    queries = _build_external_queries(
        bottleneck=bottleneck,
        tier0_fusion_pdl=tier0_fusion_pdl,
        mega_fusion_candidates=mega_fusion_candidates,
        top_kernels=top_kernels,
        prefill_dequant_once=prefill_dequant_once,
        drafter_audit=drafter_audit,
        primary_op=primary_op,
    )

    sub_env = dict(os.environ if env is None else env)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    runner = subprocess.run if run_fn is None else run_fn
    deadline = time.monotonic() + float(timeout_s)

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for q_op, q_quant in queries:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        used_quant = q_quant
        hits = _run_one_klib_query(
            cfg=cfg,
            arch=arch,
            op=q_op,
            quant=q_quant,
            timeout_s=remaining,
            sub_env=sub_env,
            runner=runner,
        )
        if not hits and q_quant:
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                used_quant = None
                hits = _run_one_klib_query(
                    cfg=cfg,
                    arch=arch,
                    op=q_op,
                    quant=None,
                    timeout_s=remaining,
                    sub_env=sub_env,
                    runner=runner,
                )
        for h in hits:
            hit_id = str(h.get("id") or h.get("title") or h.get("name") or "").strip()
            if not hit_id or hit_id in seen_ids:
                continue
            seen_ids.add(hit_id)
            enriched = dict(h)
            enriched["matched_op"] = q_op
            if used_quant:
                enriched["matched_quant"] = used_quant
            collected.append(enriched)
            if len(collected) >= 6:
                break
        if len(collected) >= 6:
            break

    return collected if collected else None


def format_external_library_hits_line(
    hits: Sequence[Mapping[str, Any]] | None,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Format a concise summary of external library hits (plus optional pull/tournament tips)."""
    if not hits:
        return None
    parts: list[str] = []
    top_id: str | None = None
    for h in hits[:6]:
        label = str(h.get("id") or h.get("title") or h.get("name") or "").strip()
        if not label:
            continue
        if top_id is None:
            top_id = label
        meta_bits: list[str] = []
        m_op = str(h.get("matched_op") or "").strip()
        m_quant = str(h.get("matched_quant") or "").strip()
        if m_op:
            meta_bits.append(f"{m_op}/{m_quant}" if m_quant else m_op)
        status = h.get("arch_status") or h.get("status") or h.get("donor_status")
        if status:
            meta_bits.append(str(status))
        regs = h.get("regs")
        spill = h.get("lmem_spill_bytes")
        if regs is not None and int(regs) > 0:
            spill_val = int(spill) if spill is not None else 0
            meta_bits.append(f"{int(regs)}r/{spill_val}sp")
        if h.get("score") is not None:
            meta_bits.append(f"score={h['score']}")
        parts.append(f"{label} ({', '.join(meta_bits)})" if meta_bits else label)
    if not parts:
        return None
    line = f"External Library Hits: {'; '.join(parts)}"
    if top_id and resolve_klib_config(env=env) is not None:
        line += (
            f"\n  External Library Pull Tip: inspect or export via "
            f"`cuda-xray library show {top_id}` or "
            f"`cuda-xray library export {top_id} --out ./donors --public-safe`"
        )
    if len(hits) >= 2:
        line += (
            "\n  External Library Race Tip: inspect top donors and batch-race via "
            "`cuda-xray race --tournament --variants <v1.cu,v2.cu,...>`"
        )
    return line


def format_promote_winner_tip(
    *,
    kernel_id: str,
    source: str,
    arch: str,
    op_family: str = "<op>",
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Return a 1-line promote tip strictly when an external library plugin is configured."""
    if resolve_klib_config(env=env) is None:
        return None
    kid = str(kernel_id or "<id>").strip() or "<id>"
    src = str(source or "<file>").strip() or "<file>"
    arch_s = str(arch or "sm_120a").strip() or "sm_120a"
    op_s = str(op_family or "<op>").strip() or "<op>"
    return (
        f"External Library Promote Tip: contribute this new win via "
        f"`cuda-xray library promote {kid} --source {src} --arch {arch_s} --op-family {op_s}`"
    )


def format_record_trap_tip(
    *,
    trap_id: str,
    arch: str,
    op: str = "<op>",
    symptom: str = "<symptom>",
    why: str = "<why>",
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Return a 1-line trap-logging tip strictly when an external library plugin is configured."""
    if resolve_klib_config(env=env) is None:
        return None
    tid = str(trap_id or "<trap_id>").strip() or "<trap_id>"
    arch_s = str(arch or "sm_120a").strip() or "sm_120a"
    op_s = str(op or "<op>").strip() or "<op>"
    sym_s = str(symptom or "<symptom>").replace('"', "'").strip()
    why_s = str(why or "<why>").replace('"', "'").strip()
    if len(sym_s) > 72:
        sym_s = sym_s[:69] + "..."
    if len(why_s) > 72:
        why_s = why_s[:69] + "..."
    return (
        f"External Library Trap Tip: log reusable troubles via "
        f'`cuda-xray library record-trap {tid} --arch {arch_s} --op {op_s} '
        f'--symptom "{sym_s}" --why "{why_s}"`'
    )


def run_library_status(*, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Report optional external kernel library plugin configuration status (always exit 0)."""
    cfg = resolve_klib_config(env=env)
    if cfg is None:
        return {
            "ok": True,
            "configured": False,
            "bin": None,
            "root": None,
            "writeback": False,
            "source": None,
            "exit_code": 0,
        }
    return {
        "ok": True,
        "configured": True,
        "bin": cfg.get("bin"),
        "root": cfg.get("root"),
        "writeback": bool(cfg.get("writeback")),
        "source": cfg.get("source"),
        "exit_code": 0,
    }


def unconfigured_library_error() -> str:
    """Return generic user-facing message when an external library action is run unconfigured."""
    return (
        "No external kernel library plugin is configured. "
        "Set CUDA_XRAY_KLIB_BIN or create ~/.config/cuda-xray/klib.json "
        '({"bin": "/path/to/plugin", "root": "/path/to/root", "writeback": false}).'
    )


def format_library_json_stdout(raw_stdout: str) -> str:
    """Guarantee valid JSON output for successful `cuda-xray library ... --json` calls."""
    text = str(raw_stdout or "")
    stripped = text.strip()
    if stripped:
        try:
            json.loads(stripped)
            return text if text.endswith("\n") else text + "\n"
        except ValueError:
            pass
    return json.dumps({"ok": True, "output": stripped}, indent=2) + "\n"


def run_library_command(
    plugin_args: Sequence[str],
    *,
    timeout_s: float = 30.0,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Forward a `cuda-xray library` subcommand to the configured plugin binary.

    Injects `--root <cfg['root']>` when configured and strips GPU visibility via
    `CUDA_VISIBLE_DEVICES=""`. Returns exit code 2 with a clean error when unconfigured.
    """
    cfg = resolve_klib_config(env=env)
    if cfg is None:
        return {
            "ok": False,
            "configured": False,
            "exit_code": 2,
            "stdout": "",
            "stderr": "",
            "error": unconfigured_library_error(),
        }

    cmd = [str(cfg["bin"]), *[str(a) for a in plugin_args]]
    if cfg.get("root") and "--root" not in cmd[1:]:
        cmd.extend(["--root", str(cfg["root"])])

    sub_env = dict(os.environ if env is None else env)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    runner = subprocess.run if run_fn is None else run_fn
    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(0.5, float(timeout_s)),
            check=False,
            env=sub_env,
        )
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
        return {
            "ok": False,
            "configured": True,
            "exit_code": 2,
            "command": cmd,
            "stdout": "",
            "stderr": "",
            "error": f"External kernel library plugin failed: {exc}",
        }

    rc = int(getattr(proc, "returncode", 1))
    return {
        "ok": rc == 0,
        "configured": True,
        "exit_code": rc,
        "command": cmd,
        "stdout": str(getattr(proc, "stdout", "") or ""),
        "stderr": str(getattr(proc, "stderr", "") or ""),
        "error": None,
    }


def _invoke_writeback(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    env: Mapping[str, str] | None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None,
) -> dict[str, Any] | None:
    sub_env = dict(os.environ if env is None else env)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    runner = subprocess.run if run_fn is None else run_fn
    try:
        proc = runner(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=max(0.1, float(timeout_s)),
            check=False,
            env=sub_env,
        )
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    raw_out = getattr(proc, "stdout", "") or ""
    if not raw_out.strip():
        return {"ok": True}
    try:
        parsed = json.loads(raw_out)
        return parsed if isinstance(parsed, dict) else {"ok": True}
    except ValueError:
        return {"ok": True}


def writeback_external_tournament(
    result: Mapping[str, Any],
    *,
    donor_map_path: str | Path | None = None,
    sku: str | None = None,
    cuda_version: str | None = None,
    condition: str | None = None,
    timeout_s: float = 5.0,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any] | None:
    """Fail-open opt-in write-back for executed tournament receipts."""
    cfg = resolve_klib_config(env=env)
    if cfg is None or not cfg.get("writeback"):
        return None
    if not result.get("runtime_verified") and result.get("mode") != "executed":
        return None
    with tempfile.TemporaryDirectory(prefix="cxray_wb_") as td:
        rec_p = Path(td) / "tournament.json"
        rec_p.write_text(json.dumps(dict(result)), encoding="utf-8")
        cmd = [str(cfg["bin"]), "ingest-tournament", str(rec_p)]
        if donor_map_path:
            cmd.extend(["--donor-map", str(donor_map_path)])
        if sku:
            cmd.extend(["--sku", str(sku)])
        if cuda_version:
            cmd.extend(["--cuda", str(cuda_version)])
        if condition:
            cmd.extend(["--condition", str(condition)])
        if cfg.get("root"):
            cmd.extend(["--root", str(cfg["root"])])
        cmd.append("--json")
        return _invoke_writeback(cmd, timeout_s=timeout_s, env=env, run_fn=run_fn)


def writeback_external_ablate(
    result: Mapping[str, Any],
    *,
    donor_map_path: str | Path | None = None,
    arch: str | None = None,
    condition: str | None = None,
    timeout_s: float = 5.0,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any] | None:
    """Fail-open opt-in write-back for pairwise interaction terms from ablation analysis."""
    cfg = resolve_klib_config(env=env)
    if cfg is None or not cfg.get("writeback"):
        return None
    pairs = result.get("pairwise_interactions")
    if not isinstance(pairs, list) or not pairs:
        return None
    with tempfile.TemporaryDirectory(prefix="cxray_wb_") as td:
        rec_p = Path(td) / "ablate.json"
        rec_p.write_text(json.dumps(dict(result)), encoding="utf-8")
        cmd = [str(cfg["bin"]), "ingest-ablate", str(rec_p)]
        if donor_map_path:
            cmd.extend(["--donor-map", str(donor_map_path)])
        if arch:
            cmd.extend(["--arch", str(arch)])
        if condition:
            cmd.extend(["--condition", str(condition)])
        if cfg.get("root"):
            cmd.extend(["--root", str(cfg["root"])])
        cmd.append("--json")
        return _invoke_writeback(cmd, timeout_s=timeout_s, env=env, run_fn=run_fn)


def writeback_external_graduate(
    result: Mapping[str, Any],
    *,
    donor_id: str | None = None,
    arch: str | None = None,
    sku: str | None = None,
    cuda_version: str | None = None,
    timeout_s: float = 5.0,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any] | None:
    """Fail-open opt-in write-back for graduated kernel receipts."""
    cfg = resolve_klib_config(env=env)
    if cfg is None or not cfg.get("writeback"):
        return None
    if not donor_id or str(result.get("verdict") or "") != "GRADUATED":
        return None
    cmd = [
        str(cfg["bin"]),
        "record-receipt",
        str(donor_id),
        "--arch",
        str(arch or result.get("arch") or "sm_120a"),
        "--status",
        "verified_gpu",
    ]
    if sku:
        cmd.extend(["--sku", str(sku)])
    if cuda_version:
        cmd.extend(["--cuda", str(cuda_version)])
    pick = result.get("pick_result")
    if isinstance(pick, Mapping):
        gain = pick.get("speedup_pct") or pick.get("median_gain_pct")
        if gain is not None:
            cmd.extend(["--speedup", f"+{float(gain):.1f}%"])
    if cfg.get("root"):
        cmd.extend(["--root", str(cfg["root"])])
    cmd.append("--json")
    return _invoke_writeback(cmd, timeout_s=timeout_s, env=env, run_fn=run_fn)
