"""Runtime `--exp` warm-server ablation & 2-stage interaction attribution (`cuda-xray ablate`).

Supports four experimental designs on ONE warm resident server (zero rebuilds, zero
model reloads):
  1. `loo`         : Leave-One-Out (`All-OFF`, `All-ON`, plus each toggle disabled one at a time; `k + 2` runs).
  2. `pb`          : Exact Plackett-Burman orthogonal screening (`N=8` for `k<=7`, `N=12` for `k<=11`)
                     plus explicit `All-OFF` (`y_0`) and `All-ON` (`y_all`) anchors.
  3. `pb-foldover` : Resolution IV folded Plackett-Burman (`2N` runs + anchors), mathematically
                     de-aliasing ALL main effects from 2-factor interactions.
  4. `factorial`   : Full `2^k` factorial (`k<=4`) with exact OLS solving all main effects `beta_i`
                     and all pairwise 2-factor interaction terms `beta_ij` (`synergy` vs `interference`).

Also includes `emit-toggle-header` (`--lang cpp|zig`) for drop-in zero-overhead runtime
`--exp` / env toggle headers in C++ and Zig engines.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Pure Python stdlib. Python 3.9+ compatible.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import statistics
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

from .methodology import (
    DEFAULT_MAX_KL,
    DEFAULT_PARITY_MODE,
    DEFAULT_SALVAGE_E2E_PCT,
    evaluate_control_variance,
    evaluate_salvage_candidate,
    normalize_parity_mode,
)

ABLATE_PLAN_SCHEMA = "cuda-xray-ablate-plan/1"
ABLATE_RESULTS_SCHEMA = "cuda-xray-ablate-results/1"
ABLATE_ANALYSIS_SCHEMA = "cuda-xray-ablate-analysis/1"
ABLATE_HEADER_SCHEMA = "cuda-xray-ablate-header/1"

VALID_DESIGNS = ("auto", "loo", "pb", "pb-foldover", "factorial")
VALID_DIRECTIONS = ("lower", "higher")
PAIRED_METRIC_KEYS: tuple[str, ...] = ("ms_per_round", "tau", "tok_s", "wall_agg")
PAIRED_METRIC_DIRECTIONS: dict[str, str] = {
    "ms_per_round": "lower",
    "tau": "higher",
    "tok_s": "higher",
    "wall_agg": "higher",
}
_RE_PTX_ATOMIC_GLOBAL_ADD = re.compile(r"\b(?:atom|red)(?:\.[A-Za-z0-9_]+)*\.global(?:\.[A-Za-z0-9_]+)*\.add\b")

# Exact Plackett-Burman cyclic generator rows (Plackett & Burman 1946)
# N=8 (7 columns): cyclic shifts of length 7 + all-minus 8th row
_PB8_GEN = [1, 1, 1, -1, 1, -1, -1]
# N=12 (11 columns): cyclic shifts of length 11 + all-minus 12th row
_PB12_GEN = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]


def _parse_toggles(raw: Sequence[str] | str) -> list[str]:
    if isinstance(raw, str):
        items = [raw]
    else:
        items = list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for part in str(item).split(","):
            tok = part.strip()
            if not tok:
                continue
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", tok):
                raise ValueError(
                    f"Invalid toggle name {tok!r}: must start with letter/underscore and contain only [A-Za-z0-9_-]."
                )
            if tok not in seen:
                out.append(tok)
                seen.add(tok)
    if not out:
        raise ValueError("Provide at least one toggle name via --toggles a,b,c.")
    return out


def _plackett_burman_matrix(k: int) -> tuple[int, list[list[int]]]:
    """Return `(N, matrix)` of exact orthogonal Plackett-Burman ±1 rows (`N=8` or `N=12`)."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if k <= 7:
        gen = _PB8_GEN
        n_runs = 8
    elif k <= 11:
        gen = _PB12_GEN
        n_runs = 12
    else:
        raise ValueError(f"Plackett-Burman supports up to 11 toggles (got {k}). Split into <=11 toggles per screen.")

    m = len(gen)
    rows: list[list[int]] = []
    for shift in range(m):
        # Cyclic right-shift of generator
        full_row = [gen[(j - shift) % m] for j in range(m)]
        rows.append(full_row[:k])
    rows.append([-1] * k)
    return n_runs, rows


def _format_exp_flags(toggles_on: Sequence[str], exp_flag_name: str = "--exp") -> tuple[str, str]:
    csv_val = ",".join(toggles_on)
    if not csv_val:
        return "", ""
    if exp_flag_name:
        return f"{exp_flag_name} {csv_val}", csv_val
    return csv_val, csv_val


def _make_run_record(
    *,
    run_id: str,
    role: str,
    x_vec: Sequence[int],
    toggles: Sequence[str],
    exp_flag_name: str,
) -> dict[str, Any]:
    x_list = [1 if int(v) > 0 else -1 for v in x_vec]
    on = [t for t, v in zip(toggles, x_list) if v > 0]
    exp_flags, exp_csv = _format_exp_flags(on, exp_flag_name=exp_flag_name)
    return {
        "run_id": run_id,
        "role": role,
        "x": x_list,
        "z": [1 if v > 0 else 0 for v in x_list],
        "toggles_on": on,
        "exp_csv": exp_csv,
        "exp_flags": exp_flags,
    }


def plan_ablation(
    toggles: Sequence[str] | str,
    *,
    design: str = "auto",
    direction: str = "lower",
    replicates: int = 1,
    exp_flag_name: str = "--exp",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate an exact warm-server ablation schedule (`loo`, `pb`, `pb-foldover`, `factorial`)."""
    t_list = _parse_toggles(toggles)
    k = len(t_list)
    des = str(design or "auto").strip().lower()
    if des not in VALID_DESIGNS:
        raise ValueError(f"Unsupported design {design!r}. Expected one of {VALID_DESIGNS}.")
    dir_norm = str(direction or "lower").strip().lower()
    if dir_norm not in VALID_DIRECTIONS:
        raise ValueError(f"Unsupported direction {direction!r}. Expected 'lower' or 'higher'.")
    if replicates <= 0:
        raise ValueError(f"replicates must be positive, got {replicates}")

    resolved_design = des
    if des == "auto":
        if k <= 4:
            resolved_design = "loo"
        elif k <= 11:
            resolved_design = "pb"
        else:
            raise ValueError(f"auto design supports up to 11 toggles (got {k}).")

    runs: list[dict[str, Any]] = []
    pb_n: int | None = None
    resolution: str

    if resolved_design == "loo":
        resolution = "LOO (main effects + additivity gap)"
        runs.append(_make_run_record(run_id="anchor_off", role="anchor_off", x_vec=[-1] * k, toggles=t_list, exp_flag_name=exp_flag_name))
        runs.append(_make_run_record(run_id="anchor_on", role="anchor_on", x_vec=[1] * k, toggles=t_list, exp_flag_name=exp_flag_name))
        for i, name in enumerate(t_list):
            xv = [1] * k
            xv[i] = -1
            runs.append(_make_run_record(run_id=f"loo_drop_{name}", role="loo", x_vec=xv, toggles=t_list, exp_flag_name=exp_flag_name))
    elif resolved_design == "pb":
        pb_n, mat = _plackett_burman_matrix(k)
        resolution = f"Resolution III (Plackett-Burman N={pb_n} + anchors)"
        runs.append(_make_run_record(run_id="anchor_off", role="anchor_off", x_vec=[-1] * k, toggles=t_list, exp_flag_name=exp_flag_name))
        runs.append(_make_run_record(run_id="anchor_on", role="anchor_on", x_vec=[1] * k, toggles=t_list, exp_flag_name=exp_flag_name))
        for idx, row in enumerate(mat, start=1):
            runs.append(_make_run_record(run_id=f"pb_{idx:02d}", role="design", x_vec=row, toggles=t_list, exp_flag_name=exp_flag_name))
    elif resolved_design == "pb-foldover":
        pb_n, mat = _plackett_burman_matrix(k)
        resolution = f"Resolution IV (Folded Plackett-Burman 2x{pb_n}={2 * pb_n} + anchors; main effects de-aliased from 2FI)"
        runs.append(_make_run_record(run_id="anchor_off", role="anchor_off", x_vec=[-1] * k, toggles=t_list, exp_flag_name=exp_flag_name))
        runs.append(_make_run_record(run_id="anchor_on", role="anchor_on", x_vec=[1] * k, toggles=t_list, exp_flag_name=exp_flag_name))
        for idx, row in enumerate(mat, start=1):
            runs.append(_make_run_record(run_id=f"pb_{idx:02d}", role="design", x_vec=row, toggles=t_list, exp_flag_name=exp_flag_name))
        for idx, row in enumerate(mat, start=1):
            folded = [-v for v in row]
            runs.append(_make_run_record(run_id=f"fold_{idx:02d}", role="foldover", x_vec=folded, toggles=t_list, exp_flag_name=exp_flag_name))
    else:
        # Full 2^k factorial
        if k > 4:
            raise ValueError(f"Full 2^k factorial supports k <= 4 toggles (got {k}); use pb or pb-foldover for k > 4.")
        resolution = f"Full Factorial 2^{k} ({1 << k} runs; exact main effects + all pairwise 2FI)"
        for idx, bits in enumerate(itertools.product((-1, 1), repeat=k)):
            xv = list(bits)
            if all(v == -1 for v in xv):
                rid, role = "anchor_off", "anchor_off"
            elif all(v == 1 for v in xv):
                rid, role = "anchor_on", "anchor_on"
            else:
                rid, role = f"fact_{idx:02d}", "design"
            runs.append(_make_run_record(run_id=rid, role=role, x_vec=xv, toggles=t_list, exp_flag_name=exp_flag_name))

    plan: dict[str, Any] = {
        "schema": ABLATE_PLAN_SCHEMA,
        "ok": True,
        "toggles": t_list,
        "k": k,
        "requested_design": des,
        "design": resolved_design,
        "pb_n": pb_n,
        "resolution": resolution,
        "direction": dir_norm,
        "replicates": int(replicates),
        "exp_flag_name": exp_flag_name,
        "run_count": len(runs),
        "total_executions": len(runs) * int(replicates),
        "runs": runs,
        "exit_code": 0,
    }
    plan["summary_text"] = format_ablate_plan_summary(plan)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    return plan


def format_ablate_plan_summary(plan: Mapping[str, Any]) -> str:
    lines = [
        f"=== CUDA X-Ray ABLATE PLAN ({plan['design']}) ===",
        f"Toggles ({plan['k']}): {', '.join(plan['toggles'])}",
        f"Design: {plan['resolution']} | Runs: {plan['run_count']} (x{plan['replicates']} rep = {plan['total_executions']} execs) | Direction: {plan['direction']}",
    ]
    for r in plan.get("runs") or []:
        flags = r["exp_flags"] or "<none (All-OFF)>"
        lines.append(f"  {r['run_id']:18s} [{r['role']:10s}]  {flags}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. `cuda-xray ablate run`: Execute schedule via command template
# ---------------------------------------------------------------------------

def _extract_metric_and_paired_from_stdout(
    stdout: str,
    metric_key: str | None = None,
) -> tuple[float, dict[str, float]]:
    """Parse primary scalar metric AND optional paired metrics (`ms_per_round`, `tau`, `tok_s`, `wall_agg`)."""
    lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Command produced empty stdout; expected JSON object or numeric metric.")
    candidate_keys = [metric_key] if metric_key else []
    candidate_keys.extend(
        ["metric", "ms_per_round", "median_us", "latency_us", "us_per_round", "ms", "tok_s", "wall_agg", "value", "y"]
    )

    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if obj.get("ok") is False:
                    raise RuntimeError(f"Command reported ok=false: {obj.get('error') or obj}")
                paired: dict[str, float] = {}
                for pk in PAIRED_METRIC_KEYS:
                    if pk in obj and obj[pk] is not None and not isinstance(obj[pk], bool):
                        try:
                            pv = float(obj[pk])
                            if math.isfinite(pv):
                                paired[pk] = pv
                        except (TypeError, ValueError):
                            pass
                for key in candidate_keys:
                    if key and key in obj and obj[key] is not None and not isinstance(obj[key], bool):
                        val = float(obj[key])
                        if math.isfinite(val):
                            return val, paired
                raise ValueError(f"JSON output missing metric key {metric_key or '(metric/median_us/ms_per_round/tok_s/value)'}: {obj}")

    # Fallback: parse bare float on last line
    last = lines[-1]
    try:
        val = float(last)
        if math.isfinite(val):
            return val, {}
    except ValueError:
        pass
    m = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", last)
    if m:
        val = float(m.group(0))
        if math.isfinite(val):
            return val, {}
    raise ValueError(f"Could not parse numeric metric from stdout: {last!r}")


def _extract_metric_from_stdout(stdout: str, metric_key: str | None = None) -> float:
    """Parse a scalar metric from command stdout (JSON object line or trailing numeric token)."""
    val, _ = _extract_metric_and_paired_from_stdout(stdout, metric_key=metric_key)
    return val


def _default_url_ready(url: str, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            code = getattr(resp, "status", 200)
            return 200 <= int(code) < 300
    except (OSError, urllib.error.URLError, ValueError):
        return False


def _wait_for_warm_server(
    proc: Any,
    *,
    ready_url: str | None,
    ready_regex: str | None,
    timeout_s: float,
    url_check_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Wait until persistent warm server passes URL healthcheck or emits ready regex."""
    t0 = time.perf_counter()
    deadline = t0 + max(0.1, float(timeout_s))
    url_checker = url_check_fn or _default_url_ready

    if ready_regex:
        rx = re.compile(str(ready_regex))
        line_q: queue.Queue[str | None] = queue.Queue()

        def _reader() -> None:
            stream = getattr(proc, "stdout", None)
            if stream is None:
                line_q.put(None)
                return
            try:
                for ln in stream:
                    line_q.put(str(ln))
            except Exception:
                pass
            finally:
                line_q.put(None)

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        tail_lines: list[str] = []
        while time.perf_counter() < deadline:
            rem = max(0.02, min(0.2, deadline - time.perf_counter()))
            try:
                ln = line_q.get(timeout=rem)
            except queue.Empty:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Warm server exited prematurely (rc={proc.poll()}) before matching --server-ready-regex "
                        f"{ready_regex!r}. Tail: {' | '.join(tail_lines[-5:])}"
                    )
                continue
            if ln is None:
                rc = proc.poll()
                raise RuntimeError(
                    f"Warm server stdout closed (rc={rc}) before matching --server-ready-regex {ready_regex!r}. "
                    f"Tail: {' | '.join(tail_lines[-5:])}"
                )
            tail_lines.append(ln.strip())
            if rx.search(ln):
                return {"ready": True, "method": "regex", "matched_line": ln.strip(), "startup_s": round(time.perf_counter() - t0, 3)}
        raise TimeoutError(
            f"Warm server did not match --server-ready-regex {ready_regex!r} within {timeout_s:.1f}s. "
            f"Tail: {' | '.join(tail_lines[-5:])}"
        )

    if ready_url:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Warm server exited prematurely (rc={proc.poll()}) before {ready_url} became ready.")
            if url_checker(ready_url):
                return {"ready": True, "method": "url", "url": ready_url, "startup_s": round(time.perf_counter() - t0, 3)}
            time.sleep(min(0.1, max(0.01, deadline - time.perf_counter())))
        raise TimeoutError(f"Warm server URL {ready_url!r} did not become ready within {timeout_s:.1f}s.")

    # No explicit readiness hook: verify process stays alive briefly
    if proc.poll() is not None:
        raise RuntimeError(f"Warm server exited immediately (rc={proc.poll()}).")
    return {"ready": True, "method": "immediate", "startup_s": round(time.perf_counter() - t0, 3)}


def _teardown_warm_server(proc: Any) -> dict[str, Any]:
    """Reliably terminate the warm server process (called in `finally:` even on error)."""
    info: dict[str, Any] = {"terminated": False, "killed": False, "returncode": None}
    if proc is None:
        return info
    try:
        rc = proc.poll()
        if rc is None:
            proc.terminate()
            info["terminated"] = True
            try:
                rc = proc.wait(timeout=5.0)
            except Exception:
                proc.kill()
                info["killed"] = True
                try:
                    rc = proc.wait(timeout=3.0)
                except Exception:
                    rc = proc.poll()
        info["returncode"] = rc
    finally:
        for st_name in ("stdout", "stderr", "stdin"):
            st = getattr(proc, st_name, None)
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass
    return info


def _render_ablation_argv(
    template: str,
    *,
    exp_flags: str,
    exp_csv: str,
    run_id: str,
    replicate: int,
) -> list[str]:
    """Token-aware command template expansion preserving empty `{exp_csv}`/`{toggles}` values for 0-toggle arms.

    When an arm has 0 active toggles (e.g. `anchor_off`), `--exp-csv {exp_csv}` expands to
    `['--exp-csv', '']` instead of dropping the empty value during `shlex.split`. Only a
    standalone `{exp_flags}` token is split via `shlex.split` (expanding to zero tokens when
    empty or `['--exp', 'a,b']` when non-empty); compound/quoted tokens containing `{exp_flags}`
    (such as `bash -c "./run.sh {exp_flags}"`) stay a single formatted argv element.
    """
    raw_tokens = shlex.split(template)
    fmt_kwargs = {
        "exp_flags": exp_flags,
        "exp_csv": exp_csv,
        "toggles": exp_csv,
        "run_id": run_id,
        "replicate": replicate,
    }
    argv: list[str] = []
    for tok in raw_tokens:
        if tok == "{exp_flags}":
            if exp_flags:
                argv.extend(shlex.split(exp_flags))
            continue
        argv.append(tok.format(**fmt_kwargs))
    return argv


def _normalize_assert_active(raw: Sequence[str] | str | None) -> list[str]:
    if not raw:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        tok = str(item or "").strip()
        if not tok or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


def _extract_kernel_counts_from_trace_obj(obj: Mapping[str, Any]) -> dict[str, int]:
    """Extract {kernel_name: call_count} from a profile/next/summary JSON dict."""
    counts: dict[str, int] = {}
    raw_kc = obj.get("kernel_counts")
    if isinstance(raw_kc, Mapping):
        for k, v in raw_kc.items():
            try:
                counts[str(k)] = counts.get(str(k), 0) + int(v)
            except (TypeError, ValueError):
                continue
    for list_key in ("kernels", "top_kernels", "roi_ranked_kernels"):
        arr = obj.get(list_key)
        if not isinstance(arr, list):
            continue
        for item in arr:
            if not isinstance(item, Mapping):
                continue
            calls = item.get("calls")
            if calls is None:
                calls = item.get("instances")
            if calls is None:
                calls = item.get("count")
            try:
                n_calls = int(calls or 0)
            except (TypeError, ValueError):
                n_calls = 0
            # Build combined searchable key preserving all name forms
            names = [
                str(item.get(nk) or "").strip()
                for nk in ("kernel", "mangled_name", "demangled_name", "short_name", "base_name", "display_label")
                if item.get(nk)
            ]
            if names:
                joined = " | ".join(dict.fromkeys(names))
                counts[joined] = max(counts.get(joined, 0), n_calls)
    return counts


def _extract_kernel_counts_from_summary_text(text: str, needles: Sequence[str]) -> dict[str, int]:
    """Parse plain-text nsys stats / summary output for call counts matching each needle."""
    counts: dict[str, int] = {n: 0 for n in needles}
    for line in text.splitlines():
        low = line.lower()
        for needle in needles:
            if needle.lower() not in low:
                continue
            # Common nsys stats row format: "<time%>  <total_ns>  <instances>  <avg> ... <name>"
            # or JSON-ish / key=val formats like "calls=123" or "instances: 123"
            m_kv = re.search(r"\b(?:calls|instances|count)\s*[:=]\s*(\d+)\b", line, re.IGNORECASE)
            if m_kv:
                counts[needle] += int(m_kv.group(1))
                continue
            toks = line.strip().split()
            parsed_int: int | None = None
            if len(toks) >= 4:
                # Try 3rd numeric token (instances column in nsys cuda_gpu_kern_sum)
                cand_tok = toks[2].replace(",", "")
                if cand_tok.isdigit():
                    parsed_int = int(cand_tok)
            if parsed_int is None and toks and toks[0].replace(",", "").isdigit():
                parsed_int = int(toks[0].replace(",", ""))
            counts[needle] += parsed_int if parsed_int is not None else 1
    return counts


def check_assert_active_kernels(
    assert_active: Sequence[str] | str | None,
    *,
    nsys_sqlite: str | Path | None = None,
    nsys_csv: str | Path | None = None,
    nsys_summary: str | Path | None = None,
    kernel_counts: Mapping[str, int] | None = None,
    decode_only: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Verify every asserted kernel substring had >0 captured calls in the ablation window.

    Supports nsys `.sqlite`, `.csv`, summary `.json` or plain-text `nsys stats` output,
    or a pre-extracted `kernel_counts` mapping. Returns `(ok, report_dict)`.
    """
    needles = _normalize_assert_active(assert_active)
    if not needles:
        return True, {"checked": False, "asserted": [], "counts": {}, "missing": [], "sources": []}

    sources: list[str] = []
    combined_counts: dict[str, int] = {}
    text_counts: dict[str, int] | None = None
    errors: list[str] = []

    if kernel_counts:
        sources.append("kernel_counts")
        for k, v in kernel_counts.items():
            try:
                combined_counts[str(k)] = combined_counts.get(str(k), 0) + int(v)
            except (TypeError, ValueError):
                continue

    for label, raw_path in (("nsys_sqlite", nsys_sqlite), ("nsys_csv", nsys_csv)):
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_file():
            errors.append(f"{label} file not found: {p}")
            continue
        sources.append(str(p))
        try:
            from .agent_workflow import _load_trace_summary

            tr = _load_trace_summary(p, decode_only=decode_only)
            for item in tr.get("kernels") or []:
                calls = int(item.get("calls") or 0)
                names = [
                    str(item.get(nk) or "").strip()
                    for nk in ("kernel", "mangled_name", "demangled_name", "short_name", "base_name", "display_label")
                    if item.get(nk)
                ]
                if names:
                    key = " | ".join(dict.fromkeys(names))
                    combined_counts[key] = combined_counts.get(key, 0) + calls
        except Exception as exc:
            # Fallback for simplified CSV files containing Name/Kernel and Instances/Calls columns
            if label == "nsys_csv":
                try:
                    with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                        reader = csv.DictReader(fh)
                        for row in reader:
                            low_row = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None}
                            kname = (
                                low_row.get("name")
                                or low_row.get("kernel name")
                                or low_row.get("kernel")
                                or ""
                            )
                            c_raw = (
                                low_row.get("instances")
                                or low_row.get("calls")
                                or low_row.get("count")
                                or "0"
                            ).replace(",", "")
                            if kname:
                                try:
                                    n_c = int(float(c_raw))
                                except ValueError:
                                    n_c = 0
                                combined_counts[kname] = combined_counts.get(kname, 0) + n_c
                except Exception as csv_exc:
                    errors.append(f"Failed to parse {label} {p}: {csv_exc}")
            else:
                errors.append(f"Failed to parse {label} {p}: {exc}")

    if nsys_summary:
        sp = Path(nsys_summary)
        if not sp.is_file():
            errors.append(f"nsys_summary file not found: {sp}")
        else:
            sources.append(str(sp))
            raw_txt = sp.read_text(encoding="utf-8", errors="replace")
            if sp.suffix.lower() == ".json":
                try:
                    sobj = json.loads(raw_txt)
                    if isinstance(sobj, Mapping):
                        extracted = _extract_kernel_counts_from_trace_obj(sobj)
                        for k, v in extracted.items():
                            combined_counts[k] = combined_counts.get(k, 0) + int(v)
                    else:
                        errors.append(f"nsys_summary JSON must be an object: {sp}")
                except ValueError as exc:
                    errors.append(f"Invalid JSON in nsys_summary {sp}: {exc}")
            else:
                text_counts = _extract_kernel_counts_from_summary_text(raw_txt, needles)

    if not sources:
        return False, {
            "checked": True,
            "ok": False,
            "verdict": "NOT_ACTIVE",
            "reason": "NO_TRACE_SOURCE",
            "asserted": needles,
            "counts": {n: 0 for n in needles},
            "missing": list(needles),
            "sources": [],
            "errors": errors or ["Provide --nsys-sqlite, --nsys-csv, or --nsys-summary when using --assert-active."],
        }

    counts_out: dict[str, int] = {}
    for needle in needles:
        nl = needle.lower()
        total = 0
        for kname, n_calls in combined_counts.items():
            if nl in kname.lower():
                total += int(n_calls)
        if text_counts is not None:
            total += int(text_counts.get(needle, 0))
        counts_out[needle] = total

    missing = [n for n in needles if counts_out.get(n, 0) <= 0]
    ok = (len(missing) == 0) and (len(errors) == 0)
    return ok, {
        "checked": True,
        "ok": ok,
        "verdict": "ACTIVE" if ok else "NOT_ACTIVE",
        "asserted": needles,
        "counts": counts_out,
        "missing": missing,
        "sources": sources,
        "errors": errors,
        "decode_only": bool(decode_only),
    }


def run_ablation(
    *,
    plan: Mapping[str, Any] | str | Path,
    cmd_template: str | None = None,
    probe_cmd: str | None = None,
    server_cmd: str | None = None,
    server_ready_url: str | None = None,
    server_ready_regex: str | None = None,
    server_startup_timeout_s: float = 120.0,
    replicates: int | None = None,
    metric_key: str | None = None,
    timeout_s: float = 120.0,
    out_path: str | Path | None = None,
    assert_active: Sequence[str] | str | None = None,
    nsys_sqlite: str | Path | None = None,
    nsys_csv: str | Path | None = None,
    nsys_summary: str | Path | None = None,
    decode_only: bool = False,
    parity_mode: str = DEFAULT_PARITY_MODE,
    max_kl: float = DEFAULT_MAX_KL,
    run_fn: Callable[..., Any] | None = None,
    popen_fn: Callable[..., Any] | None = None,
    url_check_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Execute an ablation schedule on a warm server via `--cmd-template` / `--probe-cmd` (with optional managed `--server-cmd`)."""
    if isinstance(plan, (str, Path)):
        p = Path(plan)
        if not p.is_file():
            raise FileNotFoundError(f"Ablation plan file not found: {p}")
        plan_obj = json.loads(p.read_text(encoding="utf-8"))
    else:
        plan_obj = dict(plan)

    if not isinstance(plan_obj, dict) or not isinstance(plan_obj.get("runs"), list):
        raise ValueError("Invalid ablation plan JSON: missing 'runs' list.")
    eff_cmd_template = str(probe_cmd if (probe_cmd is not None and str(probe_cmd).strip()) else (cmd_template or "")).strip()
    if not eff_cmd_template:
        raise ValueError("Provide --cmd-template or --probe-cmd with a non-empty command template.")

    reps = int(replicates if replicates is not None else (plan_obj.get("replicates") or 1))
    if reps <= 0:
        raise ValueError(f"replicates must be positive, got {reps}")

    runner = run_fn or subprocess.run
    spawner = popen_fn or subprocess.Popen
    t0 = time.perf_counter()
    recorded_runs: list[dict[str, Any]] = []
    errors: list[str] = []
    server_proc: Any = None
    server_meta: dict[str, Any] | None = None

    try:
        if server_cmd and str(server_cmd).strip():
            srv_argv = shlex.split(str(server_cmd).strip())
            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
            }
            if os.name == "posix" and popen_fn is None:
                popen_kwargs["start_new_session"] = True
            server_proc = spawner(srv_argv, **popen_kwargs)
            ready_info = _wait_for_warm_server(
                server_proc,
                ready_url=server_ready_url,
                ready_regex=server_ready_regex,
                timeout_s=float(server_startup_timeout_s),
                url_check_fn=url_check_fn,
            )
            server_meta = {
                "managed": True,
                "server_cmd": str(server_cmd).strip(),
                "ready": ready_info,
            }

        for r in plan_obj["runs"]:
            run_id = str(r["run_id"])
            exp_flags = str(r.get("exp_flags") or "")
            exp_csv = str(r.get("exp_csv") or "")
            samples: list[float] = []
            paired_samples: dict[str, list[float]] = {pk: [] for pk in PAIRED_METRIC_KEYS}
            run_kernel_counts: dict[str, int] = {}
            run_errs: list[str] = []

            for rep_idx in range(1, reps + 1):
                argv = _render_ablation_argv(
                    eff_cmd_template,
                    exp_flags=exp_flags,
                    exp_csv=exp_csv,
                    run_id=run_id,
                    replicate=rep_idx,
                )
                proc = runner(argv, capture_output=True, text=True, timeout=float(timeout_s), check=False)
                rc = proc.returncode if hasattr(proc, "returncode") else int(proc[0])
                stdout = proc.stdout if hasattr(proc, "stdout") else str(proc[1])
                stderr = proc.stderr if hasattr(proc, "stderr") else str(proc[2])
                if rc != 0:
                    msg = f"{run_id} (rep {rep_idx}) exited with rc={rc}: {stderr.strip()[:240]}"
                    run_errs.append(msg)
                    errors.append(msg)
                    continue
                try:
                    val, paired = _extract_metric_and_paired_from_stdout(stdout, metric_key=metric_key)
                    samples.append(val)
                    for pk, pv in paired.items():
                        paired_samples[pk].append(pv)
                except (ValueError, RuntimeError) as exc:
                    msg = f"{run_id} (rep {rep_idx}) parse error: {exc}"
                    run_errs.append(msg)
                    errors.append(msg)
                # Optional kernel_counts embedded in JSON probe stdout
                if "{" in stdout:
                    try:
                        j_obj = json.loads(stdout.strip())
                        if isinstance(j_obj, Mapping) and isinstance(j_obj.get("kernel_counts"), Mapping):
                            for kn, kc in j_obj["kernel_counts"].items():
                                run_kernel_counts[str(kn)] = run_kernel_counts.get(str(kn), 0) + int(kc)
                    except (ValueError, TypeError):
                        pass

            rec = dict(r)
            rec["samples"] = samples
            rec["metric"] = round(statistics.mean(samples), 9) if samples else None
            rec["median"] = round(statistics.median(samples), 9) if samples else None
            rec["std"] = round(statistics.stdev(samples), 9) if len(samples) >= 2 else 0.0
            non_empty_paired = {pk: vals for pk, vals in paired_samples.items() if vals}
            if non_empty_paired:
                rec["paired_samples"] = non_empty_paired
                rec["paired_metrics"] = {
                    pk: round(statistics.mean(vals), 9)
                    for pk, vals in non_empty_paired.items()
                }
            if run_kernel_counts:
                rec["kernel_counts"] = run_kernel_counts
            rec["errors"] = run_errs
            recorded_runs.append(rec)
    finally:
        if server_proc is not None:
            td_info = _teardown_warm_server(server_proc)
            if server_meta is not None:
                server_meta["teardown"] = td_info

    assert_needles = _normalize_assert_active(assert_active)
    assert_report: dict[str, Any] | None = None
    if assert_needles:
        # Also allow stdout JSON to provide trace paths or kernel_counts if flags not passed
        eff_sqlite = nsys_sqlite
        eff_csv = nsys_csv
        eff_summary = nsys_summary
        agg_counts: dict[str, int] = {}
        for rec in recorded_runs:
            for k, v in (rec.get("kernel_counts") or {}).items():
                agg_counts[str(k)] = agg_counts.get(str(k), 0) + int(v)
        active_ok, assert_report = check_assert_active_kernels(
            assert_needles,
            nsys_sqlite=eff_sqlite,
            nsys_csv=eff_csv,
            nsys_summary=eff_summary,
            kernel_counts=agg_counts or None,
            decode_only=decode_only,
        )
        if not active_ok:
            if assert_report.get("missing"):
                errors.append(
                    f"NOT_ACTIVE: asserted kernel(s) had 0 captured calls: {', '.join(assert_report['missing'])}"
                )
            for ae in assert_report.get("errors") or []:
                errors.append(ae)

    ok = len(errors) == 0 and all(r["metric"] is not None for r in recorded_runs)
    verdict: str | None = None
    if assert_report is not None and not assert_report.get("ok"):
        verdict = "NOT_ACTIVE"
    elif assert_report is not None and ok:
        verdict = "ACTIVE"
    eff_run_parity_mode = normalize_parity_mode(parity_mode, allow_legacy_tolerance=True)
    eff_run_max_kl = 0.0 if eff_run_parity_mode == "bit_exact" else float(max_kl)
    result: dict[str, Any] = {
        "schema": ABLATE_RESULTS_SCHEMA,
        "ok": ok,
        **({"verdict": verdict} if verdict is not None else {}),
        "parity_mode": eff_run_parity_mode,
        "max_kl": eff_run_max_kl,
        "toggles": list(plan_obj["toggles"]),
        "k": int(plan_obj["k"]),
        "design": str(plan_obj["design"]),
        "pb_n": plan_obj.get("pb_n"),
        "direction": str(plan_obj.get("direction") or "lower"),
        "replicates": reps,
        "cmd_template": eff_cmd_template,
        "metric_key": metric_key,
        **({"warm_server": server_meta} if server_meta is not None else {}),
        **({"assert_active": assert_report} if assert_report is not None else {}),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "runs": recorded_runs,
        "errors": errors,
        "exit_code": 0 if ok else 2,
    }
    status_label = verdict if verdict == "NOT_ACTIVE" else ("OK" if ok else "ERRORS")
    result["summary_text"] = (
        f"=== CUDA X-Ray ABLATE RUN ({result['design']}) ===\n"
        f"Completed {sum(1 for r in recorded_runs if r['metric'] is not None)}/{len(recorded_runs)} runs "
        f"(x{reps} rep) in {result['elapsed_s']:.2f}s | Status: {status_label}"
    )

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# 3. `cuda-xray ablate analyze`: Pure-Python OLS + 2-Stage Interaction Math
# ---------------------------------------------------------------------------

def _solve_linear_system(a_mat: Sequence[Sequence[float]], b_vec: Sequence[float]) -> tuple[list[float] | None, bool]:
    """Solve `A x = b` via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b_vec)
    if n == 0:
        return [], True
    aug = [list(map(float, row)) + [float(b_vec[i])] for i, row in enumerate(a_mat)]
    max_entry = max((abs(aug[r][c]) for r in range(n) for c in range(n)), default=0.0)
    tol = max(1e-12, 1e-10 * max_entry)

    for col in range(n):
        piv_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        piv_val = abs(aug[piv_row][col])
        if piv_val < tol:
            return None, False
        if piv_row != col:
            aug[col], aug[piv_row] = aug[piv_row], aug[col]
        pivot = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = aug[r][n] - sum(aug[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / aug[r][r]
    return x, True


def _invert_matrix(a_mat: Sequence[Sequence[float]]) -> list[list[float]] | None:
    """Invert a small square matrix via Gauss-Jordan elimination (for OLS SEs)."""
    n = len(a_mat)
    if n == 0:
        return []
    aug = [
        list(map(float, a_mat[r])) + [1.0 if r == c else 0.0 for c in range(n)]
        for r in range(n)
    ]
    max_entry = max((abs(aug[r][c]) for r in range(n) for c in range(n)), default=0.0)
    tol = max(1e-12, 1e-10 * max_entry)

    for col in range(n):
        piv_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv_row][col]) < tol:
            return None
        if piv_row != col:
            aug[col], aug[piv_row] = aug[piv_row], aug[col]
        pivot = aug[col][col]
        for c in range(2 * n):
            aug[col][c] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for c in range(2 * n):
                aug[r][c] -= factor * aug[col][c]
    return [row[n:] for row in aug]


def _fit_ols(x_rows: Sequence[Sequence[float]], y_vals: Sequence[float]) -> dict[str, Any]:
    """Fit ordinary least squares `y = X beta` with full rank check and optional SEs."""
    n = len(y_vals)
    if n == 0:
        return {"ok": False, "error": "Empty observations."}
    p = len(x_rows[0])
    if n < p:
        return {"ok": False, "error": f"Underdetermined OLS: n={n} < p={p}."}

    # Normal equations: (X^T X) beta = X^T y
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(x_rows, y_vals):
        yf = float(y)
        for i in range(p):
            ri = float(row[i])
            xty[i] += ri * yf
            for j in range(i, p):
                xtx[i][j] += ri * float(row[j])
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]

    beta, full_rank = _solve_linear_system(xtx, xty)
    if not full_rank or beta is None:
        return {"ok": False, "error": "Rank-deficient design matrix."}

    preds = [sum(float(row[j]) * beta[j] for j in range(p)) for row in x_rows]
    resids = [float(y) - yh for y, yh in zip(y_vals, preds)]
    sse = sum(e * e for e in resids)
    rmse = math.sqrt(sse / n)
    max_abs_resid = max((abs(e) for e in resids), default=0.0)
    df = n - p

    se_list: list[float | None] = [None] * p
    t_list: list[float | None] = [None] * p
    if df > 0:
        inv = _invert_matrix(xtx)
        if inv is not None:
            s2 = sse / df
            for j in range(p):
                var_j = s2 * inv[j][j]
                if var_j >= 0.0:
                    se = math.sqrt(var_j)
                    se_list[j] = se
                    if se > 1e-12:
                        t_list[j] = beta[j] / se
                    elif abs(beta[j]) > 1e-12:
                        t_list[j] = math.copysign(float("inf"), beta[j])
                    else:
                        t_list[j] = 0.0

    return {
        "ok": True,
        "beta": beta,
        "se": se_list,
        "t_stat": t_list,
        "preds": preds,
        "resids": resids,
        "sse": sse,
        "rmse": rmse,
        "max_abs_resid": max_abs_resid,
        "df": df,
    }


def _load_results_input(
    results: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Load ablation measurement results from a dict, JSON file, or CSV file."""
    if isinstance(results, Mapping):
        return dict(results)
    p = Path(results)
    if not p.is_file():
        raise FileNotFoundError(f"Ablation results file not found: {p}")

    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            if not fieldnames:
                raise ValueError(f"Empty CSV file: {p}")
            metric_col = None
            for cand in ("metric", "y", "median_us", "latency_us", "value", "ms", "tok_s"):
                if cand in fieldnames:
                    metric_col = cand
                    break
            if metric_col is None:
                raise ValueError(f"CSV {p} missing metric column (expected metric/y/median_us/value).")
            reserved = {"run_id", "role", "design", "direction", "samples", metric_col}
            toggles = [c for c in fieldnames if c not in reserved]
            if not toggles:
                raise ValueError(f"CSV {p} has no toggle columns.")
            runs: list[dict[str, Any]] = []
            design_hint = None
            direction_hint = None
            for idx, row in enumerate(reader, start=1):
                if row.get("design"):
                    design_hint = row["design"].strip()
                if row.get("direction"):
                    direction_hint = row["direction"].strip()
                xv: list[int] = []
                for t in toggles:
                    raw_v = float(str(row[t]).strip())
                    xv.append(1 if raw_v > 0 else -1)
                rid = (row.get("run_id") or f"run_{idx:02d}").strip()
                role = (row.get("role") or "").strip()
                if not role:
                    if all(v == -1 for v in xv):
                        role = "anchor_off"
                    elif all(v == 1 for v in xv):
                        role = "anchor_on"
                    else:
                        role = "design"
                y_val = float(str(row[metric_col]).strip())
                runs.append({
                    "run_id": rid,
                    "role": role,
                    "x": xv,
                    "z": [1 if v > 0 else 0 for v in xv],
                    "toggles_on": [t for t, v in zip(toggles, xv) if v > 0],
                    "metric": y_val,
                    "samples": [y_val],
                })
            return {
                "schema": ABLATE_RESULTS_SCHEMA,
                "toggles": toggles,
                "k": len(toggles),
                "design": design_hint or "auto",
                "direction": direction_hint or "lower",
                "runs": runs,
            }

    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Ablation results JSON must be a JSON object: {p}")
    return obj


def _infer_design_from_runs(runs: Sequence[Mapping[str, Any]], k: int) -> str:
    roles = {str(r.get("role") or "") for r in runs}
    if "foldover" in roles:
        return "pb-foldover"
    if "loo" in roles:
        return "loo"
    if len(runs) == (1 << k) and k <= 4:
        return "factorial"
    if len(runs) == k + 2:
        return "loo"
    return "pb"


def _pooled_pure_error_var(runs: Sequence[Mapping[str, Any]]) -> tuple[float | None, int]:
    """Compute pooled pure-error variance across runs that have >=2 replicate samples."""
    ss = 0.0
    df = 0
    for r in runs:
        samps = r.get("samples")
        if isinstance(samps, list) and len(samps) >= 2:
            vals = [float(v) for v in samps]
            mu = statistics.mean(vals)
            ss += sum((v - mu) ** 2 for v in vals)
            df += len(vals) - 1
    if df <= 0:
        return None, 0
    return ss / df, df


def _classify_interaction_sign(beta_ij: float, direction: str) -> str:
    if abs(beta_ij) <= 1e-9:
        return "neutral"
    if direction == "lower":
        return "synergy" if beta_ij < 0.0 else "interference"
    return "synergy" if beta_ij > 0.0 else "interference"


def _is_beneficial(effect: float, direction: str) -> bool:
    return (effect < 0.0) if direction == "lower" else (effect > 0.0)


def format_ablate_analysis_summary(res: Mapping[str, Any]) -> str:
    if not res.get("ok") and res.get("verdict") not in ("NOT_ACTIVE", "CONTROL_VARIANCE_DETECTED", "SALVAGE_CANDIDATE"):
        return f"=== CUDA X-Ray ABLATE ANALYZE Error ===\n{res.get('error')}\n"
    gap = res["additivity"]
    rec = res["recommendation"]
    lines = [
        f"=== CUDA X-Ray ABLATE ANALYZE ({res['design']} | {res['classification']}) ===",
        (
            f"Anchors: All-OFF={gap['y_0']} -> All-ON={gap['y_all']} "
            f"(observed delta={gap['observed_delta']:+.6g}, sum(E_i)={gap['sum_main_effects']:+.6g})"
        ),
        (
            f"Additivity Gap: Delta_int={gap['delta_int']:+.6g} "
            f"(rel={gap['relative_gap_pct']:.2f}%, effective_gap={gap['effective_gap_pct']:.2f}%, "
            f"threshold={gap['threshold_pct']:.2f}%)"
        ),
        "Main Effects (E_i = OFF -> ON change):",
    ]
    for me in res.get("main_effects") or []:
        t_str = f", t={me['t_stat']:.2f}" if isinstance(me.get("t_stat"), (int, float)) and math.isfinite(me["t_stat"]) else ""
        tag = "HELP" if me["beneficial"] else "HURT"
        lines.append(f"  {me['toggle']:20s}: E={me['main_effect']:+.6g} (beta={me['beta_i']:+.6g}{t_str}) [{tag}]")
    pairs = res.get("pairwise_interactions") or []
    if pairs:
        lines.append("Pairwise 2-Factor Interactions (beta_ij):")
        for pw in pairs[:6]:
            lines.append(
                f"  {pw['pair'][0]} x {pw['pair'][1]}: beta_ij={pw['beta_ij']:+.6g} "
                f"(binary_delta={pw['binary_beta_ij']:+.6g}) [{pw['kind']}]"
            )
    lines.append(f"Recommended Winning Mask: {rec['exp_flags'] or '<All-OFF>'} (predicted={rec['predicted_metric']})")
    pm = res.get("paired_metrics")
    if isinstance(pm, Mapping) and pm.get("analyses"):
        pm_parts: list[str] = []
        for mk, mrec in pm["analyses"].items():
            if isinstance(mrec, Mapping) and mrec.get("additivity"):
                add = mrec["additivity"]
                pm_parts.append(f"{mk}: {add['y_0']:.4g}->{add['y_all']:.4g} ({add['observed_delta']:+.4g})")
        if pm_parts:
            lines.append("Paired Metrics: " + " | ".join(pm_parts))
    for w in res.get("warnings") or []:
        if isinstance(w, Mapping):
            lines.append(f"[WARN] {w.get('code')}: {w.get('message')}")
    aa = res.get("assert_active")
    if isinstance(aa, Mapping) and aa.get("checked"):
        if aa.get("ok"):
            cnt_s = ", ".join(f"{k}={v}" for k, v in (aa.get("counts") or {}).items())
            lines.append(f"[ACTIVE] assert-active verified: {cnt_s}")
        else:
            miss_s = ", ".join(aa.get("missing") or [])
            lines.append(f"[NOT_ACTIVE] assert-active FAILED (0 captured calls): {miss_s}")
    if res.get("stage2_needed") and res.get("stage2_recommended_command"):
        lines.append(f"[!] Stage-2 Escalation Required: {res['stage2_recommended_command']}")
    return "\n".join(lines)


def _analyze_paired_metrics(
    *,
    raw_runs: Sequence[Mapping[str, Any]],
    toggles: Sequence[str],
    design: str,
    gap_threshold_pct: float,
    ptx_path: str | Path | None = None,
    ptx_text: str | None = None,
    tau_cv_warn_pct: float = 2.5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Analyze paired `{ms_per_round, tau, tok_s, wall_agg}` metrics independently and detect tau non-determinism."""
    # Group tau samples by arm bitmask to detect CV(tau) > 2.5% across repeated slots of the same arm
    tau_by_arm: dict[str, list[float]] = {}
    available_keys: list[str] = []

    for pk in PAIRED_METRIC_KEYS:
        present_all = True
        for r in raw_runs:
            pm = r.get("paired_metrics") if isinstance(r.get("paired_metrics"), Mapping) else {}
            ps = r.get("paired_samples") if isinstance(r.get("paired_samples"), Mapping) else {}
            val = pm.get(pk) if pk in pm else r.get(pk)
            if val is None and isinstance(ps.get(pk), list) and ps[pk]:
                val = statistics.mean([float(x) for x in ps[pk]])
            if val is None:
                present_all = False
                break
        if present_all:
            available_keys.append(pk)

    for idx, r in enumerate(raw_runs):
        arm_key = str(r.get("exp_csv") or ",".join(r.get("toggles_on") or []) or r.get("run_id") or f"arm_{idx}")
        ps = r.get("paired_samples") if isinstance(r.get("paired_samples"), Mapping) else {}
        pm = r.get("paired_metrics") if isinstance(r.get("paired_metrics"), Mapping) else {}
        if isinstance(ps.get("tau"), list) and ps["tau"]:
            tau_by_arm.setdefault(arm_key, []).extend(float(x) for x in ps["tau"] if math.isfinite(float(x)))
        elif "tau" in pm and pm["tau"] is not None:
            tau_by_arm.setdefault(arm_key, []).append(float(pm["tau"]))
        elif r.get("tau") is not None:
            tau_by_arm.setdefault(arm_key, []).append(float(r["tau"]))

    warnings: list[dict[str, Any]] = []
    noisy_arms: list[dict[str, Any]] = []
    for arm_key, tvals in tau_by_arm.items():
        if len(tvals) >= 2:
            mu = float(statistics.mean(tvals))
            sd = float(statistics.stdev(tvals))
            cv_pct = (sd / mu * 100.0) if mu > 0.0 else 0.0
            if cv_pct > float(tau_cv_warn_pct):
                noisy_arms.append({"arm": arm_key, "tau_cv_pct": round(cv_pct, 3), "tau_samples": [round(x, 6) for x in tvals]})

    eff_ptx = ptx_text
    if eff_ptx is None and ptx_path is not None:
        pp = Path(ptx_path)
        if pp.is_file():
            eff_ptx = pp.read_text(encoding="utf-8", errors="replace")
    atomic_add_detected = bool(eff_ptx and _RE_PTX_ATOMIC_GLOBAL_ADD.search(eff_ptx))

    if noisy_arms:
        desc = ", ".join(f"{a['arm'] or '<All-OFF>'} CV(tau)={a['tau_cv_pct']:.2f}%" for a in noisy_arms[:4])
        warnings.append({
            "code": "NON_DETERMINISTIC_TAU_WARNING",
            "severity": "WARNING",
            "message": (
                f"Non-deterministic `tau` variance detected across repeated slots of the same arm "
                f"({desc} > {tau_cv_warn_pct:.1f}%). Use independent hardware `ms_per_round` effects "
                "so greedy-flip `tau` noise is not mistaken for a hardware win or regression."
            ),
            "arms": noisy_arms,
        })
    if atomic_add_detected:
        warnings.append({
            "code": "NON_DETERMINISTIC_TAU_WARNING",
            "severity": "WARNING",
            "message": (
                "Detected `atom.global.add` / `red.global.add` in modified PTX: floating-point atomic "
                "reductions can cause 1-ULP greedy token flips (`tau` variance). Track hardware "
                "`ms_per_round` independently from `tau` and `tok_s`."
            ),
            "ptx_atomic_global_add": True,
        })

    analyses: dict[str, dict[str, Any]] = {}
    for pk in available_keys:
        sub_runs: list[dict[str, Any]] = []
        for r in raw_runs:
            pm = r.get("paired_metrics") if isinstance(r.get("paired_metrics"), Mapping) else {}
            ps = r.get("paired_samples") if isinstance(r.get("paired_samples"), Mapping) else {}
            samps = [float(x) for x in ps[pk]] if (isinstance(ps.get(pk), list) and ps[pk]) else None
            val = float(pm[pk]) if pk in pm else (float(r[pk]) if r.get(pk) is not None else float(statistics.mean(samps or [0.0])))
            sr = dict(r)
            sr["metric"] = val
            sr["samples"] = samps if samps else [val]
            # Strip nested paired fields so recursive call stays 1 level deep
            sr.pop("paired_metrics", None)
            sr.pop("paired_samples", None)
            for k_rm in PAIRED_METRIC_KEYS:
                sr.pop(k_rm, None)
            sub_runs.append(sr)
        try:
            sub_res = analyze_ablation(
                {
                    "toggles": list(toggles),
                    "design": design,
                    "direction": PAIRED_METRIC_DIRECTIONS.get(pk, "lower"),
                    "runs": sub_runs,
                },
                design=design,
                direction=PAIRED_METRIC_DIRECTIONS.get(pk, "lower"),
                gap_threshold_pct=gap_threshold_pct,
                _skip_paired=True,
            )
            analyses[pk] = {
                "direction": PAIRED_METRIC_DIRECTIONS.get(pk, "lower"),
                "classification": sub_res["classification"],
                "main_effects": sub_res["main_effects"],
                "additivity": sub_res["additivity"],
                "recommendation": sub_res["recommendation"],
            }
        except ValueError:
            continue

    paired_block = {
        "present": bool(available_keys or noisy_arms or atomic_add_detected),
        "metrics_detected": available_keys,
        "analyses": analyses,
        "tau_cv_by_arm": {
            arm: round((statistics.stdev(vals) / statistics.mean(vals) * 100.0), 3)
            if (len(vals) >= 2 and statistics.mean(vals) > 0.0)
            else 0.0
            for arm, vals in tau_by_arm.items()
            if vals
        },
        "atomic_global_add_detected": atomic_add_detected,
        "non_deterministic_tau": bool(warnings),
    }
    return paired_block, warnings


def analyze_ablation(
    results: Mapping[str, Any] | str | Path,
    *,
    design: str | None = None,
    direction: str | None = None,
    gap_threshold_pct: float = 1.5,
    ptx_path: str | Path | None = None,
    ptx_text: str | None = None,
    tau_cv_warn_pct: float = 2.5,
    parity_mode: str = DEFAULT_PARITY_MODE,
    max_kl: float = DEFAULT_MAX_KL,
    salvage_e2e_pct: float = DEFAULT_SALVAGE_E2E_PCT,
    control_samples: Sequence[float] | None = None,
    assert_active: Sequence[str] | str | None = None,
    nsys_sqlite: str | Path | None = None,
    nsys_csv: str | Path | None = None,
    nsys_summary: str | Path | None = None,
    decode_only: bool = False,
    donor_map: str | Path | None = None,
    out_path: str | Path | None = None,
    _skip_paired: bool = False,
) -> dict[str, Any]:
    """Analyze warm-server ablation measurements, test additivity, recover beta_ij, and emit Stage-2 plan."""
    data = _load_results_input(results)
    toggles = _parse_toggles(data.get("toggles") or [])
    k = len(toggles)
    raw_runs = data.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("Ablation results missing non-empty 'runs' list.")

    dir_norm = str(direction or data.get("direction") or "lower").strip().lower()
    if dir_norm not in VALID_DIRECTIONS:
        raise ValueError(f"Unsupported direction {dir_norm!r}. Expected 'lower' or 'higher'.")

    # Normalize each run's x vector and metric
    runs: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_runs):
        if r.get("metric") is None:
            raise ValueError(f"Run {r.get('run_id', idx)} is missing numeric 'metric'.")
        xv_raw = r.get("x")
        if xv_raw is None and r.get("z") is not None:
            xv_raw = [1 if int(v) > 0 else -1 for v in r["z"]]
        if xv_raw is None and isinstance(r.get("toggles_on"), list):
            on_set = set(r["toggles_on"])
            xv_raw = [1 if t in on_set else -1 for t in toggles]
        if xv_raw is None or len(xv_raw) != k:
            raise ValueError(f"Run {r.get('run_id', idx)} has invalid x vector length (expected {k}).")
        xv = [1 if float(v) > 0 else -1 for v in xv_raw]
        samps = r.get("samples")
        if isinstance(samps, list) and samps:
            samps_f = [float(v) for v in samps]
            y_val = float(r["metric"])
        else:
            y_val = float(r["metric"])
            samps_f = [y_val]
        runs.append({
            "run_id": str(r.get("run_id") or f"run_{idx + 1:02d}"),
            "role": str(r.get("role") or "design"),
            "x": xv,
            "toggles_on": [t for t, v in zip(toggles, xv) if v > 0],
            "metric": y_val,
            "samples": samps_f,
        })

    des = str(design or data.get("design") or "auto").strip().lower()
    if des == "auto":
        des = _infer_design_from_runs(runs, k)
    if des not in ("loo", "pb", "pb-foldover", "factorial"):
        raise ValueError(f"Unsupported analysis design {des!r}.")

    # Locate anchor_off (All-OFF) and anchor_on (All-ON)
    off_runs = [r for r in runs if r["role"] == "anchor_off"] or [r for r in runs if all(v == -1 for v in r["x"])]
    on_runs = [r for r in runs if r["role"] == "anchor_on"] or [r for r in runs if all(v == 1 for v in r["x"])]
    y_0 = statistics.mean([r["metric"] for r in off_runs]) if off_runs else None
    y_all = statistics.mean([r["metric"] for r in on_runs]) if on_runs else None

    all_y = [r["metric"] for r in runs]
    y_range = max(all_y) - min(all_y) if all_y else 0.0
    pure_var, pure_df = _pooled_pure_error_var(runs)

    # Estimate main effects (and pairwise interactions when design supports them)
    beta_0: float = 0.0
    beta_main: list[float] = [0.0] * k
    se_main_e: list[float | None] = [None] * k
    t_main: list[float | None] = [None] * k
    pairwise_interactions: list[dict[str, Any]] = []
    pairwise_map: dict[tuple[int, int], float] = {}
    pairwise_identifiable: bool = False
    curvature_gap: float = 0.0
    additive_lof_rmse: float = 0.0
    additive_lof_max_abs: float = 0.0
    y_bar_design: float | None = None

    if des == "loo":
        if y_0 is None or y_all is None:
            raise ValueError("LOO analysis requires explicit All-OFF (y_0) and All-ON (y_all) runs.")
        n_on = sum(len(r["samples"]) for r in on_runs)
        for i, tname in enumerate(toggles):
            matches = [
                r for r in runs
                if r["x"][i] == -1 and all(r["x"][j] == 1 for j in range(k) if j != i)
            ]
            if not matches:
                raise ValueError(f"LOO results missing leave-one-out run with toggle {tname!r} disabled.")
            y_minus_i = statistics.mean([r["metric"] for r in matches])
            e_i = y_all - y_minus_i
            beta_main[i] = e_i / 2.0
            if pure_var is not None:
                n_mi = sum(len(r["samples"]) for r in matches)
                se = math.sqrt(pure_var * (1.0 / max(1, n_on) + 1.0 / max(1, n_mi)))
                se_main_e[i] = se
                t_main[i] = (e_i / se) if se > 1e-12 else (math.copysign(float("inf"), e_i) if abs(e_i) > 1e-12 else 0.0)
        beta_0 = 0.5 * (y_0 + y_all)

    elif des in ("pb", "pb-foldover"):
        if des == "pb":
            design_runs = [r for r in runs if r["role"] == "design"] or list(runs)
        else:
            design_runs = [r for r in runs if r["role"] in ("design", "foldover")] or list(runs)

        # Fit additive main-effects OLS on the orthogonal PB / PB-foldover matrix
        x_add = [[1.0] + [float(v) for v in r["x"]] for r in design_runs]
        y_des = [r["metric"] for r in design_runs]
        ols_add = _fit_ols(x_add, y_des)
        if not ols_add["ok"]:
            raise ValueError(f"Failed to fit main effects on {des} design: {ols_add.get('error')}")
        beta_0 = float(ols_add["beta"][0])
        y_bar_design = statistics.mean(y_des)
        for i in range(k):
            beta_main[i] = float(ols_add["beta"][i + 1])
            if pure_var is not None:
                avg_rep = statistics.mean([len(r["samples"]) for r in design_runs])
                se_e = 2.0 * math.sqrt(pure_var / max(1.0, avg_rep * len(design_runs)))
                se_main_e[i] = se_e
                e_i = 2.0 * beta_main[i]
                t_main[i] = (e_i / se_e) if se_e > 1e-12 else None
            elif ols_add["se"][i + 1] is not None:
                se_main_e[i] = 2.0 * float(ols_add["se"][i + 1])
                t_main[i] = ols_add["t_stat"][i + 1]

        # Additive lack-of-fit across ALL runs (design + anchors) using the additive model
        all_add_resids = [
            r["metric"] - (beta_0 + sum(beta_main[i] * r["x"][i] for i in range(k)))
            for r in runs
        ]
        additive_lof_rmse = math.sqrt(sum(e * e for e in all_add_resids) / len(all_add_resids))
        additive_lof_max_abs = max((abs(e) for e in all_add_resids), default=0.0)

        if y_0 is not None and y_all is not None:
            curvature_gap = 0.5 * (y_all + y_0) - y_bar_design

        # For pb-foldover (Resolution IV), attempt exact OLS for all pairwise 2FI terms
        if des == "pb-foldover" and k >= 2:
            pairs_idx = [(i, j) for i in range(k) for j in range(i + 1, k)]
            x_2fi = [
                [1.0]
                + [float(v) for v in r["x"]]
                + [float(r["x"][i] * r["x"][j]) for i, j in pairs_idx]
                for r in runs
            ]
            y_all_runs = [r["metric"] for r in runs]
            ols_2fi = _fit_ols(x_2fi, y_all_runs)
            if ols_2fi["ok"]:
                pairwise_identifiable = True
                beta_0 = float(ols_2fi["beta"][0])
                for i in range(k):
                    beta_main[i] = float(ols_2fi["beta"][i + 1])
                for p_idx, (i, j) in enumerate(pairs_idx):
                    bij = float(ols_2fi["beta"][1 + k + p_idx])
                    pairwise_map[(i, j)] = bij
                    pairwise_interactions.append({
                        "pair": [toggles[i], toggles[j]],
                        "beta_ij": round(bij, 9),
                        "interaction_effect": round(2.0 * bij, 9),
                        "binary_beta_ij": round(4.0 * bij, 9),
                        "kind": _classify_interaction_sign(bij, dir_norm),
                    })

    else:
        # Full 2^k factorial: exact OLS over [1, x_1..x_k, x_i*x_j]
        pairs_idx = [(i, j) for i in range(k) for j in range(i + 1, k)]
        x_add = [[1.0] + [float(v) for v in r["x"]] for r in runs]
        y_all_runs = [r["metric"] for r in runs]
        y_bar_design = statistics.mean(y_all_runs)
        ols_add = _fit_ols(x_add, y_all_runs)
        if ols_add["ok"]:
            additive_lof_rmse = float(ols_add["rmse"])
            additive_lof_max_abs = float(ols_add["max_abs_resid"])

        x_full = [
            [1.0]
            + [float(v) for v in r["x"]]
            + [float(r["x"][i] * r["x"][j]) for i, j in pairs_idx]
            for r in runs
        ]
        ols_full = _fit_ols(x_full, y_all_runs)
        if not ols_full["ok"]:
            raise ValueError(f"Full factorial OLS failed: {ols_full.get('error')}")
        pairwise_identifiable = True
        beta_0 = float(ols_full["beta"][0])
        for i in range(k):
            beta_main[i] = float(ols_full["beta"][i + 1])
            if pure_var is not None:
                avg_rep = statistics.mean([len(r["samples"]) for r in runs])
                se_e = 2.0 * math.sqrt(pure_var / max(1.0, avg_rep * len(runs)))
                se_main_e[i] = se_e
                e_i = 2.0 * beta_main[i]
                t_main[i] = (e_i / se_e) if se_e > 1e-12 else None
            elif ols_full["se"][i + 1] is not None:
                se_main_e[i] = 2.0 * float(ols_full["se"][i + 1])
                t_main[i] = ols_full["t_stat"][i + 1]

        for p_idx, (i, j) in enumerate(pairs_idx):
            bij = float(ols_full["beta"][1 + k + p_idx])
            pairwise_map[(i, j)] = bij
            se_ij = ols_full["se"][1 + k + p_idx]
            t_ij = ols_full["t_stat"][1 + k + p_idx]
            pairwise_interactions.append({
                "pair": [toggles[i], toggles[j]],
                "beta_ij": round(bij, 9),
                "interaction_effect": round(2.0 * bij, 9),
                "binary_beta_ij": round(4.0 * bij, 9),
                "se": round(float(se_ij), 9) if se_ij is not None else None,
                "t_stat": round(float(t_ij), 4) if (t_ij is not None and math.isfinite(t_ij)) else None,
                "kind": _classify_interaction_sign(bij, dir_norm),
            })

        if y_0 is not None and y_all is not None:
            curvature_gap = 0.5 * (y_all + y_0) - y_bar_design

    # Sort pairwise interactions by absolute magnitude descending
    pairwise_interactions.sort(key=lambda pw: abs(pw["beta_ij"]), reverse=True)

    # Assemble main effects list
    main_effects: list[dict[str, Any]] = []
    for i, tname in enumerate(toggles):
        bi = beta_main[i]
        ei = 2.0 * bi
        se_v = se_main_e[i]
        t_v = t_main[i]
        main_effects.append({
            "toggle": tname,
            "beta_i": round(bi, 9),
            "main_effect": round(ei, 9),
            "se": round(float(se_v), 9) if se_v is not None else None,
            "t_stat": round(float(t_v), 4) if (t_v is not None and math.isfinite(t_v)) else None,
            "beneficial": _is_beneficial(ei, dir_norm),
        })

    # Compute exact Additivity Gap: Delta_int = (y_all - y_0) - sum_i(E_i)
    sum_e = sum(2.0 * b for b in beta_main)
    if y_0 is None:
        y_0 = beta_0 - sum(beta_main)
    if y_all is None:
        y_all = beta_0 + sum(beta_main)
    observed_delta = y_all - y_0
    delta_int = observed_delta - sum_e
    eps = 1e-9
    denom_exact = max(abs(observed_delta), eps)
    rel_gap = abs(delta_int) / denom_exact
    rel_gap_pct = rel_gap * 100.0

    # Secondary orthogonal-design interaction diagnostics (catches symmetric 2FI where y_all - y_0 cancels +beta_12)
    scale_ref = max(abs(observed_delta), y_range, abs(y_0), eps)
    curvature_gap_rel_pct = abs(curvature_gap) / scale_ref * 100.0
    lof_rel_pct = additive_lof_max_abs / scale_ref * 100.0
    max_pair_rel_pct = (
        (max(abs(4.0 * pw["beta_ij"]) for pw in pairwise_interactions) / scale_ref * 100.0)
        if pairwise_interactions
        else 0.0
    )

    if des == "loo":
        effective_gap_pct = rel_gap_pct
    else:
        effective_gap_pct = max(rel_gap_pct, curvature_gap_rel_pct, lof_rel_pct, max_pair_rel_pct)

    interaction_detected = effective_gap_pct > float(gap_threshold_pct)
    classification = "INTERACTION_DETECTED" if interaction_detected else "ORTHOGONAL_ADDITIVE"

    # Recommend winning toggle mask
    if pairwise_identifiable and k <= 11:
        best_x: list[int] | None = None
        best_pred: float | None = None
        for bits in itertools.product((-1, 1), repeat=k):
            xv = list(bits)
            pred = beta_0 + sum(beta_main[i] * xv[i] for i in range(k))
            for (i, j), bij in pairwise_map.items():
                pred += bij * xv[i] * xv[j]
            if best_pred is None or (pred < best_pred if dir_norm == "lower" else pred > best_pred):
                best_pred = pred
                best_x = xv
        assert best_x is not None and best_pred is not None
        win_toggles = [t for t, v in zip(toggles, best_x) if v > 0]
        pred_metric = round(best_pred, 6)
    else:
        win_x = [1 if _is_beneficial(2.0 * beta_main[i], dir_norm) else -1 for i in range(k)]
        win_toggles = [t for t, v in zip(toggles, win_x) if v > 0]
        pred_metric = round(y_0 + sum(2.0 * beta_main[i] for i in range(k) if win_x[i] == 1), 6)

    win_flags, win_csv = _format_exp_flags(win_toggles)
    best_obs_run = min(runs, key=lambda r: r["metric"]) if dir_norm == "lower" else max(runs, key=lambda r: r["metric"])

    # Automatic Stage-2 Escalation when INTERACTION_DETECTED and pairwise terms not yet fully resolved
    stage2_needed = bool(interaction_detected and not pairwise_identifiable)
    stage2_plan: dict[str, Any] | None = None
    stage2_targeted_factorial: dict[str, Any] | None = None
    stage2_recommended_command: str | None = None

    if stage2_needed:
        ranked_by_abs = sorted(main_effects, key=lambda me: abs(me["main_effect"]), reverse=True)
        top_factors = [me["toggle"] for me in ranked_by_abs[: min(3, k)]]
        if des == "loo":
            target_for_fact = toggles if k <= 4 else top_factors
            stage2_plan = plan_ablation(target_for_fact, design="factorial", direction=dir_norm)
            stage2_recommended_command = (
                f"cuda-xray ablate plan --toggles {','.join(target_for_fact)} --design factorial --direction {dir_norm} --json"
            )
        elif des == "pb":
            if k <= 3:
                stage2_plan = plan_ablation(toggles, design="factorial", direction=dir_norm)
                stage2_recommended_command = (
                    f"cuda-xray ablate plan --toggles {','.join(toggles)} --design factorial --direction {dir_norm} --json"
                )
            else:
                stage2_plan = plan_ablation(toggles, design="pb-foldover", direction=dir_norm)
                stage2_targeted_factorial = plan_ablation(top_factors, design="factorial", direction=dir_norm)
                stage2_recommended_command = (
                    f"cuda-xray ablate plan --toggles {','.join(toggles)} --design pb-foldover --direction {dir_norm} --json"
                )
        elif des == "pb-foldover":
            stage2_plan = plan_ablation(top_factors, design="factorial", direction=dir_norm)
            stage2_recommended_command = (
                f"cuda-xray ablate plan --toggles {','.join(top_factors)} --design factorial --direction {dir_norm} --json"
            )

    paired_block: dict[str, Any] | None = None
    paired_warnings: list[dict[str, Any]] = []
    if not _skip_paired:
        pb, pw = _analyze_paired_metrics(
            raw_runs=raw_runs,
            toggles=toggles,
            design=des,
            gap_threshold_pct=gap_threshold_pct,
            ptx_path=ptx_path,
            ptx_text=ptx_text,
            tau_cv_warn_pct=tau_cv_warn_pct,
        )
        if pb.get("present"):
            paired_block = pb
        paired_warnings = pw

    assert_needles = _normalize_assert_active(assert_active)
    assert_report: dict[str, Any] | None = None
    assert_ok = True
    if assert_needles:
        agg_kc: dict[str, int] = {}
        if isinstance(data.get("kernel_counts"), Mapping):
            for k_name, v in data["kernel_counts"].items():
                try:
                    agg_kc[str(k_name)] = agg_kc.get(str(k_name), 0) + int(v)
                except (TypeError, ValueError):
                    continue
        if not nsys_sqlite and not nsys_csv and not nsys_summary and not agg_kc:
            if isinstance(data.get("assert_active"), Mapping) and isinstance(data["assert_active"].get("counts"), Mapping):
                for k_name, v in data["assert_active"]["counts"].items():
                    try:
                        agg_kc[str(k_name)] = agg_kc.get(str(k_name), 0) + int(v)
                    except (TypeError, ValueError):
                        continue
        assert_ok, assert_report = check_assert_active_kernels(
            assert_needles,
            nsys_sqlite=nsys_sqlite,
            nsys_csv=nsys_csv,
            nsys_summary=nsys_summary,
            kernel_counts=agg_kc or None,
            decode_only=decode_only,
        )

    eff_parity_mode = normalize_parity_mode(parity_mode, allow_legacy_tolerance=True)
    eff_max_kl = 0.0 if eff_parity_mode == "bit_exact" else float(max_kl)

    # Control baseline self-variance check across anchor_off replicates or explicit control_samples
    ctrl_samps: list[float] = []
    if control_samples:
        ctrl_samps = [float(x) for x in control_samples]
    elif isinstance(data.get("control_samples"), list) and len(data["control_samples"]) >= 2:
        ctrl_samps = [float(x) for x in data["control_samples"]]
    else:
        for r_off in off_runs:
            ctrl_samps.extend(float(v) for v in (r_off.get("samples") or [r_off["metric"]]))
    control_variance = evaluate_control_variance(
        ctrl_samps,
        candidate_value=y_all,
        metric_name=str(data.get("metric_name") or "anchor_off_metric"),
    )
    if control_variance.get("detected"):
        cstats = control_variance["control_stats"]
        paired_warnings.append({
            "code": "CONTROL_VARIANCE_DETECTED",
            "severity": "WARNING",
            "message": (
                f"Baseline control repeats varied significantly "
                f"(min={cstats['min']}, max={cstats['max']}, mean={cstats['mean']}, "
                f"std={cstats['std']}, cv={cstats['cv_pct']}%). "
                "Use fixed-depth / replicated ABBA comparison and separate ms_per_round from tau."
            ),
            "control_stats": cstats,
            "recommendations": control_variance["recommendations"],
        })

    # Optional parity/KL + SALVAGE_CANDIDATE check when ablation results include parity/kl metadata
    e2e_gain_pct: float | None = None
    if y_0 is not None and y_all is not None and abs(y_0) > 1e-12:
        if dir_norm == "lower" and y_all > 0.0:
            e2e_gain_pct = ((y_0 / y_all) - 1.0) * 100.0
        elif dir_norm == "higher":
            e2e_gain_pct = ((y_all / y_0) - 1.0) * 100.0

    raw_parity_ok = data.get("parity_passed")
    raw_kl = data.get("kl_delta", data.get("kl_divergence"))
    kl_ok = True
    if raw_kl is not None:
        try:
            kl_f = float(raw_kl)
            kl_ok = math.isfinite(kl_f) and (kl_f <= eff_max_kl)
        except (TypeError, ValueError):
            kl_ok = False
    bit_exact_failed = bool(
        eff_parity_mode == "bit_exact"
        and any(data.get(k) is False for k in ("bitwise_match", "all_bitwise_equal", "bit_exact"))
    )
    parity_ok = (raw_parity_ok is not False) and kl_ok and (not bit_exact_failed)
    bug_cat = (
        "BITWISE_MISMATCH"
        if bit_exact_failed
        else ("KL_TOLERANCE_EXCEEDED" if not kl_ok else ("PARITY_FAIL" if raw_parity_ok is False else "NONE"))
    )
    salvage = evaluate_salvage_candidate(
        e2e_speedup_pct=e2e_gain_pct,
        parity_ok=(raw_parity_ok is not False) and (not bit_exact_failed),
        kl_ok=kl_ok,
        bug_category=bug_cat,
        failure_summary=(
            f"Ablation parity/KL failed (parity_passed={raw_parity_ok}, bit_exact_failed={bit_exact_failed}, "
            f"kl={raw_kl}, max_kl={eff_max_kl}, mode={eff_parity_mode})"
        ),
        e2e_threshold_pct=salvage_e2e_pct,
    )

    ablate_verdict: str | None = None
    if assert_report is not None and not assert_ok:
        ablate_verdict = "NOT_ACTIVE"
    elif salvage["is_salvage_candidate"]:
        ablate_verdict = "SALVAGE_CANDIDATE"
    elif control_variance.get("detected") and not _is_beneficial(observed_delta, dir_norm):
        ablate_verdict = "CONTROL_VARIANCE_DETECTED"
    elif assert_report is not None:
        ablate_verdict = "ACTIVE"

    overall_ok = bool(assert_ok and parity_ok and ablate_verdict != "CONTROL_VARIANCE_DETECTED")
    result: dict[str, Any] = {
        "schema": ABLATE_ANALYSIS_SCHEMA,
        "ok": overall_ok,
        **({"verdict": ablate_verdict} if ablate_verdict is not None else {}),
        "parity_mode": eff_parity_mode,
        "max_kl": eff_max_kl,
        "control_variance": control_variance,
        "toggles": toggles,
        "k": k,
        "design": des,
        "direction": dir_norm,
        "classification": classification,
        "interaction_detected": interaction_detected,
        "intercept_beta_0": round(beta_0, 9),
        "pure_error_df": pure_df,
        "pure_error_std": round(math.sqrt(pure_var), 9) if pure_var is not None else None,
        "main_effects": main_effects,
        "pairwise_identifiable": pairwise_identifiable,
        "pairwise_interactions": pairwise_interactions,
        "additivity": {
            "y_0": round(y_0, 9),
            "y_all": round(y_all, 9),
            "observed_delta": round(observed_delta, 9),
            "sum_main_effects": round(sum_e, 9),
            "delta_int": round(delta_int, 9),
            "relative_gap": round(rel_gap, 9),
            "relative_gap_pct": round(rel_gap_pct, 4),
            "curvature_gap": round(curvature_gap, 9),
            "curvature_gap_rel_pct": round(curvature_gap_rel_pct, 4),
            "additive_lof_rmse": round(additive_lof_rmse, 9),
            "additive_lof_max_abs": round(additive_lof_max_abs, 9),
            "additive_lof_rel_pct": round(lof_rel_pct, 4),
            "effective_gap_pct": round(effective_gap_pct, 4),
            "threshold_pct": float(gap_threshold_pct),
        },
        "recommendation": {
            "winning_toggles": win_toggles,
            "exp_csv": win_csv,
            "exp_flags": win_flags,
            "predicted_metric": pred_metric,
            "best_observed_run_id": best_obs_run["run_id"],
            "best_observed_toggles": best_obs_run["toggles_on"],
            "best_observed_metric": round(best_obs_run["metric"], 9),
            "safe_to_ship_without_stage2": bool(not stage2_needed and overall_ok and not control_variance.get("detected")),
        },
        **({"paired_metrics": paired_block} if paired_block is not None else {}),
        **({"warnings": paired_warnings} if paired_warnings else {}),
        **({"assert_active": assert_report} if assert_report is not None else {}),
        **({"preserve_branch": True, "branch_metadata": salvage["branch_metadata"], "salvage_guidance": salvage["salvage_guidance"]} if salvage["is_salvage_candidate"] else {}),
        "stage2_needed": stage2_needed,
        "stage2_recommended_command": stage2_recommended_command,
        "stage2_plan": stage2_plan,
        "stage2_targeted_factorial": stage2_targeted_factorial,
        "exit_code": 0 if overall_ok else 2,
    }
    result["summary_text"] = format_ablate_analysis_summary(result)

    if not _skip_paired:
        from .klib_hook import writeback_external_ablate
        wb = writeback_external_ablate(
            result,
            donor_map_path=donor_map,
            run_fn=None,
        )
        if wb is not None:
            result["external_library_writeback"] = wb

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# 4. `cuda-xray ablate emit-toggle-header`: Drop-in C++ / Zig `--exp` toggles
# ---------------------------------------------------------------------------

def _to_ident(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not s or s[0].isdigit():
        s = f"exp_{s}"
    return s


def emit_toggle_header(
    *,
    lang: str,
    toggles: Sequence[str] | str,
    env_var: str = "XRAY_EXP",
    namespace: str = "xray_exp",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Emit a zero-overhead runtime `--exp` / env toggle header for C++ or Zig inference engines."""
    lang_norm = str(lang or "").strip().lower()
    if lang_norm not in ("cpp", "zig"):
        raise ValueError(f"Unsupported --lang {lang!r}. Expected 'cpp' or 'zig'.")
    t_list = _parse_toggles(toggles)
    if len(t_list) > 63:
        raise ValueError(f"Bitmask toggle header supports up to 63 toggles (got {len(t_list)}).")

    ns = _to_ident(namespace or "xray_exp")
    env_clean = re.sub(r"[^A-Za-z0-9_]", "_", str(env_var or "XRAY_EXP").strip()) or "XRAY_EXP"

    if lang_norm == "cpp":
        enum_lines = [
            f"    {_to_ident(t).upper()} = 1ULL << {idx},  // --exp {t}"
            for idx, t in enumerate(t_list)
        ]
        match_lines = [
            f'        if (tok == "{t}") mask |= static_cast<uint64_t>(Flag::{_to_ident(t).upper()});'
            for t in t_list
        ]
        code = (
            "// Auto-generated by `cuda-xray ablate emit-toggle-header --lang cpp`\n"
            "// Drop-in zero-overhead runtime `--exp` / env toggle switch for warm-server ablation.\n"
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <cstdlib>\n"
            "#include <cstring>\n"
            "#include <string_view>\n\n"
            f"namespace {ns} {{\n\n"
            "enum class Flag : uint64_t {\n"
            + "\n".join(enum_lines)
            + "\n};\n\n"
            "inline uint64_t& global_mask() noexcept {\n"
            "    static uint64_t mask = 0ULL;\n"
            "    return mask;\n"
            "}\n\n"
            "inline uint64_t parse_csv(std::string_view csv) noexcept {\n"
            "    uint64_t mask = 0ULL;\n"
            "    size_t pos = 0;\n"
            "    while (pos < csv.size()) {\n"
            "        size_t comma = csv.find(',', pos);\n"
            "        if (comma == std::string_view::npos) comma = csv.size();\n"
            "        std::string_view tok = csv.substr(pos, comma - pos);\n"
            "        while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);\n"
            "        while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);\n"
            + "\n".join(match_lines)
            + "\n        pos = comma + 1;\n"
            "    }\n"
            "    return mask;\n"
            "}\n\n"
            "inline void init(int argc, char** argv) noexcept {\n"
            "    uint64_t mask = 0ULL;\n"
            f'    if (const char* env = std::getenv("{env_clean}")) mask |= parse_csv(env);\n'
            "    for (int i = 1; i < argc; ++i) {\n"
            '        if (std::strcmp(argv[i], "--exp") == 0 && i + 1 < argc) {\n'
            "            mask |= parse_csv(argv[++i]);\n"
            '        } else if (std::strncmp(argv[i], "--exp=", 6) == 0) {\n'
            "            mask |= parse_csv(argv[i] + 6);\n"
            "        }\n"
            "    }\n"
            "    global_mask() = mask;\n"
            "}\n\n"
            "inline bool enabled(Flag f) noexcept {\n"
            "    return (global_mask() & static_cast<uint64_t>(f)) != 0ULL;\n"
            "}\n\n"
            f"}}  // namespace {ns}\n"
        )
    else:
        # Zig zero-overhead bitmask toggle module
        enum_lines = [
            f"    {_to_ident(t)} = @as(u64, 1) << {idx}, // --exp {t}"
            for idx, t in enumerate(t_list)
        ]
        match_lines = [
            f'        if (std.mem.eql(u8, tok, "{t}")) mask |= @intFromEnum(Flag.{_to_ident(t)});'
            for t in t_list
        ]
        code = (
            "// Auto-generated by `cuda-xray ablate emit-toggle-header --lang zig`\n"
            "// Drop-in zero-overhead runtime `--exp` / env toggle switch for warm-server ablation.\n"
            'const std = @import("std");\n\n'
            "pub const Flag = enum(u64) {\n"
            + "\n".join(enum_lines)
            + "\n};\n\n"
            "var g_mask: u64 = 0;\n\n"
            "pub fn parseCsv(csv: []const u8) u64 {\n"
            "    var mask: u64 = 0;\n"
            "    var it = std.mem.splitScalar(u8, csv, ',');\n"
            "    while (it.next()) |raw| {\n"
            '        const tok = std.mem.trim(u8, raw, " \\t\\r\\n");\n'
            + "\n".join(match_lines)
            + "\n    }\n"
            "    return mask;\n"
            "}\n\n"
            "pub fn initFromArgs(args: []const []const u8) void {\n"
            "    var mask: u64 = 0;\n"
            f'    if (std.posix.getenv("{env_clean}")) |env_val| mask |= parseCsv(env_val);\n'
            "    var i: usize = 0;\n"
            "    while (i < args.len) : (i += 1) {\n"
            '        if (std.mem.eql(u8, args[i], "--exp") and i + 1 < args.len) {\n'
            "            i += 1;\n"
            "            mask |= parseCsv(args[i]);\n"
            '        } else if (std.mem.startsWith(u8, args[i], "--exp=")) {\n'
            "            mask |= parseCsv(args[i][6..]);\n"
            "        }\n"
            "    }\n"
            "    g_mask = mask;\n"
            "}\n\n"
            "pub inline fn enabled(flag: Flag) bool {\n"
            "    return (g_mask & @intFromEnum(flag)) != 0;\n"
            "}\n"
        )

    written: str | None = None
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(code, encoding="utf-8")
        written = str(op)

    return {
        "schema": ABLATE_HEADER_SCHEMA,
        "ok": True,
        "lang": lang_norm,
        "toggles": t_list,
        "env_var": env_clean,
        "namespace": ns,
        "out_path": written,
        "bytes": len(code.encode("utf-8")),
        "code": code,
        "summary_text": (
            f"Emitted {lang_norm} runtime --exp toggle header ({len(t_list)} toggles) -> {written}"
            if written
            else code
        ),
        "exit_code": 0,
    }
