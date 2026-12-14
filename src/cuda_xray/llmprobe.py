"""External served-engine & local-CLI ABBA end-to-end benchmark gate (`llmprobe` parity).

Pure Python stdlib + `cuda_xray.stats`, `cuda_xray.telemetry_collector`, and `cuda_xray.gpu_guard`.

Supports two execution modes under warm palindromic ABBA blocks:
  1. OpenAI-compatible HTTP `/v1/chat/completions` (`baseline_url`, `candidate_url`):
     Streams SSE chunks to measure TTFT (ms), decode throughput (tok/s), total wall time (ms),
     and exact output text/SHA-256 parity across deterministic prompts.
  2. Local CLI command mode (`baseline_cmd`, `candidate_cmd`, e.g. `llama-bench` or custom engine):
     Runs commands with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `shlex.split` parsing, extracting
     JSON metrics (`decode_tok_s`, `ttft_ms`, `wall_ms`, `output_sha256`) or measuring wall ms
     and stdout SHA-256 directly.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

from .gpu_guard import check_gpu_status
from .pick import build_palindromic_schedule, evaluate_telemetry_drift
from .stats import holm_bonferroni_adjust, paired_speedup_stats
from .telemetry_collector import TelemetryCollector, ensure_pci_bus_id_env

LLMPROBE_SCHEMA = "cuda-xray-llmprobe/1"
DEFAULT_PROMPTS: tuple[str, ...] = (
    "Explain CUDA warp divergence in three concise bullet points.",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_chat_url(base_url: str) -> str:
    u = str(base_url).strip().rstrip("/")
    if not u:
        raise ValueError("URL must be non-empty")
    if u.endswith("/v1/chat/completions") or u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return f"{u}/chat/completions"
    return f"{u}/v1/chat/completions"


def _probe_http_chat_once(
    url: str,
    *,
    model: str,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    seed: int | None = 42,
    api_key: str | None = None,
    timeout_s: float = 120.0,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream one OpenAI-compatible `/v1/chat/completions` request via stdlib `http.client`."""
    full_url = _normalize_chat_url(url)
    parsed = urlparse(full_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return {"ok": False, "error": f"Invalid HTTP(S) URL: {url!r}"}

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
    }
    if seed is not None:
        body["seed"] = int(seed)
    if extra_body:
        body.update(extra_body)
    payload_bytes = json.dumps(body).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "Content-Length": str(len(payload_bytes)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=float(timeout_s))

    t_wall_start = time.time()
    t_mono_start = time.perf_counter()
    first_tok_mono: float | None = None
    last_tok_mono: float | None = None
    chunks: list[str] = []
    chunk_tok_count = 0
    usage_completion_tokens: int | None = None

    try:
        conn.request("POST", path, body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status < 200 or resp.status >= 300:
            err_body = resp.read(512).decode("utf-8", errors="replace").strip()
            return {"ok": False, "error": f"HTTP {resp.status}: {err_body}"}

        ctype = (resp.getheader("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except ValueError:
                    continue
                now_m = time.perf_counter()
                usage = ev.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    if isinstance(delta, dict):
                        piece = delta.get("content")
                        if piece is None:
                            piece = delta.get("reasoning_content")
                        if isinstance(piece, str) and piece != "":
                            if first_tok_mono is None:
                                first_tok_mono = now_m
                            last_tok_mono = now_m
                            chunks.append(piece)
                            chunk_tok_count += 1
        else:
            raw_body = resp.read().decode("utf-8", errors="replace")
            now_m = time.perf_counter()
            obj = json.loads(raw_body)
            usage = obj.get("usage") if isinstance(obj, dict) else None
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                usage_completion_tokens = int(usage["completion_tokens"])
            choices = obj.get("choices") if isinstance(obj, dict) else None
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                txt = msg.get("content") if isinstance(msg, dict) else ""
                if isinstance(txt, str):
                    chunks.append(txt)
                    chunk_tok_count = max(1, len(txt.split()))
            first_tok_mono = now_m
            last_tok_mono = now_m
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return {"ok": False, "error": f"HTTP probe failed: {exc}"}
    finally:
        try:
            conn.close()
        except Exception:
            pass

    t_mono_end = time.perf_counter()
    t_wall_end = time.time()
    wall_ms = max(1e-6, (t_mono_end - t_mono_start) * 1000.0)
    ttft_ms = max(1e-6, ((first_tok_mono or t_mono_end) - t_mono_start) * 1000.0)

    eff_tokens = usage_completion_tokens if (usage_completion_tokens is not None and usage_completion_tokens > 0) else chunk_tok_count
    decode_s: float
    if first_tok_mono is not None and last_tok_mono is not None and last_tok_mono > first_tok_mono and eff_tokens > 1:
        decode_s = last_tok_mono - first_tok_mono
        decode_tok_s = (eff_tokens - 1) / decode_s
    elif eff_tokens > 0:
        decode_s = max(1e-6, t_mono_end - t_mono_start)
        decode_tok_s = eff_tokens / decode_s
    else:
        decode_tok_s = None

    text = "".join(chunks)
    return {
        "ok": True,
        "url": full_url,
        "model": model,
        "wall_ms": wall_ms,
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "completion_tokens": eff_tokens,
        "output_text": text,
        "output_sha256": _sha256_text(text),
        "measurement_start_s": t_wall_start,
        "measurement_end_s": t_wall_end,
    }


def _probe_cli_once(
    cmd_spec: str | Sequence[str],
    *,
    prompt: str,
    slot: str,
    block_idx: int,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute one local engine CLI command with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `shlex.split`."""
    tokens = shlex.split(cmd_spec) if isinstance(cmd_spec, str) else [str(t) for t in cmd_spec]
    if not tokens:
        return {"ok": False, "error": "empty CLI command"}
    subs = {
        "prompt": prompt,
        "slot": slot,
        "block": str(block_idx),
    }
    cmd = []
    for tok in tokens:
        out_t = tok
        for k, v in subs.items():
            out_t = out_t.replace("{" + k + "}", v)
        cmd.append(out_t)

    env = ensure_pci_bus_id_env()
    env["CUDA_XRAY_LLMPROBE_SLOT"] = slot
    t_wall_start = time.time()
    t_mono_start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout_s), check=False, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": f"CLI probe failed: {exc}"}
    t_mono_end = time.perf_counter()
    t_wall_end = time.time()
    wall_ms = max(1e-6, (t_mono_end - t_mono_start) * 1000.0)

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:300] or f"rc={proc.returncode}"
        return {"ok": False, "error": f"CLI exited {proc.returncode}: {err}"}

    stdout_txt = proc.stdout or ""
    parsed_json: dict[str, Any] | None = None
    for ln in reversed(stdout_txt.splitlines()):
        s = ln.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    parsed_json = obj
                    break
            except ValueError:
                continue
        if s.startswith("[") and s.endswith("]"):
            try:
                arr = json.loads(s)
                if isinstance(arr, list) and arr and isinstance(arr[-1], dict):
                    parsed_json = arr[-1]
                    break
            except ValueError:
                continue

    ttft_ms: float | None = None
    decode_tok_s: float | None = None
    reported_wall_ms: float | None = None
    out_text = stdout_txt.strip()
    out_sha = _sha256_text(out_text)

    if parsed_json is not None:
        if parsed_json.get("ok") is False:
            return {"ok": False, "error": str(parsed_json.get("error") or "CLI reported ok=false")}
        for k in ("decode_tok_s", "tok_s", "tokens_per_second", "avg_ts"):
            v = parsed_json.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0:
                decode_tok_s = float(v)
                break
        for k in ("ttft_ms", "prompt_ms"):
            v = parsed_json.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0:
                ttft_ms = float(v)
                break
        for k in ("wall_ms", "elapsed_ms", "latency_ms"):
            v = parsed_json.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0:
                reported_wall_ms = float(v)
                break
        if isinstance(parsed_json.get("output_text"), str):
            out_text = parsed_json["output_text"]
            out_sha = _sha256_text(out_text)
        if isinstance(parsed_json.get("output_sha256"), str) and parsed_json["output_sha256"].strip():
            out_sha = parsed_json["output_sha256"].strip().lower()

    return {
        "ok": True,
        "cmd": cmd,
        "wall_ms": reported_wall_ms if reported_wall_ms is not None else wall_ms,
        "measured_wall_ms": wall_ms,
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "output_text": out_text,
        "output_sha256": out_sha,
        "measurement_start_s": t_wall_start,
        "measurement_end_s": t_wall_end,
    }


def run_llmprobe(
    *,
    baseline_url: str | None = None,
    candidate_url: str | None = None,
    baseline_cmd: str | Sequence[str] | None = None,
    candidate_cmd: str | Sequence[str] | None = None,
    model: str = "default",
    baseline_model: str | None = None,
    candidate_model: str | None = None,
    prompts: Sequence[str] | None = None,
    warmup: int = 1,
    blocks: int = 3,
    rotate_schedule: bool = False,
    max_tokens: int = 64,
    temperature: float = 0.0,
    seed: int | None = 42,
    api_key: str | None = None,
    timeout_s: float = 120.0,
    extra_body: dict[str, Any] | None = None,
    primary_metric: str = "auto",
    alpha: float = 0.05,
    min_speedup_pct: float = 0.0,
    require_exact_output_match: bool = False,
    check_gpu_preflight: bool = False,
    gpu_preflight_fn: Callable[[], dict[str, Any]] | None = None,
    gpu_lock_path: Path | str | None = None,
    collect_telemetry: bool = False,
    telemetry_collector: TelemetryCollector | None = None,
    device_uuid: str | None = None,
    device_index: int | None = None,
    max_clock_drift_pct: float = 2.0,
    max_power_drift_pct: float = 10.0,
    max_temp_drift_c: float = 5.0,
    max_temp_c: float = 85.0,
    max_timing_drift_pct: float = 5.0,
) -> dict[str, Any]:
    """Run warm palindromic ABBA end-to-end engine benchmark over HTTP SSE or local CLI commands."""
    has_http = bool(baseline_url and candidate_url)
    has_cli = bool(baseline_cmd and candidate_cmd)
    if has_http and has_cli:
        raise ValueError("Specify either HTTP URLs (baseline_url/candidate_url) OR CLI commands (baseline_cmd/candidate_cmd), not both.")
    if not has_http and not has_cli:
        raise ValueError("Must provide either (baseline_url, candidate_url) or (baseline_cmd, candidate_cmd).")

    mode = "http" if has_http else "cli"
    eff_prompts = [str(p) for p in (prompts if prompts else DEFAULT_PROMPTS)]
    if not eff_prompts:
        raise ValueError("prompts must be non-empty")
    if int(blocks) < 2:
        return {
            "schema": LLMPROBE_SCHEMA,
            "ok": False,
            "status": "REFUSED_INSUFFICIENT_BLOCKS",
            "mode": mode,
            "errors": [f"blocks={blocks} < 2; at least 2 paired ABBA blocks are required for Student-t inference."],
        }

    # Optional GPU preflight check
    gpu_preflight: dict[str, Any] | None = None
    if check_gpu_preflight or gpu_preflight_fn is not None:
        gpu_preflight = dict(gpu_preflight_fn()) if gpu_preflight_fn is not None else check_gpu_status(
            device_index=device_index,
            device_uuid=device_uuid,
            lock_path=gpu_lock_path,
        )
        if not gpu_preflight.get("safe_to_benchmark", False):
            return {
                "schema": LLMPROBE_SCHEMA,
                "ok": False,
                "status": "REFUSED_GPU_BUSY",
                "mode": mode,
                "gpu_preflight": gpu_preflight,
                "errors": list(gpu_preflight.get("reasons") or ["GPU busy or locked before llmprobe"]),
            }

    owned_collector: TelemetryCollector | None = None
    eff_collector: TelemetryCollector | None = telemetry_collector
    if eff_collector is None and collect_telemetry:
        owned_collector = TelemetryCollector(
            device_uuid=device_uuid,
            device_index=device_index,
            poll_interval_ms=25,
            backend="auto",
        )
        owned_collector.start()
        eff_collector = owned_collector

    def _run_arm_once(arm: str, prompt: str, slot: str, block_idx: int) -> dict[str, Any]:
        if mode == "http":
            url = baseline_url if arm == "baseline" else candidate_url
            eff_model = (baseline_model or model) if arm == "baseline" else (candidate_model or model)
            assert url is not None
            return _probe_http_chat_once(
                url,
                model=eff_model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                api_key=api_key,
                timeout_s=timeout_s,
                extra_body=extra_body,
            )
        cmd = baseline_cmd if arm == "baseline" else candidate_cmd
        assert cmd is not None
        return _probe_cli_once(
            cmd,
            prompt=prompt,
            slot=slot,
            block_idx=block_idx,
            timeout_s=timeout_s,
        )

    try:
        # 1. Warmup phase
        warmup_runs: list[dict[str, Any]] = []
        for w_idx in range(max(0, int(warmup))):
            for arm in ("baseline", "candidate"):
                w_slot = f"warmup_{w_idx}_{arm}"
                w_res = _run_arm_once(arm, eff_prompts[0], w_slot, -1)
                warmup_runs.append({"slot": w_slot, "arm": arm, "ok": bool(w_res.get("ok")), "wall_ms": w_res.get("wall_ms")})
                if not w_res.get("ok"):
                    return {
                        "schema": LLMPROBE_SCHEMA,
                        "ok": False,
                        "status": "EXECUTION_FAILED",
                        "mode": mode,
                        "warmup_runs": warmup_runs,
                        "errors": [f"Warmup failed on {arm}: {w_res.get('error', 'unknown error')}"],
                    }

        # 2. Timed palindromic ABBA blocks
        schedule = build_palindromic_schedule(["baseline", "candidate"], int(blocks), rotate=rotate_schedule)
        execution_order: list[str] = []
        raw_slots: list[dict[str, Any]] = []
        telemetry_slots: list[dict[str, Any]] = []

        per_block: dict[str, dict[str, list[float]]] = {
            "wall_ms": {"baseline": [], "candidate": []},
            "ttft_ms": {"baseline": [], "candidate": []},
            "decode_tok_s": {"baseline": [], "candidate": []},
        }
        base_within_drifts: list[float] = []
        base_all_wall: list[float] = []
        prompt_hashes: dict[int, dict[str, set[str]]] = {
            i: {"baseline": set(), "candidate": set()} for i in range(len(eff_prompts))
        }
        prompt_texts: dict[int, dict[str, str]] = {i: {} for i in range(len(eff_prompts))}

        for b_idx, seq in enumerate(schedule):
            block_acc: dict[str, dict[str, list[float]]] = {
                "wall_ms": {"baseline": [], "candidate": []},
                "ttft_ms": {"baseline": [], "candidate": []},
                "decode_tok_s": {"baseline": [], "candidate": []},
            }
            for s_idx, arm in enumerate(seq):
                slot = f"b{b_idx}_s{s_idx}_{arm}"
                execution_order.append(arm)
                slot_wall_vals: list[float] = []
                slot_ttft_vals: list[float] = []
                slot_toks_vals: list[float] = []
                slot_m_start: float | None = None
                slot_m_end: float | None = None

                for p_idx, prompt in enumerate(eff_prompts):
                    r = _run_arm_once(arm, prompt, f"{slot}_p{p_idx}", b_idx)
                    if not r.get("ok"):
                        return {
                            "schema": LLMPROBE_SCHEMA,
                            "ok": False,
                            "status": "EXECUTION_FAILED",
                            "mode": mode,
                            "execution_order": execution_order,
                            "raw_slots": raw_slots,
                            "errors": [f"{slot} prompt[{p_idx}] failed: {r.get('error', 'unknown error')}"],
                        }
                    if slot_m_start is None:
                        slot_m_start = float(r["measurement_start_s"])
                    slot_m_end = float(r["measurement_end_s"])
                    slot_wall_vals.append(float(r["wall_ms"]))
                    if r.get("ttft_ms") is not None:
                        slot_ttft_vals.append(float(r["ttft_ms"]))
                    if r.get("decode_tok_s") is not None:
                        slot_toks_vals.append(float(r["decode_tok_s"]))
                    sha = str(r.get("output_sha256") or "")
                    if sha:
                        prompt_hashes[p_idx][arm].add(sha)
                    if arm not in prompt_texts[p_idx] and isinstance(r.get("output_text"), str):
                        prompt_texts[p_idx][arm] = r["output_text"][:200]

                slot_wall_med = float(statistics.median(slot_wall_vals))
                block_acc["wall_ms"][arm].append(slot_wall_med)
                if arm == "baseline":
                    base_all_wall.append(slot_wall_med)
                slot_ttft_med = float(statistics.median(slot_ttft_vals)) if slot_ttft_vals else None
                if slot_ttft_med is not None:
                    block_acc["ttft_ms"][arm].append(slot_ttft_med)
                slot_toks_med = float(statistics.median(slot_toks_vals)) if slot_toks_vals else None
                if slot_toks_med is not None:
                    block_acc["decode_tok_s"][arm].append(slot_toks_med)

                slot_rec: dict[str, Any] = {
                    "block": b_idx,
                    "slot": slot,
                    "arm": arm,
                    "wall_ms": slot_wall_med,
                    "ttft_ms": slot_ttft_med,
                    "decode_tok_s": slot_toks_med,
                    "measurement_start_s": slot_m_start,
                    "measurement_end_s": slot_m_end,
                }
                if eff_collector is not None:
                    tp = eff_collector.build_slot_payload(
                        measurement_start_s=slot_m_start,
                        measurement_end_s=slot_m_end,
                        device_uuid=device_uuid,
                    )
                    if tp is not None:
                        slot_rec.update(tp)
                        telemetry_slots.append({"slot": slot, **tp})
                    else:
                        telemetry_slots.append({"slot": slot})
                raw_slots.append(slot_rec)

            for metric in ("wall_ms", "ttft_ms", "decode_tok_s"):
                b_vals = block_acc[metric]["baseline"]
                c_vals = block_acc[metric]["candidate"]
                if b_vals and c_vals:
                    per_block[metric]["baseline"].append(sum(b_vals) / len(b_vals))
                    per_block[metric]["candidate"].append(sum(c_vals) / len(c_vals))
            bw = block_acc["wall_ms"]["baseline"]
            if len(bw) >= 2 and bw[0] > 0:
                base_within_drifts.append(abs(bw[-1] - bw[0]) / bw[0] * 100.0)

        within_drift = max(base_within_drifts, default=0.0)
        across_drift = (
            (max(base_all_wall) - min(base_all_wall)) / statistics.median(base_all_wall) * 100.0
            if len(base_all_wall) >= 2 else 0.0
        )

        # 3. Optional telemetry & timing drift evaluation
        drift: dict[str, Any] = evaluate_telemetry_drift(
            telemetry_slots if eff_collector is not None else [{"slot": r["slot"]} for r in raw_slots],
            max_clock_drift_pct=max_clock_drift_pct,
            max_power_drift_pct=max_power_drift_pct,
            max_temp_drift_c=max_temp_drift_c,
            max_temp_c=max_temp_c,
            within_round_timing_drift_pct=within_drift,
            across_round_timing_drift_pct=across_drift,
            max_timing_drift_pct=max_timing_drift_pct,
            require_hardware_telemetry=(eff_collector is not None),
        )

        # 4. Exact output parity summary
        mismatched_prompts: list[dict[str, Any]] = []
        for p_idx, arm_map in prompt_hashes.items():
            b_set = sorted(arm_map["baseline"])
            c_set = sorted(arm_map["candidate"])
            if b_set != c_set or len(b_set) != 1:
                mismatched_prompts.append({
                    "prompt_index": p_idx,
                    "baseline_hashes": b_set,
                    "candidate_hashes": c_set,
                    "baseline_preview": prompt_texts[p_idx].get("baseline", ""),
                    "candidate_preview": prompt_texts[p_idx].get("candidate", ""),
                })
        output_parity = {
            "all_match": len(mismatched_prompts) == 0,
            "prompts_checked": len(eff_prompts),
            "mismatched_prompts": mismatched_prompts,
        }

        if not drift["ok"]:
            return {
                "schema": LLMPROBE_SCHEMA,
                "ok": False,
                "status": "REJECTED_DRIFT",
                "mode": mode,
                "blocks": len(schedule),
                "execution_order": execution_order,
                "raw_slots": raw_slots,
                "drift": drift,
                "output_parity": output_parity,
                "gpu_preflight": gpu_preflight,
                "errors": list(drift["violations"]),
            }

        if require_exact_output_match and not output_parity["all_match"]:
            return {
                "schema": LLMPROBE_SCHEMA,
                "ok": False,
                "status": "REJECTED_OUTPUT_MISMATCH",
                "mode": mode,
                "blocks": len(schedule),
                "execution_order": execution_order,
                "raw_slots": raw_slots,
                "drift": drift,
                "output_parity": output_parity,
                "gpu_preflight": gpu_preflight,
                "errors": [f"Exact output mismatch on {len(mismatched_prompts)}/{len(eff_prompts)} prompt(s)."],
            }

        # 5. Paired log-ratio Student-t stats + Holm-Bonferroni across available metrics
        metric_specs = (
            ("wall_ms", True),
            ("ttft_ms", True),
            ("decode_tok_s", False),
        )
        metrics_stats: dict[str, dict[str, Any]] = {}
        pvals_for_holm: dict[str, float] = {}
        for m_name, lower_better in metric_specs:
            b_ser = per_block[m_name]["baseline"]
            c_ser = per_block[m_name]["candidate"]
            if len(b_ser) >= 2 and len(c_ser) == len(b_ser):
                st = paired_speedup_stats(
                    b_ser,
                    c_ser,
                    lower_is_better=lower_better,
                    alpha=alpha,
                    drift_pct=drift["timing_drift_pct"],
                    min_pairs=2,
                )
                metrics_stats[m_name] = st
                pvals_for_holm[m_name] = float(st["p_value_exact"] if st.get("p_value_exact") is not None else st["p_value"])

        holm = holm_bonferroni_adjust(pvals_for_holm, alpha=alpha)
        for m_name, st in metrics_stats.items():
            st["holm"] = holm[m_name]
            st["holm_significant"] = bool(st["ok"] and st["statistically_significant"] and holm[m_name]["holm_significant"])

        if primary_metric == "auto":
            eff_primary = "decode_tok_s" if "decode_tok_s" in metrics_stats else "wall_ms"
        else:
            if primary_metric not in metrics_stats:
                raise ValueError(f"Requested primary_metric {primary_metric!r} unavailable; got {sorted(metrics_stats)}")
            eff_primary = primary_metric

        p_st = metrics_stats[eff_primary]
        p_gain = float(p_st.get("geom_speedup_pct_exact") if p_st.get("geom_speedup_pct_exact") is not None else (p_st.get("geom_speedup_pct") or 0.0))
        p_sig = bool(p_st.get("ok") and p_st.get("statistically_significant") and p_st.get("holm_significant"))

        if p_sig and p_gain > float(min_speedup_pct):
            status = "CANDIDATE_FASTER"
        elif p_sig and p_gain < -float(min_speedup_pct):
            status = "CANDIDATE_SLOWER"
        else:
            status = "NO_DIFFERENCE"

        return {
            "schema": LLMPROBE_SCHEMA,
            "ok": True,
            "status": status,
            "mode": mode,
            "primary_metric": eff_primary,
            "blocks": len(schedule),
            "rotate_schedule": bool(rotate_schedule),
            "warmup": int(warmup),
            "execution_order": execution_order,
            "per_block_metrics": per_block,
            "metrics": metrics_stats,
            "primary_stats": p_st,
            "drift": drift,
            "output_parity": output_parity,
            "gpu_preflight": gpu_preflight,
            "raw_slots": raw_slots,
            "warmup_runs": warmup_runs,
        }
    finally:
        if owned_collector is not None:
            owned_collector.stop()
