"""Command-line interface (`cuda-xray`) for CUDA X-Ray."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
from typing import Any, Sequence

from . import __version__
from .analyzer import analyze_file
from .capture import (
    capture_from_command,
    capture_from_jsonl_file,
    capture_from_nsys_csv,
    capture_from_nsys_sqlite,
    compile_capture_hook_so,
    replay_capture,
)
from .chip_profiles import (
    TARGET_ARCHS,
    build_chip_info,
    resolve_chip_profile,
    validate_chip_arch,
)
from .diff_tester import run_diff_test
from .dossier import (
    STRICT_MAX_DOSSIER_BYTES,
    _resolve_query_against_sources,
    build_dossier,
    count_failed_structural_attempts,
    load_world_model,
    record_attempt,
)
from .gpu_guard import check_gpu_status
from .llmprobe import run_llmprobe
from .pick import read_pick, run_pick
from .profiler import run_profile
from .toolchain import (
    compare_toolchain_receipts,
    detect_toolchain,
    validate_compare_args,
)
from .trace_analyzer import analyze_trace


def _emit_json(obj: Any, *, compact: bool = False) -> None:
    print(json.dumps(obj, indent=None if compact else 2))


def _emit_error(message: str) -> None:
    print(json.dumps({"ok": False, "error": str(message)}), file=sys.stderr)


def _summarize_for_out(kind: str, res: dict[str, Any], out_path: str) -> dict[str, Any]:
    """Build a concise stdout JSON summary when full output was written to `--out`."""
    if kind == "analyze":
        k_summaries = []
        for k in (res.get("kernels") or [])[:20]:
            if isinstance(k, dict):
                occ = k.get("occupancy") if isinstance(k.get("occupancy"), dict) else {}
                k_summaries.append({
                    "name": k.get("name"),
                    "registers": k.get("registers"),
                    "smem_bytes": k.get("smem_bytes"),
                    "dynamic_smem_bytes": k.get("dynamic_smem_bytes"),
                    "barriers_used": k.get("barriers_used"),
                    "spill_bytes": k.get("spill_bytes"),
                    "theoretical_occupancy_pct": occ.get("theoretical_occupancy_pct"),
                    "active_blocks_per_sm": occ.get("active_blocks_per_sm"),
                    "limiter": occ.get("limiter"),
                })
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "out": str(out_path),
            "arch": res.get("arch"),
            "kernel_count": len(res.get("kernels") or []),
            "kernels": k_summaries,
            "unavailable_fields": res.get("unavailable_fields") or [],
            "errors": res.get("errors") or [],
        }
    if kind == "profile":
        tl = res.get("timeline") if isinstance(res.get("timeline"), dict) else {}
        fb = res.get("fallback") if isinstance(res.get("fallback"), dict) else {}
        km = res.get("kernel_metrics") if isinstance(res.get("kernel_metrics"), dict) else {}
        env_info = res.get("environment") if isinstance(res.get("environment"), dict) else {}
        summary_p: dict[str, Any] = {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "profile_mode": res.get("profile_mode"),
            "is_wsl2": bool(env_info.get("is_wsl2", False)),
            "out": str(out_path),
            "chip": res.get("chip"),
            "top_kernel_count": len(tl.get("top_kernels") or []),
            "whole_application_e2e_established": bool(tl.get("whole_application_e2e_established", False)),
            "gpu_trace_span_established": bool(tl.get("gpu_trace_span_established", False)),
            "fallback_triggered": bool(fb.get("triggered", False)),
            "fallback_duration_us": fb.get("duration_us"),
            "missing_metrics": res.get("missing_metrics") or [],
            "errors": res.get("errors") or [],
        }
        if tl.get("diagnostic_code"):
            summary_p["nsys_diagnostic_code"] = tl.get("diagnostic_code")
        if km.get("permission_error"):
            summary_p["ncu_permission_error"] = km.get("permission_error")
        return summary_p
    if kind == "capture":
        summary_c: dict[str, Any] = {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "out": str(out_path),
            "engine": res.get("engine"),
            "entry_count": len(res.get("entries") or []),
            "shapes_digest": res.get("shapes_digest"),
            "error": res.get("error"),
        }
        if res.get("diagnostic_code"):
            summary_c["diagnostic_code"] = res.get("diagnostic_code")
        return summary_c
    if kind == "replay":
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "verified": bool(res.get("verified")),
            "out": str(out_path),
            "engine": res.get("engine"),
            "replayed_count": res.get("replayed_count"),
            "passed_count": res.get("passed_count"),
            "verified_count": res.get("verified_count"),
            "error": res.get("error"),
        }
    if kind == "diff-test":
        cases = res.get("cases") or []
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "eligible_for_pick": bool(res.get("eligible_for_pick")),
            "out": str(out_path),
            "spec_id": res.get("spec_id"),
            "workload_digest": res.get("workload_digest"),
            "receipt_sha256": res.get("receipt_sha256"),
            "manifest_sha256": res.get("manifest_sha256"),
            "observed_device_index": res.get("observed_device_index"),
            "observed_device_uuid": res.get("observed_device_uuid"),
            "binaries": res.get("binaries"),
            "cases_total": len(cases),
            "cases_passed": sum(1 for c in cases if isinstance(c, dict) and c.get("ok")),
            "bug_category": res.get("bug_category"),
            "error": res.get("error"),
        }
    if kind == "pick":
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "status": res.get("status"),
            "out": str(out_path),
            "winner_label": res.get("winner_label"),
            "winner_binary_sha256": res.get("winner_binary_sha256"),
            "workload_digest": res.get("workload_digest"),
            "cache_written": bool(res.get("cache_written", False)),
            "errors": res.get("errors") or [],
        }
    if kind == "analyze-trace":
        hs = [
            {
                "rank": h.get("rank"),
                "kernel": h.get("kernel"),
                "app_e2e_share_pct": h.get("app_e2e_share_pct"),
                "gpu_span_share_pct": h.get("gpu_span_share_pct"),
                "matched": bool((h.get("source_matches") or {}).get("matched")),
            }
            for h in (res.get("hotspots") or [])[:10]
            if isinstance(h, dict)
        ]
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "out": str(out_path),
            "arch": res.get("arch"),
            "chip": res.get("chip"),
            "share_scope": res.get("share_scope"),
            "hotspot_count": res.get("hotspot_count"),
            "matched_hotspot_count": res.get("matched_hotspot_count"),
            "top_hotspots": hs,
        }
    if kind == "llmprobe":
        ps = res.get("primary_stats") if isinstance(res.get("primary_stats"), dict) else {}
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "status": res.get("status"),
            "mode": res.get("mode"),
            "out": str(out_path),
            "primary_metric": res.get("primary_metric"),
            "blocks": res.get("blocks"),
            "geom_speedup_pct": ps.get("geom_speedup_pct"),
            "holm_significant": ps.get("holm_significant"),
            "errors": res.get("errors") or [],
        }
    return {"schema": res.get("schema"), "ok": bool(res.get("ok")), "out": str(out_path)}


def _cmd_chip_info(args: argparse.Namespace) -> int:
    if args.brief and args.full:
        _emit_error("Cannot pass both --brief and --full to chip-info.")
        return 1
    # Validate unsupported/ambiguous --chip first so it continues to exit 2 cleanly via main()
    if args.chip is not None:
        resolve_chip_profile(args.chip)
    try:
        validate_chip_arch(args.chip, args.arch)
    except ValueError as exc:
        _emit_error(str(exc))
        return 1

    cuda_query_cmd = [args.cuda_query_bin, "--device-info"] if args.cuda_query_bin else None
    use_brief = bool(args.brief and not args.full)
    res = build_chip_info(
        chip=args.chip,
        arch=args.arch,
        list_all=args.list_all,
        brief=use_brief,
        live=args.live,
        cuda_query_cmd=cuda_query_cmd,
    )
    _emit_json(res)
    return 0


def _cmd_toolchain(args: argparse.Namespace) -> int:
    try:
        pair = validate_compare_args(args.compare_parent, args.compare_candidate)
    except ValueError as exc:
        _emit_error(str(exc))
        return 1
    if pair is not None:
        try:
            res = compare_toolchain_receipts(
                args.compare_parent,
                args.compare_candidate,
                allow_mismatch=args.allow_mismatch,
            )
        except (ValueError, FileNotFoundError) as exc:
            _emit_error(str(exc))
            return 1
        _emit_json(res)
        return 0 if res["ok"] else 2
    res = detect_toolchain(sm_arch=args.arch)
    _emit_json(res)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    res = analyze_file(
        args.input,
        arch=args.arch,
        block_threads=args.block_threads,
        dynamic_smem_bytes=args.dynamic_smem,
        kernel_filter=args.kernel,
        include_dirs=args.include_dir,
        defines=args.define,
        extra_nvcc_flags=args.nvcc_flag,
        sass_file=args.sass_file,
        ptx_file=args.ptx_file,
        ptxas_log=args.ptxas_log,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("analyze", res, args.out))
    else:
        _emit_json(res)
    return 0 if res.get("ok") else 2


def _cmd_profile(args: argparse.Namespace) -> int:
    cmd = list(args.cmd) if args.cmd else None
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    fallback_cmd = shlex.split(args.fallback_cmd) if args.fallback_cmd else None
    res = run_profile(
        ncu_csv_path=args.ncu_csv,
        nsys_csv_path=args.nsys_csv,
        nsys_sqlite_path=args.nsys_sqlite,
        app_wall_ms=args.app_wall_ms,
        app_wall_receipt_path=args.app_wall_receipt,
        emit_wall_receipt_path=args.emit_wall_receipt,
        keep_sqlite_path=args.keep_sqlite,
        child_device_uuid=args.child_device_uuid,
        child_workload=args.child_workload,
        child_iters=args.child_iters,
        child_binary_sha256=args.child_binary_sha256,
        cmd=cmd,
        fallback_cmd=fallback_cmd,
        kernel_filter=args.kernel,
        launch_skip=args.launch_skip,
        launch_count=args.launch_count,
        chip=args.chip,
        ideal_bytes=args.ideal_bytes,
        top_n=args.top_n,
        ncu_path=args.ncu,
        nsys_path=args.nsys,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("profile", res, args.out))
    else:
        _emit_json(res)
    return 0 if res.get("ok") else 1


def _cmd_capture(args: argparse.Namespace) -> int:
    if args.build_hook_so:
        res = compile_capture_hook_so(args.build_hook_so)
        _emit_json(res)
        return 0 if res["ok"] else 2
    if args.from_nsys_sqlite:
        res = capture_from_nsys_sqlite(
            args.from_nsys_sqlite,
            engine=args.engine,
            kernel_filter=args.kernel,
            out_path=args.out,
        )
        _emit_json(_summarize_for_out("capture", res, args.out) if args.out else res)
        return 0 if res["ok"] else 1
    if args.from_jsonl:
        res = capture_from_jsonl_file(
            args.from_jsonl,
            engine=args.engine,
            kernel_filter=args.kernel,
            out_path=args.out,
        )
        _emit_json(_summarize_for_out("capture", res, args.out) if args.out else res)
        return 0 if res["ok"] else 1
    if args.from_nsys:
        res = capture_from_nsys_csv(
            args.from_nsys,
            engine=args.engine,
            kernel_filter=args.kernel,
            out_path=args.out,
        )
        _emit_json(_summarize_for_out("capture", res, args.out) if args.out else res)
        return 0 if res["ok"] else 1
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(
            "capture requires --from-nsys-sqlite, --from-jsonl, --from-nsys, --build-hook-so, or a command after --",
            file=sys.stderr,
        )
        return 2
    res = capture_from_command(
        cmd,
        engine=args.engine,
        kernel_filter=args.kernel,
        ld_preload=args.ld_preload,
        out_path=args.out,
    )
    _emit_json(_summarize_for_out("capture", res, args.out) if args.out else res)
    return 0 if res["ok"] else 1


def _cmd_replay(args: argparse.Namespace) -> int:
    tmpl = list(args.replay_cmd or [])
    if tmpl and tmpl[0] == "--":
        tmpl = tmpl[1:]
    if not tmpl:
        print("replay requires a command template after --", file=sys.stderr)
        return 2
    res = replay_capture(
        args.capture_json,
        replay_cmd_template=tmpl,
        kernel_filter=args.kernel,
        shape_id_filter=args.shape_id,
        smem_filter=args.smem,
        max_shapes=args.max_shapes,
        require_json_verification=not args.allow_unverified,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("replay", res, args.out))
    else:
        _emit_json(res)
    return 0 if res["ok"] else 1


def _parse_dim3_csv(raw: str | None, flag: str) -> list[int] | None:
    if raw is None:
        return None
    sep = "x" if ("x" in str(raw).lower() and "," not in str(raw)) else ","
    parts = [p.strip() for p in str(raw).lower().split(sep) if p.strip()]
    if len(parts) != 3 or not all(p.isdigit() and int(p) >= 1 for p in parts):
        raise ValueError(f"{flag} must be 3 positive integers (e.g. '4352,1,1' or '4352x1x1'), got {raw!r}")
    return [int(p) for p in parts]


def _parse_required_geometry(raw: str) -> dict[str, Any]:
    """Parse `--required-geometry grid=4352x1x1,block=32x4x1,smem=0,calls=3003,role=target`."""
    out: dict[str, Any] = {"role": "target"}
    for part in [p.strip() for p in str(raw).split(",") if p.strip()]:
        if "=" not in part:
            raise ValueError(f"--required-geometry token missing '=': {part!r}")
        k, v = [x.strip() for x in part.split("=", 1)]
        kl = k.lower()
        if kl in ("grid", "block"):
            out[kl] = _parse_dim3_csv(v, f"--required-geometry {kl}")
        elif kl in ("smem", "dynamic_smem"):
            if not v.isdigit():
                raise ValueError(f"--required-geometry smem must be non-negative int, got {v!r}")
            out["smem"] = int(v)
        elif kl == "calls":
            if not v.isdigit() or int(v) <= 0:
                raise ValueError(f"--required-geometry calls must be positive int, got {v!r}")
            out["calls"] = int(v)
        elif kl == "role":
            rl = v.lower()
            if rl not in ("target", "companion"):
                raise ValueError(f"--required-geometry role must be 'target' or 'companion', got {v!r}")
            out["role"] = rl
        else:
            raise ValueError(f"Unknown --required-geometry key: {k!r}")
    if "grid" not in out or "block" not in out or "smem" not in out or "calls" not in out:
        raise ValueError(
            f"--required-geometry requires grid, block, smem, and calls (e.g. grid=4352x1x1,block=32x4x1,smem=0,calls=3003,role=target), got {raw!r}"
        )
    return out


def _cmd_dossier(args: argparse.Namespace) -> int:
    analysis = json.loads(Path(args.analysis_json).read_text(encoding="utf-8")) if args.analysis_json else None
    profile = json.loads(Path(args.profile_json).read_text(encoding="utf-8")) if args.profile_json else None
    req_geoms = [_parse_required_geometry(g) for g in (args.required_geometry or [])]
    res = build_dossier(
        kernel_name=args.kernel,
        arch=args.arch,
        chip=args.chip,
        analysis=analysis,
        profile=profile,
        source_path=args.source,
        sol_bw_pct=args.sol_bw_pct,
        sol_memory_pct=args.sol_memory_pct,
        sol_compute_pct=args.sol_compute_pct,
        e2e_share_pct=args.e2e_share_pct,
        overlap_ratio=args.overlap_ratio,
        grid_ctas=args.grid_ctas,
        host_gap_pct=args.host_gap_pct,
        world_model_path=args.world_model,
        hypothesis=args.hypothesis,
        hypothesis_class=args.hypothesis_class,
        sol_headroom_strict=args.strict_sol_headroom,
        require_same_run_e2e=args.require_same_run_e2e,
        ncu_launch_id=args.ncu_launch_id,
        diagnostic_manual_override=args.diagnostic_manual_override,
        target_grid=_parse_dim3_csv(args.target_grid, "--target-grid"),
        target_block=_parse_dim3_csv(args.target_block, "--target-block"),
        target_smem=args.target_smem,
        target_calls=args.target_calls,
        required_geometries=req_geoms or None,
        max_bytes=args.max_bytes,
    )
    # --force may print/write diagnostics even when blocked, but NEVER authorizes exit code 0!
    if args.out and (res["ok"] or args.force):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(res["markdown"], encoding="utf-8")
    if args.json_out and (res["ok"] or args.force):
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.as_json:
        _emit_json(res)
    elif res["ok"] or args.force:
        sys.stdout.write(res["markdown"])
    else:
        _emit_json(res)
    return 0 if res["ok"] else 3


def _cmd_world_model(args: argparse.Namespace) -> int:
    if args.wm_cmd == "add":
        analysis = json.loads(Path(args.analysis_json).read_text(encoding="utf-8")) if args.analysis_json else None
        profile = json.loads(Path(args.profile_json).read_text(encoding="utf-8")) if args.profile_json else None
        dossier_obj = json.loads(Path(args.dossier_json).read_text(encoding="utf-8")) if args.dossier_json else None
        wm = record_attempt(
            args.file,
            target=args.target,
            attempt_id=args.id,
            kind=args.kind,
            hypothesis=args.hypothesis,
            status=args.status,
            arch=args.arch,
            delta=args.delta,
            why=args.why,
            analysis=analysis,
            profile=profile,
            dossier=dossier_obj,
        )
        recorded_entry = wm["attempts"][-1] if wm.get("attempts") else {}
        recorded_ct = str(recorded_entry.get("canonical_target") or wm.get("canonical_target") or "")
        rec_aliases = recorded_entry.get("proven_aliases") or []
        res_wm = _resolve_query_against_sources(wm, recorded_ct, extra_aliases=rec_aliases)
        _emit_json({
            "file": str(args.file),
            "target": wm["target"],
            "canonical_target": recorded_ct,
            "attempts": len(wm["attempts"]),
            "failed_structural_attempts": (
                None
                if res_wm["is_ambiguous"]
                else count_failed_structural_attempts(
                    wm,
                    target=res_wm["resolved_target"],
                    proven_aliases=sorted(res_wm["group_aliases"]),
                    verified_spellings=sorted(res_wm["verified_spellings"]),
                    include_bare_head=bool(res_wm["include_head_match"]),
                )
            ),
        })
        return 0
    wm = load_world_model(args.file, allow_create=False)
    _emit_json(wm)
    return 0


def _cmd_diff_test(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    res = run_diff_test(spec, out_path=args.out)
    _emit_json(_summarize_for_out("diff-test", res, args.out) if args.out else res)
    return 0 if res["ok"] else 2


def _cmd_pick(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    res = run_pick(
        spec,
        diff_receipt=args.diff_receipt,
        rounds=args.rounds,
        warmup=args.warmup,
        l2_flush_mib=args.l2_flush_mib,
        max_clock_drift_pct=args.max_clock_drift_pct,
        max_power_drift_pct=args.max_power_drift_pct,
        max_temp_drift_c=args.max_temp_drift_c,
        max_temp_c=args.max_temp_c,
        max_timing_drift_pct=args.max_timing_drift_pct,
        min_speedup_pct=args.min_speedup_pct,
        cache_path=args.cache,
        write_cache=not args.no_cache,
        require_raw_telemetry=args.require_raw_telemetry,
        auto_telemetry=args.auto_telemetry,
        rotate_schedule=args.rotate_schedule,
        check_gpu_preflight=args.preflight_gpu,
        gpu_lock_path=args.gpu_lock_path,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("pick", res, args.out))
    else:
        _emit_json(res)
    return 0 if res["ok"] else 2


def _cmd_read_pick(args: argparse.Namespace) -> int:
    spec_obj = json.loads(Path(args.spec).read_text(encoding="utf-8")) if args.spec else None
    entry = read_pick(
        spec_id=args.spec_id,
        sm_arch=args.sm,
        workload_digest=args.workload_digest,
        expected_winner_sha256=args.expected_sha256,
        manifest_sha256=args.manifest_sha256,
        spec=spec_obj,
        expected_device_name=args.device_name,
        cache_path=args.cache,
    )
    _emit_json({"found": entry is not None, "entry": entry})
    return 0 if entry is not None else 1


def _cmd_worker_status(args: argparse.Namespace) -> int:
    res = check_gpu_status(
        device_index=args.device_index,
        device_uuid=args.device_uuid,
        lock_path=args.lock_path,
        max_util_pct=args.max_util_pct,
    )
    _emit_json(res)
    return 0 if res.get("safe_to_benchmark") else 2


def _cmd_analyze_trace(args: argparse.Namespace) -> int:
    res = analyze_trace(
        profile_json_path=args.profile_json,
        nsys_sqlite_path=args.nsys_sqlite,
        nsys_csv_path=args.nsys_csv,
        source_root=args.source_root,
        top_n=args.top_n,
        min_share_pct=args.min_share_pct,
        arch=args.arch,
        chip=args.chip,
        world_model_path=args.world_model,
        app_wall_ms=args.app_wall_ms,
        app_wall_receipt_path=args.app_wall_receipt,
        out_path=args.out,
    )
    _emit_json(_summarize_for_out("analyze-trace", res, args.out) if args.out else res)
    return 0 if res.get("ok") else 1


def _load_llmprobe_prompts(
    cli_prompts: Sequence[Sequence[str]] | None,
    prompts_file: str | None,
) -> list[str] | None:
    collected: list[str] = []
    if cli_prompts:
        for group in cli_prompts:
            if isinstance(group, str):
                if group.strip():
                    collected.append(group)
            else:
                for p in group:
                    if str(p).strip():
                        collected.append(str(p))
    if prompts_file:
        p = Path(prompts_file)
        if not p.is_file():
            raise FileNotFoundError(f"Prompts file not found: {p}")
        raw = p.read_text(encoding="utf-8")
        stripped = raw.strip()
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
                raise ValueError(f"JSON prompts file {p} must be a list of strings")
            collected.extend(x for x in parsed if x.strip())
        else:
            collected.extend(ln.strip() for ln in raw.splitlines() if ln.strip())
    return collected if collected else None


def _cmd_llmprobe(args: argparse.Namespace) -> int:
    prompts = _load_llmprobe_prompts(args.prompts, args.prompts_file)
    res = run_llmprobe(
        baseline_url=args.baseline_url,
        candidate_url=args.candidate_url,
        baseline_cmd=args.baseline_cmd,
        candidate_cmd=args.candidate_cmd,
        model=args.model,
        baseline_model=args.baseline_model,
        candidate_model=args.candidate_model,
        prompts=prompts,
        warmup=args.warmup,
        blocks=args.blocks,
        rotate_schedule=args.rotate_schedule,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        primary_metric=args.primary_metric,
        alpha=args.alpha,
        min_speedup_pct=args.min_speedup_pct,
        require_exact_output_match=args.require_exact_output_match,
        check_gpu_preflight=args.preflight_gpu,
        gpu_lock_path=args.gpu_lock_path,
        collect_telemetry=args.auto_telemetry,
        device_uuid=args.device_uuid,
        device_index=args.device_index,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("llmprobe", res, args.out))
    else:
        _emit_json(res)
    return 0 if res.get("ok") else 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cuda-xray",
        description="CUDA X-Ray: offline compiler forensics, Nsight profiling, hotspot tracing, diff-testing, ABBA picking, and E2E engine benchmarking.",
    )
    ap.add_argument("--version", action="version", version=f"cuda-xray {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # worker-status
    p_ws = sub.add_parser("worker-status", help="Check GPU contention, active compute processes, and benchmark lockfile status")
    p_ws.add_argument("--device-index", type=int, default=None, help="Target GPU PCI index")
    p_ws.add_argument("--device-uuid", default=None, help="Target GPU UUID")
    p_ws.add_argument("--lock-path", default=None, help="Optional GPU lockfile path")
    p_ws.add_argument("--max-util-pct", type=float, default=15.0, help="Maximum idle GPU utilization threshold in percent (default: 15.0)")
    p_ws.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_ws.set_defaults(func=_cmd_worker_status)

    # chip-info
    p_ci = sub.add_parser("chip-info", help="Show curated reference GPU specs and optional separate live query")
    p_ci.add_argument(
        "--chip",
        default=None,
        help="Exact curated SKU key or unambiguous display name (e.g. rtx_5090, rtx_pro_5000_blackwell_72gb, rtx_pro_6000_blackwell_workstation, gb10)",
    )
    p_ci.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (v0.1.0 supports sm_86, sm_89, sm_120/120a, sm_121/121a only)")
    p_ci.add_argument("--list", action="store_true", dest="list_all", help="List all supported curated architectures and chips")
    p_ci.add_argument("--brief", action="store_true", help="Emit compact context-safe summary (<5 KB)")
    p_ci.add_argument("--full", action="store_true", help="Emit full curated catalog/SKU provenance JSON")
    p_ci.add_argument("--live", action="store_true", help="Also run separate live nvidia-smi / CUDA device query")
    p_ci.add_argument("--cuda-query-bin", default=None, help="Optional compiled cuda_xray_runner / cuda_generic_runner binary for live CUDA query")
    p_ci.set_defaults(func=_cmd_chip_info)

    # toolchain
    p_tc = sub.add_parser("toolchain", help="Inspect discovered CUDA/Nsight tools or compare A/B toolchains")
    p_tc.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (v0.1.0 supports sm_86, sm_89, sm_120/120a, sm_121/121a only)")
    p_tc.add_argument("--compare-parent", default=None)
    p_tc.add_argument("--compare-candidate", default=None)
    p_tc.add_argument("--allow-mismatch", action="store_true")
    p_tc.set_defaults(func=_cmd_toolchain)

    # analyze
    p_an = sub.add_parser("analyze", help="Offline compiler/SASS/PTX analysis for .cu, .ptx, or .cubin")
    p_an.add_argument("input", help="Path to .cu, .ptx, or .cubin file")
    p_an.add_argument("--arch", default="sm_120", choices=TARGET_ARCHS)
    p_an.add_argument("--block-threads", type=int, default=256)
    p_an.add_argument("--dynamic-smem", type=int, default=0)
    p_an.add_argument("--kernel", default=None, help="Regex filter for kernel names")
    p_an.add_argument("-I", "--include-dir", action="append", default=[])
    p_an.add_argument("-D", "--define", action="append", default=[])
    p_an.add_argument("--nvcc-flag", action="append", default=[])
    p_an.add_argument("--sass-file", default=None, help="Pre-dumped SASS text file")
    p_an.add_argument("--ptx-file", default=None, help="Pre-dumped PTX text file")
    p_an.add_argument("--ptxas-log", default=None, help="Pre-saved ptxas -v log")
    p_an.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_an.set_defaults(func=_cmd_analyze)

    # profile
    p_pr = sub.add_parser("profile", help="Profile via Nsight Compute/Systems or parse logs with explicit ERR_NVGPUCTRPERM fallback")
    p_pr.add_argument("--ncu-csv", default=None)
    p_pr.add_argument("--nsys-csv", default=None)
    p_pr.add_argument("--nsys-sqlite", default=None, help="Ingest Nsight Systems exported .sqlite directly (mangled + demangled + geometry linkage)")
    p_pr.add_argument("--app-wall-ms", type=float, default=None, help="Verified same-run whole-application wall time in ms (including startup/host work) for app E2E share")
    p_pr.add_argument("--app-wall-receipt", default=None, help="Verified external profiled-workload wall receipt JSON (cuda-xray-app-wall-receipt/1) tied to SQLite PID/UUID/window")
    p_pr.add_argument("--emit-wall-receipt", default=None, help="Emit verified external profiled-workload wall receipt JSON (cuda-xray-app-wall-receipt/1) during live profiling")
    p_pr.add_argument("--keep-sqlite", default=None, help="Preserve Nsight Systems .sqlite export at this path during live profiling")
    p_pr.add_argument("--child-device-uuid", default=None, help="Optional explicit GPU UUID for emitted wall receipt")
    p_pr.add_argument("--child-workload", default=None, help="Optional workload label for emitted wall receipt")
    p_pr.add_argument("--child-iters", type=int, default=1, help="Iteration count recorded in emitted wall receipt (default: 1)")
    p_pr.add_argument("--child-binary-sha256", default=None, help="Optional explicit child binary SHA-256 for emitted wall receipt")
    p_pr.add_argument("--kernel", default=None)
    p_pr.add_argument("--launch-skip", type=int, default=0, help="Number of Nsight Compute launches to skip (default: 0)")
    p_pr.add_argument("--launch-count", type=int, default=10, help="Max Nsight Compute launches to profile (default: 10; 0 = unbounded)")
    p_pr.add_argument("--chip", default=None)
    p_pr.add_argument("--ideal-bytes", type=float, default=None)
    p_pr.add_argument("--top-n", type=int, default=10)
    p_pr.add_argument("--ncu", default=None)
    p_pr.add_argument("--nsys", default=None)
    p_pr.add_argument("--fallback-cmd", default=None, help="Explicit CUDA-events timing adapter command on ERR_NVGPUCTRPERM")
    p_pr.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_pr.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to profile (after --)")
    p_pr.set_defaults(func=_cmd_profile)

    # analyze-trace
    p_at = sub.add_parser("analyze-trace", help="Rank top-N GPU hotspots from a profile or Nsight trace and map them to .cu/.ptx/.cubin source")
    p_at.add_argument("--profile", "--profile-json", dest="profile_json", default=None, help="Path to cuda-xray-profile/1 JSON report")
    p_at.add_argument("--nsys-sqlite", default=None, help="Path to Nsight Systems exported .sqlite")
    p_at.add_argument("--nsys-csv", default=None, help="Path to Nsight Systems cuda_gpu_trace CSV")
    p_at.add_argument("--source-root", "--src-dir", dest="source_root", default=None, help="Directory or file root to search for matching .cu/.ptx/.cubin files")
    p_at.add_argument("--top-n", type=int, default=10, help="Max hotspots to report (default: 10)")
    p_at.add_argument("--min-share-pct", type=float, default=0.0, help="Minimum share percent filter (default: 0.0)")
    p_at.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture")
    p_at.add_argument("--chip", default=None, help="Target curated GPU SKU")
    p_at.add_argument("--world-model", default=None, help="World-model path to embed in suggested dossier commands")
    p_at.add_argument("--app-wall-ms", type=float, default=None, help="Optional verified app wall time in ms (for --nsys-sqlite)")
    p_at.add_argument("--app-wall-receipt", default=None, help="Optional verified wall receipt JSON (for --nsys-sqlite)")
    p_at.add_argument("--out", default=None, help="Write full JSON trace map to file and print concise summary to stdout")
    p_at.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_at.set_defaults(func=_cmd_analyze_trace)

    # capture
    p_cap = sub.add_parser("capture", help="Capture launch shapes from Nsight Systems SQLite/CSV, JSONL, or arbitrary engines")
    p_cap.add_argument("--engine", default="arbitrary")
    p_cap.add_argument("--kernel", default=None)
    p_cap.add_argument("--from-nsys-sqlite", default=None, help="Ingest Nsight Systems exported .sqlite directly (preferred over LD_PRELOAD)")
    p_cap.add_argument("--from-jsonl", default=None)
    p_cap.add_argument("--from-nsys", default=None, help="Ingest nsys stats --report cuda_gpu_trace --format csv export")
    p_cap.add_argument("--ld-preload", default=None)
    p_cap.add_argument("--build-hook-so", default=None, help="Compile LD_PRELOAD capture hook shared object to path")
    p_cap.add_argument("--out", default=None, help="Write full JSON manifest to file and print concise summary to stdout")
    p_cap.add_argument("cmd", nargs=argparse.REMAINDER)
    p_cap.set_defaults(func=_cmd_capture)

    # replay
    p_rep = sub.add_parser("replay", help="Replay validated captured shapes through an arbitrary engine command template")
    p_rep.add_argument("capture_json", help="Path to cuda-xray-capture/1 manifest")
    p_rep.add_argument("--kernel", default=None)
    p_rep.add_argument("--shape-id", default=None, help="Optional exact shape_id filter")
    p_rep.add_argument("--smem", type=int, default=None, help="Optional dynamic shared_mem_bytes filter")
    p_rep.add_argument("--max-shapes", type=int, default=None)
    p_rep.add_argument("--allow-unverified", action="store_true", help="Treat exit-0 without JSON {\"ok\": true} as pass (still marks verified=false)")
    p_rep.add_argument("--out", default=None, help="Write full JSON replay report to file and print concise summary to stdout")
    p_rep.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_rep.add_argument("replay_cmd", nargs="*", help="Command template after --")
    p_rep.set_defaults(func=_cmd_replay)

    # dossier
    p_dos = sub.add_parser("dossier", help="Build strict <15 KB kernel optimization dossier with hard pre-gate and persistent cap")
    p_dos.add_argument("--kernel", required=True)
    p_dos.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (derived from --chip when omitted; fails closed on conflict)")
    p_dos.add_argument("--chip", default=None)
    p_dos.add_argument("--source", default=None)
    p_dos.add_argument("--analysis-json", default=None)
    p_dos.add_argument("--profile-json", default=None)
    p_dos.add_argument("--sol-bw-pct", type=float, default=None)
    p_dos.add_argument("--sol-memory-pct", type=float, default=None)
    p_dos.add_argument("--sol-compute-pct", type=float, default=None)
    p_dos.add_argument("--e2e-share-pct", type=float, default=None)
    p_dos.add_argument("--overlap-ratio", type=float, default=None)
    p_dos.add_argument("--grid-ctas", type=int, default=None)
    p_dos.add_argument("--host-gap-pct", type=float, default=None)
    p_dos.add_argument("--world-model", required=True, help="Required persistent world-model JSON path (enforces hard 2-attempt cap)")
    p_dos.add_argument("--hypothesis", default="")
    p_dos.add_argument("--hypothesis-class", default="structural", choices=("structural", "byte_volume", "algorithmic", "fusion"))
    p_dos.add_argument("--strict-sol-headroom", action="store_true", help="Require strict >15%% SOL headroom (campaign policy) instead of general >=15%% threshold")
    p_dos.add_argument("--require-same-run-e2e", action="store_true", help="Require verified same-run SQLite whole-application E2E share with bound external wall receipt (rejects manual overrides and bare denominators)")
    p_dos.add_argument("--ncu-launch-id", default=None, help="Select a specific Nsight Compute launch ID when a kernel has repeated launches")
    p_dos.add_argument(
        "--diagnostic-manual-override",
        action="store_true",
        help="Allow manual --sol-*/--e2e-share-pct overrides for non-authorizing diagnostic dossiers only (always marks authorized=false)",
    )
    p_dos.add_argument("--target-grid", default=None, help="Target geometry grid X,Y,Z for exclusive >=2%% geometry gate")
    p_dos.add_argument("--target-block", default=None, help="Target geometry block X,Y,Z for exclusive >=2%% geometry gate")
    p_dos.add_argument("--target-smem", type=int, default=None, help="Target geometry dynamic SMEM bytes for exclusive >=2%% geometry gate")
    p_dos.add_argument("--target-calls", type=int, default=None, help="Target geometry exact call count for exclusive >=2%% geometry gate")
    p_dos.add_argument(
        "--required-geometry",
        action="append",
        default=[],
        help="Repeatable required geometry check: grid=4352x1x1,block=32x4x1,smem=0,calls=3003,role=target|companion",
    )
    p_dos.add_argument("--max-bytes", type=int, default=STRICT_MAX_DOSSIER_BYTES)
    p_dos.add_argument("--out", default=None)
    p_dos.add_argument("--json-out", default=None)
    p_dos.add_argument("--json", action="store_true", dest="as_json")
    p_dos.add_argument("--force", action="store_true", help="Emit diagnostic markdown/files even when blocked (still exits 3)")
    p_dos.set_defaults(func=_cmd_dossier)

    # world-model
    p_wm = sub.add_parser("world-model", help="Manage persistent attempt world-model JSON (enforces hard 2-attempt cap)")
    wm_sub = p_wm.add_subparsers(dest="wm_cmd", required=True)
    p_wadd = wm_sub.add_parser("add", help="Record an optimization attempt")
    p_wadd.add_argument("--file", required=True)
    p_wadd.add_argument("--target", required=True)
    p_wadd.add_argument("--id", required=True)
    p_wadd.add_argument("--kind", required=True, choices=("structural", "param", "byte_volume", "algorithmic", "fusion"))
    p_wadd.add_argument("--hypothesis", required=True)
    p_wadd.add_argument("--status", required=True, choices=("KEEP", "REJECT", "FAIL", "FAILED", "REVERT", "CONDITIONAL", "PENDING"))
    p_wadd.add_argument("--arch", default="")
    p_wadd.add_argument("--delta", default="")
    p_wadd.add_argument("--why", default="")
    p_wadd.add_argument("--analysis-json", default=None, help="Optional analyze.json to resolve full kernel identity")
    p_wadd.add_argument("--profile-json", default=None, help="Optional profile.json to resolve full kernel identity & aliases")
    p_wadd.add_argument("--dossier-json", default=None, help="Optional dossier JSON to bind attempt to resolved canonical_kernel")
    p_wshow = wm_sub.add_parser("show", help="Show world-model JSON")
    p_wshow.add_argument("--file", required=True)
    p_wm.set_defaults(func=_cmd_world_model)

    # diff-test
    p_dt = sub.add_parser("diff-test", help="Mandatory deployment + aligned + odd-tail differential test with dual-side canaries")
    p_dt.add_argument("--spec", required=True, help="Path to diff-test spec JSON")
    p_dt.add_argument("--out", default=None, help="Write diff-test integrity receipt JSON (unkeyed SHA-256 manifest checksum)")
    p_dt.set_defaults(func=_cmd_diff_test)

    # pick
    p_pk = sub.add_parser("pick", help="Warm palindromic ABBA variant picker with cold-L2 flush, telemetry & drift guard")
    p_pk.add_argument("--spec", required=True)
    p_pk.add_argument("--diff-receipt", required=True, help="Path to verified diff-test receipt JSON")
    p_pk.add_argument("--rounds", type=int, default=3)
    p_pk.add_argument("--warmup", type=int, default=2)
    p_pk.add_argument("--l2-flush-mib", type=int, default=None)
    p_pk.add_argument("--max-clock-drift-pct", type=float, default=2.0)
    p_pk.add_argument("--max-power-drift-pct", type=float, default=10.0)
    p_pk.add_argument("--max-temp-drift-c", type=float, default=5.0)
    p_pk.add_argument("--max-temp-c", type=float, default=85.0)
    p_pk.add_argument("--max-timing-drift-pct", type=float, default=2.0)
    p_pk.add_argument("--min-speedup-pct", type=float, default=0.0)
    p_pk.add_argument("--cache", default=None)
    p_pk.add_argument("--no-cache", action="store_true")
    p_pk.add_argument("--require-raw-telemetry", action="store_true", help="Require non-empty validated raw telemetry_samples and binary_sha256 on every timed slot")
    p_pk.add_argument("--auto-telemetry", action="store_true", help="Automatically collect in-window GPU telemetry via NVML or persistent nvidia-smi")
    p_pk.add_argument("--rotate-schedule", action="store_true", help="Rotate palindromic ABBA schedule ordering across rounds")
    p_pk.add_argument("--preflight-gpu", action="store_true", help="Run GPU contention and lockfile preflight before timing")
    p_pk.add_argument("--gpu-lock-path", default=None, help="Optional GPU lockfile path for benchmark coordination")
    p_pk.add_argument("--out", default=None, help="Write full JSON result to file and print concise summary to stdout")
    p_pk.set_defaults(func=_cmd_pick)

    # read-pick
    p_rp = sub.add_parser("read-pick", help="Query persistent per-SM pick.json winner (requires manifest/spec, workload digest, and binary SHA-256)")
    p_rp.add_argument("--spec-id", required=True)
    p_rp.add_argument("--sm", required=True, choices=TARGET_ARCHS)
    p_rp.add_argument("--workload-digest", required=True)
    p_rp.add_argument("--expected-sha256", required=True)
    p_rp.add_argument("--manifest-sha256", default=None)
    p_rp.add_argument("--spec", default=None, help="Optional spec JSON to compute canonical manifest_sha256")
    p_rp.add_argument("--device-name", default=None)
    p_rp.add_argument("--cache", default=None)
    p_rp.set_defaults(func=_cmd_read_pick)

    # llmprobe (alias: engine-benchmark)
    p_lp = sub.add_parser(
        "llmprobe",
        aliases=["engine-benchmark"],
        help="End-to-end served-engine ABBA benchmark over OpenAI HTTP SSE or local CLI commands",
    )
    p_lp.add_argument("--baseline-url", default=None, help="Baseline OpenAI-compatible /v1/chat/completions URL")
    p_lp.add_argument("--candidate-url", default=None, help="Candidate OpenAI-compatible /v1/chat/completions URL")
    p_lp.add_argument("--baseline-cmd", default=None, help="Baseline CLI benchmark command (e.g. llama-bench)")
    p_lp.add_argument("--candidate-cmd", default=None, help="Candidate CLI benchmark command")
    p_lp.add_argument("--model", default="default", help="Model name for HTTP endpoints (default: 'default')")
    p_lp.add_argument("--baseline-model", default=None, help="Optional baseline-specific model name override")
    p_lp.add_argument("--candidate-model", default=None, help="Optional candidate-specific model name override")
    p_lp.add_argument("--prompts", action="append", nargs="+", default=None, help="One or more evaluation prompts")
    p_lp.add_argument("--prompts-file", default=None, help="File containing prompts (JSON list of strings or one prompt per line)")
    p_lp.add_argument("--warmup", type=int, default=1, help="Warmup iterations per arm (default: 1)")
    p_lp.add_argument("--blocks", "--rounds", dest="blocks", type=int, default=3, help="Number of ABBA blocks/rounds (default: 3, min: 2)")
    p_lp.add_argument("--rotate-schedule", action="store_true", help="Rotate palindromic ABBA schedule across blocks")
    p_lp.add_argument("--max-tokens", type=int, default=64, help="Max tokens per HTTP request (default: 64)")
    p_lp.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p_lp.add_argument("--seed", type=int, default=42, help="Deterministic seed for HTTP requests (default: 42)")
    p_lp.add_argument("--primary-metric", default="auto", choices=("auto", "decode_tok_s", "ttft_ms", "wall_ms"), help="Primary metric for significance decision (default: auto)")
    p_lp.add_argument("--alpha", type=float, default=0.05, help="Significance level alpha (default: 0.05)")
    p_lp.add_argument("--min-speedup-pct", type=float, default=0.0, help="Minimum speedup percent required (default: 0.0)")
    p_lp.add_argument("--require-exact-output-match", action="store_true", help="Fail if candidate outputs differ from baseline outputs")
    p_lp.add_argument("--preflight-gpu", action="store_true", help="Run GPU contention and lockfile preflight before timing")
    p_lp.add_argument("--gpu-lock-path", default=None, help="Optional GPU lockfile path for benchmark coordination")
    p_lp.add_argument("--auto-telemetry", action="store_true", help="Collect in-window GPU telemetry during ABBA blocks")
    p_lp.add_argument("--device-uuid", default=None, help="Optional target GPU UUID for preflight/telemetry")
    p_lp.add_argument("--device-index", type=int, default=None, help="Optional target GPU PCI index for preflight/telemetry")
    p_lp.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_lp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_lp.set_defaults(func=_cmd_llmprobe)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        _emit_error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
