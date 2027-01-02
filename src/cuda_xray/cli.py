"""Command-line interface (`cuda-xray`) for CUDA X-Ray."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shlex
import sys
from typing import Any, Sequence

from . import __version__
from .ablate import (
    VALID_DESIGNS as ABLATE_VALID_DESIGNS,
    VALID_DIRECTIONS as ABLATE_VALID_DIRECTIONS,
    analyze_ablation,
    emit_toggle_header,
    plan_ablation,
    run_ablation,
)
from .agent_workflow import (
    run_check,
    run_dev_check,
    run_graduate,
    run_next,
)
from .analyzer import analyze_file
from .arch_check import check_arch_portability
from .pdl_audit import audit_pdl_overlap
from .ptxas_diff import diff_ptxas_logs, diff_ptxas_toolchains
from .bench_kernel import (
    generate_bench_scaffold,
    parse_shapes_spec,
    run_bench_kernel,
    run_bench_kernel_graduate,
)
from .build_fast import run_build_fast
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
from .comm_analyzer import (
    DEFAULT_COMM_NVTX_REGEX,
    DEFAULT_MAX_SKEW_US,
    analyze_comm,
)
from .diff_tester import run_diff_test
from .doctor import run_doctor
from .methodology import CLI_PARITY_MODES, DEFAULT_MAX_KL, DEFAULT_PARITY_MODE
from .dossier import (
    ALLOWED_HYPOTHESIS_CLASSES,
    STRICT_MAX_DOSSIER_BYTES,
    VALID_ATTEMPT_KINDS,
    _resolve_query_against_sources,
    build_dossier,
    count_failed_structural_attempts,
    load_world_model,
    record_attempt,
)
from .evolution import (
    PROMPT_MODES,
    build_evolution_prompt,
    format_grid_text,
    inspect_grid,
    record_candidate,
)
from .experience import (
    VALID_BOTTLENECKS,
    VALID_FAMILIES,
    add_experience,
    format_experience_query_text,
    query_experiences,
)
from .fuzz_harness import (
    SUPPORTED_OPS as FUZZ_SUPPORTED_OPS,
    format_fuzz_spec_text,
    generate_fuzz_spec,
)
from .surrogate import (
    analyze_fusion_hints,
    format_fusion_hints_text,
    format_surrogate_score_text,
    score_ptx,
)
from .fabric import (
    VALID_POLICY_MODES,
    compare_comm_benches,
    exit_code_for_comm_bench,
    exit_code_for_fabric,
    probe_fabric,
    run_comm_bench,
)
from .fleet import (
    FLEET_SCHEMA,
    _BlockedTransport,
    discover_configured,
    discover_fleet,
    load_fleet_config,
    plan_fleet_action,
    run_fleet_comm_bench,
    run_fleet_fabric,
    run_fleet_pick,
    run_fleet_profile,
    run_fleet_status,
    run_fleet_topo,
)
from .gpu_guard import check_gpu_status
from .klib_hook import (
    format_library_json_stdout,
    run_library_command,
    run_library_status,
    writeback_external_graduate,
)
from .lachesis import (
    DEFAULT_CHECK_S,
    DEFAULT_TIMEOUT_S,
    EXTRACTION_SCOPE,
    VERIFY_SYNC_SCHEMA,
    list_litmus_templates,
    list_ptx_entries,
    parse_param_pairs,
    verify_litmus_sync,
    verify_ptx_sync,
    verify_sync_from_ptx,
)
from .lean_proof import (
    ALLOWED_AGENT_TIERS,
    ALLOWED_PROOF_KINDS,
    DEFAULT_LEAN_TIMEOUT_S,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_WALL_SECONDS,
    check_lean_proof,
    evaluate_lean_proof_gate,
    scaffold_lean_proof,
)
from .llmprobe import run_llmprobe
from .multi_kernel import attribute_nsys, build_split_plan
from .parallelism import VALID_OPTIMIZE_FOR, plan_parallelism
from .pick import read_pick, run_pick
from .profiler import run_profile
from .toolchain import (
    compare_toolchain_receipts,
    detect_toolchain,
    validate_compare_args,
)
from .topo import probe_topology
from .tournament import generate_tournament_scaffold, run_bench_tournament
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
                    "name": k.get("name") or k.get("kernel"),
                    "registers": k.get("registers"),
                    "smem_bytes": k.get("smem_bytes"),
                    "dynamic_smem_bytes": k.get("dynamic_smem_bytes"),
                    "barriers_used": k.get("barriers_used"),
                    "spill_bytes": k.get("spill_bytes"),
                    "theoretical_occupancy_pct": occ.get("theoretical_occupancy_pct"),
                    "active_blocks_per_sm": occ.get("active_blocks_per_sm"),
                    "limiter": occ.get("limiter"),
                    "verify_sync_applicable": k.get("verify_sync_applicable"),
                    "lean_proof_high_payoff": (
                        bool((k.get("lean_proof_eligible") or {}).get("high_payoff_kernel", False))
                        if isinstance(k.get("lean_proof_eligible"), dict)
                        else None
                    ),
                })
        vsg = res.get("verify_sync_gate") if isinstance(res.get("verify_sync_gate"), dict) else None
        lpe = res.get("lean_proof_eligible") if isinstance(res.get("lean_proof_eligible"), dict) else None
        out_an: dict[str, Any] = {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "out": str(out_path),
            "arch": res.get("arch"),
            "kernel_count": len(res.get("kernels") or []),
            "kernels": k_summaries,
            "unavailable_fields": res.get("unavailable_fields") or [],
            "errors": res.get("errors") or [],
        }
        if vsg is not None:
            out_an["verify_sync_applicable"] = bool(res.get("verify_sync_applicable", vsg.get("applicable", False)))
            out_an["verify_sync_gate"] = {
                "applicable": bool(vsg.get("applicable", False)),
                "reason": vsg.get("reason"),
                "detected_primitives": vsg.get("detected_primitives") or [],
                "recommended_templates": vsg.get("recommended_templates") or [],
                "recommended_commands": (vsg.get("recommended_commands") or [])[:6],
            }
        if lpe is not None:
            out_an["lean_proof_eligible"] = {
                "high_payoff_kernel": bool(lpe.get("high_payoff_kernel", False)),
                "graduation_only": True,
                "primary_class": lpe.get("primary_class"),
                "matched_classes": lpe.get("matched_classes") or [],
                "gate_commands": (lpe.get("gate_commands") or [])[:4],
            }
        return out_an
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
        if isinstance(res.get("cases_total"), int) and isinstance(res.get("cases_passed"), int):
            cases_total = int(res["cases_total"])
            cases_passed = int(res["cases_passed"])
            cases_attempted = int(res.get("cases_attempted", cases_total))
            cases_executed = int(res.get("cases_executed", cases_total))
        else:
            variant_cases = [
                c
                for vr in (res.get("variants") or [])
                if isinstance(vr, dict)
                for c in (vr.get("cases") or [])
                if isinstance(c, dict)
            ]
            top_cases = [c for c in (res.get("cases") or []) if isinstance(c, dict)]
            all_cases = variant_cases if variant_cases else top_cases
            cases_attempted = len(all_cases)
            cases_executed = sum(
                1 for c in all_cases if c.get("comparison_executed", True) is True
            )
            cases_total = cases_executed
            cases_passed = sum(1 for c in all_cases if c.get("ok") is True)
        err_str = res.get("error")
        if not err_str and res.get("errors"):
            err_str = "; ".join(str(e) for e in res["errors"])
        summary_dt = {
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
            "cases_attempted": cases_attempted,
            "cases_executed": cases_executed,
            "cases_total": cases_total,
            "cases_passed": cases_passed,
            "bug_category": res.get("bug_category"),
            "error": err_str,
        }
        if res.get("pre_exec_blocked"):
            summary_dt["pre_exec_blocked"] = True
        return summary_dt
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
    if kind == "fabric-info":
        hcas = res.get("hcas") or []
        diag = res.get("diagnostics") if isinstance(res.get("diagnostics"), dict) else {}
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "out": str(out_path),
            "host_isa": res.get("host_isa"),
            "chip": res.get("chip"),
            "memory_model": res.get("memory_model"),
            "fabric_health": res.get("fabric_health"),
            "hca_count": len(hcas),
            "memlock_soft_bytes": res.get("memlock_soft_bytes"),
            "memlock_hard_bytes": res.get("memlock_hard_bytes"),
            "memlock_unlimited": res.get("memlock_unlimited"),
            "diagnostic_codes": diag.get("codes") or [],
            "unavailable_fields": res.get("unavailable_fields") or [],
            "errors": res.get("errors") or [],
        }
    if kind == "comm-bench":
        roof = res.get("roofline") if isinstance(res.get("roofline"), dict) else {}
        diag = res.get("diagnostics") if isinstance(res.get("diagnostics"), dict) else {}
        if "comparable" in res:
            return {
                "ok": bool(res.get("ok")),
                "comparable": bool(res.get("comparable")),
                "code": res.get("code"),
                "out": str(out_path),
                "tool_family": res.get("tool_family"),
                "collective": res.get("collective"),
                "ranks": res.get("ranks"),
                "beta_speedup_x": res.get("beta_speedup_x"),
                "peak_busbw_ratio": res.get("peak_busbw_ratio"),
                "errors": res.get("errors") or [],
            }
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "fabric_attached": bool(res.get("fabric_attached", False)),
            "authorized_for_dossier": bool(res.get("authorized_for_dossier", False)),
            "out": str(out_path),
            "tool_family": res.get("tool_family"),
            "collective": res.get("collective"),
            "ranks": res.get("ranks"),
            "transport_status": res.get("transport_status"),
            "point_count": len(res.get("points") or []),
            "peak_busbw_gbs": roof.get("peak_busbw_gbs"),
            "beta_gbs": roof.get("beta_gbs"),
            "alpha_us": roof.get("alpha_us"),
            "alpha_physical_valid": roof.get("alpha_physical_valid"),
            "line_rate_efficiency_pct": roof.get("line_rate_efficiency_pct"),
            "memlock_soft_bytes": res.get("memlock_soft_bytes"),
            "memlock_unlimited": res.get("memlock_unlimited"),
            "diagnostic_codes": diag.get("codes") or [],
            "errors": res.get("errors") or [],
        }
    if kind == "analyze-comm":
        summ = res.get("summary") if isinstance(res.get("summary"), dict) else {}
        cs = res.get("clock_sync") if isinstance(res.get("clock_sync"), dict) else {}
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "authorized_for_dossier": bool(res.get("authorized_for_dossier", False)),
            "out": str(out_path),
            "ranks": res.get("ranks"),
            "comm_regime": res.get("comm_regime"),
            "clock_sync_verified": bool(cs.get("verified", False)),
            "exposed_comm_pct": summ.get("exposed_comm_pct"),
            "comm_compute_overlap_pct": summ.get("comm_compute_overlap_pct"),
            "straggler_rank": summ.get("straggler_rank"),
            "straggler_imbalance_pct": summ.get("straggler_imbalance_pct"),
            "errors": res.get("errors") or [],
        }
    if kind == "fleet":
        nodes_obj = res.get("nodes")
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "action": res.get("action"),
            "code": res.get("code"),
            "exit_code": res.get("exit_code"),
            "out": str(out_path),
            "targets": res.get("targets"),
            "node_count": len(nodes_obj) if isinstance(nodes_obj, dict) else None,
            "plan_sha256": res.get("plan_sha256"),
            "error": res.get("error"),
        }
    if kind == "arch-check":
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "portable": bool(res.get("portable")),
            "requires_target_reverification": bool(res.get("requires_target_reverification")),
            "runtime_verified": bool(res.get("runtime_verified", False)),
            "out": str(out_path),
            "finding_count": len(res.get("findings") or []),
            "errors": res.get("errors") or [],
        }
    if kind == "topo-info":
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "out": str(out_path),
            "host_isa": res.get("host_isa"),
            "gpu_count": res.get("gpu_count"),
            "p2p_status": res.get("p2p_status"),
            "recommended_cuda_visible_devices": (res.get("recommended_ordering") or {}).get("cuda_visible_devices"),
            "diagnostic_codes": res.get("diagnostic_codes") or [],
            "unavailable_fields": res.get("unavailable_fields") or [],
            "errors": res.get("errors") or [],
        }
    if kind == "parallel-plan":
        rec = res.get("recommended") if isinstance(res.get("recommended"), dict) else None
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "runtime_verified": bool(res.get("runtime_verified", False)),
            "out": str(out_path),
            "optimize_for": res.get("optimize_for"),
            "gpu_count": res.get("gpu_count"),
            "recommended_layout": rec.get("layout") if rec else None,
            "recommended_tp": rec.get("tp") if rec else None,
            "recommended_pp": rec.get("pp") if rec else None,
            "recommended_ep": rec.get("ep") if rec else None,
            "recommended_cuda_visible_devices": res.get("recommended_cuda_visible_devices"),
            "parallel_utilization_advice": res.get("parallel_utilization_advice"),
            "candidate_count": len(res.get("candidates") or []),
            "warning_codes": res.get("warning_codes") or [],
        }
    if kind == "verify-sync":
        summ_vs: dict[str, Any] = {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "mode": res.get("mode"),
            "code": res.get("code"),
            "out": str(out_path),
            "elapsed_ms": res.get("elapsed_ms"),
            "verification_scope": res.get("verification_scope"),
            "numerical_equivalence_verified": bool(res.get("numerical_equivalence_verified", False)),
            "runtime_verified": bool(res.get("runtime_verified", False)),
        }
        if res.get("mode") == "ptx_decode":
            summ_vs.update({
                "status": res.get("status"),
                "verification_status": res.get("verification_status"),
                "decode_mode": res.get("decode_mode"),
                "entry": res.get("entry"),
                "shims_applied": bool(res.get("shims_applied", False)),
                "opaque_mma_count": res.get("opaque_mma_count", 0),
                "bar_red_mode": res.get("bar_red_mode"),
                "warning_counts": res.get("warning_counts") or {},
                "refusal_reason": res.get("refusal_reason"),
            })
        elif res.get("mode") == "from_ptx":
            ma = res.get("mode_a") if isinstance(res.get("mode_a"), dict) else {}
            mb = res.get("mode_b") if isinstance(res.get("mode_b"), dict) else {}
            ep = res.get("extracted_params") if isinstance(res.get("extracted_params"), dict) else {}
            summ_vs.update({
                "entry": res.get("entry"),
                "verification_status": res.get("verification_status"),
                "applicable": bool(res.get("applicable", False)),
                "detected_primitives": res.get("detected_primitives") or [],
                "matched_templates": res.get("matched_templates") or [],
                "extracted_params": {
                    k: (v.get("params") if isinstance(v, dict) else v) for k, v in ep.items()
                },
                "extraction_scope": res.get("extraction_scope"),
                "mode_a_ok": ma.get("ok"),
                "mode_a_status": ma.get("status"),
                "mode_b_status": mb.get("status"),
                "mode_b_all_clean": mb.get("all_clean"),
                "failed_templates": mb.get("failed_templates") or [],
            })
        elif res.get("mode") in ("litmus_template", "litmus_file"):
            summ_vs.update({
                "template": res.get("template"),
                "verdict": res.get("verdict"),
                "faults": res.get("faults") or [],
                "checked_status": res.get("checked_status"),
                "race_witness": res.get("race_witness"),
            })
        if res.get("error"):
            summ_vs["error"] = res.get("error")
        return summ_vs
    if kind == "lean-proof-gate":
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "eligible": bool(res.get("eligible", False)),
            "reason_code": res.get("reason_code"),
            "failed_checks": res.get("failed_checks") or [],
            "entry": res.get("entry"),
            "proof_linkage": res.get("proof_linkage"),
            "stage_ok": res.get("stage_ok"),
            "kernel_class_ok": res.get("kernel_class_ok"),
            "agent_tier_ok": res.get("agent_tier_ok"),
            "toolchain_ok": res.get("toolchain_ok"),
            "fallback_recommendation": res.get("fallback_recommendation"),
            "out": str(out_path),
        }
    if kind == "lean-proof-check":
        return {
            "schema": res.get("schema"),
            "ok": bool(res.get("ok")),
            "verdict": res.get("verdict"),
            "proof_linkage": res.get("proof_linkage"),
            "lean_file": res.get("lean_file"),
            "sorry_count": res.get("sorry_count", 0),
            "attempts_used": res.get("attempts_used"),
            "max_attempts": res.get("max_attempts"),
            "elapsed_s": res.get("elapsed_s"),
            "fallback_recommendation": res.get("fallback_recommendation"),
            "diagnostics": (res.get("diagnostics") or [])[:6],
            "out": str(out_path),
        }
    return {"schema": res.get("schema"), "ok": bool(res.get("ok")), "out": str(out_path)}


def _cmd_next(args: argparse.Namespace) -> int:
    try:
        res = run_next(
            args.target,
            compare_path=args.compare,
            chip=args.chip,
            src_dir=args.src_dir,
            top_n=args.top_n,
            nvtx_range=args.nvtx_range,
            after_kernel=args.after_kernel,
            min_ts_ms=args.min_ts_ms,
            max_ts_ms=args.max_ts_ms,
            decode_only=bool(args.decode_only),
            prefill=bool(getattr(args, "prefill", False)),
            all_phases=bool(getattr(args, "all_phases", False)),
            prefill_tokens=getattr(args, "prefill_tokens", None),
            active_params_b=getattr(args, "active_params_b", None),
            drafter_regex=getattr(args, "drafter_regex", None),
            drafter_bpw=getattr(args, "drafter_bpw", None),
            drafter_launches=getattr(args, "drafter_launches", None),
            state_file=getattr(args, "state_file", None),
            active_bytes_gb=getattr(args, "active_bytes_gb", None),
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("action_card") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 1))


def _cmd_inspect(args: argparse.Namespace) -> int:
    """Unified `cuda-xray inspect` front door for `next`, `attribute-nsys`, and `--pdl` overlap audit."""
    try:
        if getattr(args, "pdl", False):
            if not args.target:
                _emit_error("inspect --pdl requires a trace path (<trace.sqlite|.json>).")
                return 1
            res = audit_pdl_overlap(
                args.target,
                producer_regex=getattr(args, "pdl_producer", None),
                consumer_regex=getattr(args, "pdl_consumer", None),
                min_ts_ms=args.min_ts_ms,
                max_ts_ms=args.max_ts_ms,
                out_path=args.out,
            )
            if args.as_json:
                _emit_json(res)
            else:
                print(res.get("summary_text") or json.dumps(res, indent=2))
            return int(res.get("exit_code", 0 if res.get("ok") else 2))
        if getattr(args, "merged", None):
            base_p = getattr(args, "baseline", None) or getattr(args, "target", None)
            if not base_p:
                _emit_error("inspect with --merged requires --baseline <base.sqlite> (or positional target).")
                return 1
            res = attribute_nsys(
                baseline_sqlite=base_p,
                merged_sqlite=args.merged,
                edited_kernels=getattr(args, "edited_kernels", None) or [],
                spillover_threshold_pct=float(getattr(args, "spillover_threshold_pct", 2.0)),
                rounds_baseline=int(getattr(args, "rounds_baseline", 1)),
                rounds_merged=int(getattr(args, "rounds_merged", 1)),
                nvtx_range=args.nvtx_range,
                after_kernel=args.after_kernel,
                min_ts_ms=args.min_ts_ms,
                max_ts_ms=args.max_ts_ms,
                decode_only=bool(args.decode_only),
                out_path=args.out,
            )
            if args.as_json:
                _emit_json(res)
            else:
                print(res.get("summary_text") or json.dumps(res, indent=2))
            return int(res.get("exit_code", 0 if res.get("ok") else 1))
        if not args.target:
            _emit_error("inspect requires a trace path (<trace.sqlite|csv|json>) or --baseline + --merged.")
            return 1
        return _cmd_next(args)
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1


def _cmd_dev_check(args: argparse.Namespace) -> int:
    try:
        res = run_dev_check(
            args.target,
            arch=args.arch,
            chip=args.chip,
            entry=args.entry,
            baseline_path=args.baseline,
            block_threads=args.block_threads,
            dynamic_smem_bytes=args.dynamic_smem_bytes,
            include_dirs=args.include_dir or [],
            defines=args.define or [],
            nvcc_flags=args.nvcc_flag or [],
            allow_blackwell_shims=args.allow_blackwell_shims,
            strict_bra_uni=args.strict_bra_uni,
            allow_spills=args.allow_spills,
            include_sass=bool(getattr(args, "sass", False)),
            evtchk_bin=args.evtchk_bin,
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
            timeout_s=args.timeout,
            check_s=args.check_s,
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_pdl_audit(args: argparse.Namespace) -> int:
    """Standalone metadata-paired PDL producer/consumer GPU timeline overlap auditor."""
    try:
        res = audit_pdl_overlap(
            args.target,
            producer_regex=args.producer,
            consumer_regex=args.consumer,
            min_ts_ms=args.min_ts_ms,
            max_ts_ms=args.max_ts_ms,
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_ptxas_diff(args: argparse.Namespace) -> int:
    """Compare dual ptxas 13.0/13.1 toolchains or verbose logs per kernel (human + JSON)."""
    try:
        has_log_a = args.log_a is not None
        has_log_b = args.log_b is not None
        if has_log_a or has_log_b:
            if not (has_log_a and has_log_b):
                _emit_error("ptxas-diff log mode requires both --log-a/--log-13-0 and --log-b/--log-13-1.")
                return 1
            pa = Path(args.log_a)
            pb = Path(args.log_b)
            if not pa.is_file():
                _emit_error(f"ptxas log A not found: {pa}")
                return 1
            if not pb.is_file():
                _emit_error(f"ptxas log B not found: {pb}")
                return 1
            res = diff_ptxas_logs(
                pa.read_text(encoding="utf-8", errors="replace"),
                pb.read_text(encoding="utf-8", errors="replace"),
                arch=args.arch,
                label_a=args.label_a or "cuda-13.0",
                label_b=args.label_b or "cuda-13.1",
                block_threads=args.block_threads,
                dynamic_smem_bytes=args.dynamic_smem_bytes,
                entry=args.entry,
                toolchain_a={"log_path": str(pa)},
                toolchain_b={"log_path": str(pb)},
                input_path=f"{pa.name} vs {pb.name}",
                out_path=args.out,
            )
        else:
            if not args.target:
                _emit_error(
                    "ptxas-diff requires a .ptx/.cu target file OR both --log-a/--log-13-0 and --log-b/--log-13-1."
                )
                return 1
            res = diff_ptxas_toolchains(
                args.target,
                arch=args.arch,
                ptxas_a=args.ptxas_a,
                ptxas_b=args.ptxas_b,
                label_a=args.label_a,
                label_b=args.label_b,
                block_threads=args.block_threads,
                dynamic_smem_bytes=args.dynamic_smem_bytes,
                entry=args.entry,
                include_dirs=args.include_dir or [],
                defines=args.define or [],
                nvcc_flags=args.nvcc_flag or [],
                ptxas_flags=args.ptxas_flag or [],
                out_path=args.out,
            )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_check(args: argparse.Namespace) -> int:
    """Unified `cuda-xray check` front door: fast <0.5s `dev-check` + `verify-sync` + optional `arch-check`."""
    try:
        res = run_check(
            args.target,
            arch=args.arch,
            chip=args.chip,
            target_arch=getattr(args, "target_arch", None),
            target_chip=getattr(args, "target_chip", None),
            entry=args.entry,
            baseline_path=args.baseline,
            block_threads=args.block_threads,
            dynamic_smem_bytes=args.dynamic_smem_bytes,
            include_dirs=args.include_dir or [],
            defines=args.define or [],
            nvcc_flags=args.nvcc_flag or [],
            allow_blackwell_shims=args.allow_blackwell_shims,
            strict_bra_uni=args.strict_bra_uni,
            allow_spills=args.allow_spills,
            include_sass=bool(getattr(args, "sass", False)),
            evtchk_bin=args.evtchk_bin,
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
            state_file=getattr(args, "state_file", None),
            timeout_s=args.timeout,
            check_s=args.check_s,
            out_path=args.out,
            ptxas_13_0=getattr(args, "ptxas_13_0", None),
            ptxas_13_1=getattr(args, "ptxas_13_1", None),
            ptxas_log_13_0=getattr(args, "ptxas_log_13_0", None),
            ptxas_log_13_1=getattr(args, "ptxas_log_13_1", None),
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_graduate(args: argparse.Namespace) -> int:
    donor_id = getattr(args, "donor_id", None)
    try:
        res = run_graduate(
            ptx_path=args.ptx,
            cu_path=args.cu,
            arch=args.arch,
            entry=args.entry,
            pick_json=args.pick_json,
            diff_receipt=args.diff_receipt,
            binary_path=args.binary,
            lean_receipt=args.lean_receipt,
            min_gain_pct=args.min_gain_pct,
            max_kl=args.max_kl,
            parity_mode=str(getattr(args, "parity_mode", DEFAULT_PARITY_MODE) or DEFAULT_PARITY_MODE),
            state_file=getattr(args, "state_file", None),
            require_clean_git=args.require_clean_git,
            baseline_kind=str(getattr(args, "baseline_kind", "autotuned") or "autotuned"),
            breaks_fusion=bool(getattr(args, "breaks_fusion", False)),
            require_clean_eviction=args.require_clean_eviction,
            agent_tier=args.agent_tier,
            lachesis_root=args.lachesis_root,
            evtchk_bin=args.evtchk_bin,
            allow_blackwell_shims=args.allow_blackwell_shims,
            strict_bra_uni=args.strict_bra_uni,
            include_dirs=args.include_dir or [],
            defines=args.define or [],
            nvcc_flags=args.nvcc_flag or [],
            cache_dir=args.cache_dir,
            donor_id=donor_id,
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if donor_id and res.get("verdict") == "GRADUATED":
        wb = writeback_external_graduate(
            {
                "verdict": res.get("verdict"),
                "arch": res.get("arch"),
                "pick_result": (res.get("gates") or {}).get("abba_timing"),
            },
            donor_id=donor_id,
            arch=res.get("arch"),
        )
        if wb is not None:
            res["external_library_writeback"] = wb
            if args.out:
                Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_bench_kernel(args: argparse.Namespace) -> int:
    try:
        if args.dry_run_plan and not args.graduate:
            raise ValueError("--dry-run-plan requires --graduate")
        if args.dry_run_plan and args.scaffold:
            raise ValueError("--dry-run-plan cannot be combined with --scaffold")
        if getattr(args, "audit_eviction", None):
            from .eviction import audit_pick, audit_screen
            if args.graduate or args.scaffold or args.tournament or args.require_clean_eviction:
                raise ValueError("use --audit-eviction separately from graduation or benchmarking")
            try:
                data = json.loads(Path(args.audit_eviction).read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("expected an object")
                if "raw_samples" not in data and isinstance(data.get("eviction_evidence"), dict):
                    data = data["eviction_evidence"]
                report = (audit_screen(data, args.min_gain_pct or 3.0)
                          if isinstance(data.get("variants"), dict) and "raw_samples" not in data
                          else audit_pick(data))
            except (OSError, ValueError, OverflowError) as exc:
                _emit_error(str(exc))
                return 2
            _emit_json(report)
            return 0 if report["ok"] else 2
        if args.require_clean_eviction and not args.graduate:
            raise ValueError("--require-clean-eviction requires --graduate")
        use_tournament = bool(
            getattr(args, "tournament", False)
            or getattr(args, "variants", None)
            or getattr(args, "variants_dir", None)
        )
        if args.scaffold:
            if use_tournament:
                vnames: list[str] = []
                for v in (getattr(args, "variants", None) or []):
                    for part in str(v).split(","):
                        tok = part.strip()
                        if tok:
                            vnames.append(Path(tok).stem)
                res = generate_tournament_scaffold(
                    args.scaffold,
                    variant_names=vnames or ("v1", "v2"),
                    l2_flush_mib=args.l2_flush_mib,
                    seed=int(getattr(args, "seed", 42)),
                    atol=args.atol,
                    rtol=args.rtol,
                    out_path=args.out,
                )
            else:
                res = generate_bench_scaffold(
                    args.scaffold,
                    out_path=args.out,
                    l2_flush_mib=args.l2_flush_mib,
                )
            if args.as_json:
                _emit_json(res)
            else:
                print(res.get("summary_text") or json.dumps(res, indent=2))
            return int(res.get("exit_code", 0 if res.get("ok") else 1))

        shapes = parse_shapes_spec(args.shapes) if args.shapes else []

        if bool(getattr(args, "graduate", False)):
            if not args.baseline or not args.candidate:
                _emit_error("--graduate requires both --baseline <base.cu> and --candidate <cand.cu>.")
                return 1
            res = run_bench_kernel_graduate(
                baseline=args.baseline,
                candidate=args.candidate,
                entry=args.entry,
                arch=args.arch,
                chip=getattr(args, "chip", None),
                shapes=shapes,
                output_elements=getattr(args, "output_elements", None),
                rounds=int(getattr(args, "rounds", 3)),
                warmup=args.warmup,
                iters=args.iters,
                l2_flush_mib=args.l2_flush_mib,
                atol=args.atol,
                rtol=args.rtol,
                parity_mode=str(getattr(args, "parity_mode", DEFAULT_PARITY_MODE) or DEFAULT_PARITY_MODE),
                max_kl=float(getattr(args, "max_kl", DEFAULT_MAX_KL)),
                min_gain_pct=float(args.min_gain_pct if args.min_gain_pct > 0.0 else 3.0),
                max_clock_drift_pct=getattr(args, "max_clock_drift_pct", None),
                baseline_kind=str(getattr(args, "baseline_kind", "autotuned") or "autotuned"),
                breaks_fusion=bool(getattr(args, "breaks_fusion", False)),
                require_clean_eviction=args.require_clean_eviction,
                fuzz_odd_tails=bool(getattr(args, "fuzz_odd_tails", False)),
                cuobjdump_path=getattr(args, "cuobjdump", None),
                donor_id=getattr(args, "donor_id", None),
                include_dirs=args.include_dir or [],
                defines=args.define or [],
                nvcc_flags=args.nvcc_flag or [],
                cache_dir=args.cache_dir,
                out_path=args.out,
                dry_run_plan=bool(getattr(args, "dry_run_plan", False) or args.no_gpu or getattr(args, "dry_run", False)),
            )
            if args.as_json:
                _emit_json(res)
            else:
                print(res.get("summary_text") or json.dumps(res, indent=2))
            return int(res.get("exit_code", 0 if res.get("ok") else 2))

        if use_tournament:
            res = run_bench_tournament(
                baseline=args.baseline,
                variants=getattr(args, "variants", None) or [],
                variants_dir=getattr(args, "variants_dir", None),
                runner=args.runner,
                shapes=shapes,
                entry=args.entry,
                arch=args.arch,
                include_dirs=args.include_dir or [],
                defines=args.define or [],
                nvcc_flags=args.nvcc_flag or [],
                atol=args.atol,
                rtol=args.rtol,
                parity_mode=str(getattr(args, "parity_mode", DEFAULT_PARITY_MODE) or DEFAULT_PARITY_MODE),
                max_kl=float(getattr(args, "max_kl", DEFAULT_MAX_KL)),
                min_gain_pct=args.min_gain_pct,
                warmup=args.warmup,
                iters=args.iters,
                l2_flush_mib=args.l2_flush_mib,
                seed=int(getattr(args, "seed", 42)),
                no_gpu=bool(args.no_gpu),
                dry_run=bool(getattr(args, "dry_run", False)),
                allow_spills=args.allow_spills,
                skip_dev_check=args.skip_dev_check,
                harness_out=getattr(args, "harness_out", None),
                donor_map=getattr(args, "donor_map", None),
                cache_dir=args.cache_dir,
                out_path=args.out,
            )
        else:
            res = run_bench_kernel(
                baseline=args.baseline,
                candidate=args.candidate,
                runner=args.runner,
                shapes=shapes,
                entry=args.entry,
                arch=args.arch,
                include_dirs=args.include_dir or [],
                defines=args.define or [],
                nvcc_flags=args.nvcc_flag or [],
                atol=args.atol,
                rtol=args.rtol,
                parity_mode=str(getattr(args, "parity_mode", DEFAULT_PARITY_MODE) or DEFAULT_PARITY_MODE),
                max_kl=float(getattr(args, "max_kl", DEFAULT_MAX_KL)),
                min_gain_pct=args.min_gain_pct,
                warmup=args.warmup,
                iters=args.iters,
                no_gpu=bool(args.no_gpu or getattr(args, "dry_run", False)),
                fuzz_odd_tails=bool(getattr(args, "fuzz_odd_tails", False)),
                allow_spills=args.allow_spills,
                skip_dev_check=args.skip_dev_check,
                cache_dir=args.cache_dir,
                out_path=args.out,
            )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_split_plan(args: argparse.Namespace) -> int:
    try:
        res = build_split_plan(
            next_json_path=args.next_json,
            sqlite_path=args.sqlite,
            src_dir=args.src_dir,
            chip=args.chip,
            arch=args.arch,
            max_slices=int(args.max_slices),
            context_budget_tokens=int(args.context_budget_tokens),
            timeout_min=int(args.timeout_min),
            min_share_pct=float(args.min_share_pct),
            min_standalone_gain_pct=float(args.min_standalone_gain_pct),
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 1))


def _cmd_attribute_nsys(args: argparse.Namespace) -> int:
    try:
        res = attribute_nsys(
            baseline_sqlite=args.baseline,
            merged_sqlite=args.merged,
            edited_kernels=args.edited_kernels or [],
            spillover_threshold_pct=float(args.spillover_threshold_pct),
            rounds_baseline=int(args.rounds_baseline),
            rounds_merged=int(args.rounds_merged),
            nvtx_range=args.nvtx_range,
            after_kernel=args.after_kernel,
            min_ts_ms=args.min_ts_ms,
            max_ts_ms=args.max_ts_ms,
            decode_only=bool(args.decode_only),
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 1))


def _cmd_ablate(args: argparse.Namespace) -> int:
    subcmd = args.ablate_cmd
    try:
        if subcmd == "compare-concurrency":
            from .paired_concurrency import compare_concurrency
            try:
                result = compare_concurrency(args.baseline, args.candidate,
                                             require_matched_launches=args.require_matched_launches,
                                             timing_refresh_sensitivity=args.timing_refresh_sensitivity,
                                             same_core_m1_vs_d3=args.same_core_m1_vs_d3,
                                             cache_mode=args.cache_mode)
            except (OSError, ValueError, OverflowError) as exc:
                _emit_error(str(exc))
                return 2
            _emit_json(result)
            return 0 if result["ok"] else 2
        if subcmd == "compare-mixed-prefill":
            from .mixed_prefill import compare_mixed_prefill
            try:
                result = compare_mixed_prefill(args.baseline, args.candidate,
                                               baseline_trace=args.baseline_trace,
                                               candidate_trace=args.candidate_trace)
            except (OSError, ValueError, OverflowError) as exc:
                _emit_error(str(exc))
                return 2
            _emit_json(result)
            return 0
        if subcmd == "compare-decode":
            from .paired_decode import compare_decode
            if args.capped_abba is not None:
                from .capped_abba import compare_abba
                result = compare_abba(args.receipts, args.capped_abba)
            elif args.capped_pairs is not None:
                from .capped_decode import compare_capped
                result = compare_capped(args.receipts, args.capped_pairs)
            elif args.spark_pairs is not None:
                from .spark_decode import compare_spark
                result = compare_spark(args.receipts, args.spark_pairs)
            else:
                result = compare_decode(args.receipts)
            _emit_json(result)
            return 0 if result["ok"] else 2
        if subcmd == "compare-prefill":
            from .paired_prefill import compare_prefill
            try:
                result = compare_prefill(args.baseline, args.candidate, report_width_errors=True,
                                         long_context=args.long_context)
            except (OSError, ValueError, OverflowError) as exc:
                _emit_error(str(exc))
                return 2
            _emit_json(result)
            return 0 if result["ok"] else 2
        if subcmd == "plan":
            res = plan_ablation(
                args.toggles,
                design=args.design,
                direction=args.direction,
                replicates=int(args.replicates),
                exp_flag_name=args.exp_flag_name,
                out_path=args.out,
            )
        elif subcmd == "run":
            res = run_ablation(
                plan=args.plan,
                cmd_template=args.cmd_template,
                probe_cmd=getattr(args, "probe_cmd", None),
                server_cmd=getattr(args, "server_cmd", None),
                server_ready_url=getattr(args, "server_ready_url", None),
                server_ready_regex=getattr(args, "server_ready_regex", None),
                server_startup_timeout_s=float(getattr(args, "server_startup_timeout", 120.0)),
                replicates=args.replicates,
                metric_key=args.metric_key,
                timeout_s=float(args.timeout_s),
                assert_active=getattr(args, "assert_active", None) or [],
                nsys_sqlite=getattr(args, "nsys_sqlite", None),
                nsys_csv=getattr(args, "nsys_csv", None),
                nsys_summary=getattr(args, "nsys_summary", None),
                decode_only=bool(getattr(args, "decode_only", False)),
                parity_mode=str(getattr(args, "parity_mode", DEFAULT_PARITY_MODE) or DEFAULT_PARITY_MODE),
                max_kl=float(getattr(args, "max_kl", DEFAULT_MAX_KL)),
                out_path=args.out,
            )
        elif subcmd == "analyze":
            res = analyze_ablation(
                args.results,
                design=args.design,
                direction=args.direction,
                gap_threshold_pct=float(args.gap_threshold_pct),
                ptx_path=getattr(args, "ptx", None),
                tau_cv_warn_pct=float(getattr(args, "tau_cv_warn_pct", 2.5)),
                parity_mode=str(getattr(args, "parity_mode", DEFAULT_PARITY_MODE) or DEFAULT_PARITY_MODE),
                max_kl=float(getattr(args, "max_kl", DEFAULT_MAX_KL)),
                assert_active=getattr(args, "assert_active", None) or [],
                nsys_sqlite=getattr(args, "nsys_sqlite", None),
                nsys_csv=getattr(args, "nsys_csv", None),
                nsys_summary=getattr(args, "nsys_summary", None),
                decode_only=bool(getattr(args, "decode_only", False)),
                donor_map=getattr(args, "donor_map", None),
                out_path=args.out,
            )
        elif subcmd == "emit-toggle-header":
            res = emit_toggle_header(
                lang=args.lang,
                toggles=args.toggles,
                env_var=args.env_var,
                namespace=args.namespace,
                out_path=args.out,
            )
        else:
            _emit_error(f"Unknown ablate subcommand: {subcmd!r}")
            return 1
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_library(args: argparse.Namespace) -> int:
    subcmd = str(args.library_cmd)
    if subcmd == "status":
        res = run_library_status()
        if args.as_json:
            _emit_json(res)
        else:
            if res["configured"]:
                root_s = res["root"] or "none"
                print(
                    f"External kernel library: configured (source={res['source']}, "
                    f"bin={res['bin']}, root={root_s}, writeback={res['writeback']})"
                )
            else:
                print("External kernel library: unconfigured")
        return 0

    plugin_args: list[str]
    if subcmd == "match":
        plugin_args = ["match"]
        if args.backend:
            plugin_args.extend(["--backend", str(args.backend)])
        if args.arch:
            plugin_args.extend(["--arch", str(args.arch)])
        if args.op:
            plugin_args.extend(["--op", str(args.op)])
        if args.quant:
            plugin_args.extend(["--quant", str(args.quant)])
        if args.m is not None:
            plugin_args.extend(["--m", str(args.m)])
        if args.phase:
            plugin_args.extend(["--phase", str(args.phase)])
        if args.query:
            plugin_args.extend(["--query", str(args.query)])
        if args.public_safe:
            plugin_args.append("--public-safe")
        if args.top is not None:
            plugin_args.extend(["--top", str(args.top)])
    elif subcmd == "show":
        plugin_args = ["show", str(args.kernel_id)]
    elif subcmd == "export":
        plugin_args = ["export", str(args.kernel_id), "--out", str(args.out)]
        if args.with_bench:
            plugin_args.append("--with-bench")
        if args.public_safe:
            plugin_args.append("--public-safe")
    elif subcmd == "promote":
        plugin_args = [
            "promote-winner",
            str(args.new_id),
            "--source",
            str(args.source),
            "--arch",
            str(args.arch),
            "--op-family",
            str(args.op_family),
        ]
        if args.bench_file:
            plugin_args.extend(["--bench-file", str(args.bench_file)])
        if args.abi:
            plugin_args.extend(["--abi", str(args.abi)])
        if args.regs is not None:
            plugin_args.extend(["--regs", str(args.regs)])
    elif subcmd == "record-trap":
        plugin_args = [
            "record-trap",
            str(args.trap_id),
            "--arch",
            str(args.arch),
            "--op",
            str(args.op),
            "--symptom",
            str(args.symptom),
            "--why",
            str(args.why),
        ]
        if args.related:
            plugin_args.extend(["--related", str(args.related)])
    else:
        _emit_error(f"Unknown library subcommand: {subcmd!r}")
        return 1

    if getattr(args, "as_json", False):
        plugin_args.append("--json")

    res = run_library_command(plugin_args)
    if res.get("error"):
        if getattr(args, "as_json", False):
            print(
                json.dumps(
                    {"ok": False, "configured": res.get("configured", False), "error": res["error"]},
                    indent=2,
                ),
                file=sys.stderr,
            )
        else:
            print(res["error"], file=sys.stderr)
        return int(res.get("exit_code", 2))
    rc = int(res.get("exit_code", 0 if res.get("ok") else 2))
    raw_stdout = str(res.get("stdout") or "")
    if getattr(args, "as_json", False) and rc == 0:
        print(format_library_json_stdout(raw_stdout), end="")
    elif raw_stdout:
        print(raw_stdout, end="")
    if res.get("stderr"):
        print(res["stderr"], end="", file=sys.stderr)
    return rc


def _cmd_build_fast(args: argparse.Namespace) -> int:
    try:
        is_dry = bool(args.dry_run or args.plan or not args.execute)
        res = run_build_fast(
            build_dir=args.build_dir,
            tu=args.tu,
            target=args.target,
            arch=getattr(args, "arch", None),
            include_dirs=getattr(args, "include_dir", None) or [],
            defines=getattr(args, "define", None) or [],
            nvcc_flags=getattr(args, "nvcc_flag", None) or [],
            build_flags=getattr(args, "build_flag", None) or [],
            ccache_mode=args.ccache,
            dry_run=is_dry,
            execute=bool(args.execute and not args.dry_run and not args.plan),
            log_path=args.log_path,
            out_path=args.out,
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 1
    if args.as_json:
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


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
    # `chip-info --live` defaults to concise summary unless `--full` is explicitly requested.
    live_default_brief = bool(args.live and args.chip is None and args.arch is None and not args.list_all)
    use_brief = bool((args.brief or live_default_brief) and not args.full)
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
        chip=args.chip,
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
        arch=args.arch,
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
    next_report = json.loads(Path(args.next_json).read_text(encoding="utf-8")) if args.next_json else None
    comm_analysis = json.loads(Path(args.comm_json).read_text(encoding="utf-8")) if args.comm_json else None
    fabric_info = json.loads(Path(args.fabric_json).read_text(encoding="utf-8")) if args.fabric_json else None
    topo_info = json.loads(Path(args.topo_json).read_text(encoding="utf-8")) if args.topo_json else None
    parallel_plan = json.loads(Path(args.parallel_plan_json).read_text(encoding="utf-8")) if args.parallel_plan_json else None
    req_geoms = [_parse_required_geometry(g) for g in (args.required_geometry or [])]
    res = build_dossier(
        kernel_name=args.kernel,
        arch=args.arch,
        chip=args.chip,
        analysis=analysis,
        profile=profile,
        next_report=next_report,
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
        comm_analysis=comm_analysis,
        fabric_info=fabric_info,
        topo_info=topo_info,
        parallel_plan=parallel_plan,
        expected_host_isa=args.expected_host_isa,
        observed_host_isa=args.observed_host_isa,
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
    variants = spec.get("variants")
    if isinstance(variants, list):
        if args.baseline and len(variants) >= 1 and isinstance(variants[0], dict):
            variants[0] = dict(variants[0], diff_cmd=shlex.split(args.baseline))
        if args.candidate and len(variants) >= 2 and isinstance(variants[1], dict):
            variants[1] = dict(variants[1], diff_cmd=shlex.split(args.candidate))
    res = run_diff_test(
        spec,
        out_path=args.out,
        expected_host_isa=args.expected_host_isa,
        expected_chip=args.expected_chip,
        cuobjdump_path=getattr(args, "cuobjdump", None),
        parity_mode=getattr(args, "parity_mode", None),
        max_kl=getattr(args, "max_kl", None),
    )
    _emit_json(_summarize_for_out("diff-test", res, args.out) if args.out else res)
    return 0 if res["ok"] else 2


def _cmd_doctor(args: argparse.Namespace) -> int:
    res = run_doctor(
        repo_dir=getattr(args, "repo_dir", None),
        out_path=getattr(args, "out", None),
    )
    if getattr(args, "as_json", False):
        _emit_json(res)
    else:
        print(res.get("summary_text") or json.dumps(res, indent=2))
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_pick(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    res = run_pick(
        spec,
        diff_receipt=args.diff_receipt,
        chip=args.chip,
        expected_host_isa=args.expected_host_isa,
        expected_chip=args.expected_chip,
        expected_arch=args.expected_arch,
        expected_device_uuid=args.expected_device_uuid,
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
        allow_tolerance_parity=args.allow_tolerance_parity,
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
        expected_host_isa=args.expected_host_isa,
        expected_chip=args.expected_chip,
        expected_arch=args.expected_arch,
        expected_device_uuid=args.expected_device_uuid,
        expected_device_name=args.device_name,
        cache_path=args.cache,
    )
    _emit_json({"found": entry is not None, "entry": entry})
    return 0 if entry is not None else 1


def _cmd_worker_status(args: argparse.Namespace) -> int:
    kwargs: dict[str, Any] = {
        "device_index": args.device_index,
        "device_uuid": args.device_uuid,
        "lock_path": args.lock_path,
        "max_util_pct": args.max_util_pct,
    }
    if args.strict_inventory:
        kwargs["strict_inventory"] = True
    if args.allow_gui_procs:
        kwargs["allow_gui_procs"] = True
    if args.max_gui_proc_mib is not None:
        kwargs["max_gui_proc_mib"] = args.max_gui_proc_mib
    if args.ignore_process_pattern:
        kwargs["ignore_process_patterns"] = args.ignore_process_pattern
    if args.host_diagnostics:
        kwargs["include_host_diagnostics"] = True
    if args.reservation_cmd is not None:
        try:
            kwargs["reservation_check_cmd"] = json.loads(args.reservation_cmd)
        except ValueError:
            # Pass raw invalid value through so check_gpu_status fails closed with JSON receipt
            kwargs["reservation_check_cmd"] = args.reservation_cmd
    if args.reservation_timeout_s is not None:
        kwargs["reservation_timeout_s"] = args.reservation_timeout_s
    res = check_gpu_status(**kwargs)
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


def _parse_byte_size(raw: str | int) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw <= 0:
            raise ValueError(f"byte size must be positive, got {raw!r}")
        return raw
    s = str(raw).strip()
    if not s:
        raise ValueError("byte size cannot be empty")
    suffixes = (
        ("gib", 1024 ** 3),
        ("gb", 1024 ** 3),
        ("g", 1024 ** 3),
        ("mib", 1024 ** 2),
        ("mb", 1024 ** 2),
        ("m", 1024 ** 2),
        ("kib", 1024),
        ("kb", 1024),
        ("k", 1024),
        ("b", 1),
    )
    low = s.lower()
    mult = 1
    num_s = low
    for suf, factor in suffixes:
        if low.endswith(suf) and len(low) > len(suf) and low[:-len(suf)].strip().isdigit():
            mult = factor
            num_s = low[:-len(suf)].strip()
            break
    if not num_s.isdigit():
        raise ValueError(f"invalid byte size {raw!r}; expected positive integer or suffix like 64K/256M")
    val = int(num_s) * mult
    if val <= 0:
        raise ValueError(f"byte size must be positive, got {raw!r}")
    return val


def _load_json_object(path: str, label: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{label} file not found: {p}")
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{label} JSON must be an object: {p}")
    return obj


def _parse_nic_counters_arg(items: Sequence[str] | None) -> dict[str, Any] | None:
    if not items:
        return None
    out: dict[str, Any] = {}
    for raw in items:
        if "=" not in str(raw):
            raise ValueError(f"--nic-counters entry must be 'rank_id=path', got {raw!r}")
        rk, path_s = str(raw).split("=", 1)
        rk = rk.strip()
        path_s = path_s.strip()
        if not rk or not path_s:
            raise ValueError(f"--nic-counters entry must be 'rank_id=path', got {raw!r}")
        p = Path(path_s)
        if p.suffix.lower() == ".json" and p.is_file():
            out[rk] = _load_json_object(path_s, f"nic-counters ({rk})")
        else:
            out[rk] = path_s
    return out


def _parse_node_kv_arg(items: Sequence[str] | None, flag_name: str) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in str(raw):
            raise ValueError(f"{flag_name} entry must be 'node_id=value', got {raw!r}")
        nk, val = str(raw).split("=", 1)
        nk = nk.strip()
        val = val.strip()
        if not nk or not val:
            raise ValueError(f"{flag_name} entry must be 'node_id=value', got {raw!r}")
        out[nk] = val
    return out


def _cmd_fabric_info(args: argparse.Namespace) -> int:
    hca_arg = (args.hca[0] if len(args.hca) == 1 else list(args.hca)) if args.hca else None
    res = probe_fabric(
        hca_filter=hca_arg,
        chip=args.chip,
        require_roce=args.require_roce,
        require_gdr=args.require_gdr,
        policy_mode=args.policy_mode,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("fabric-info", res, args.out))
    else:
        _emit_json(res)
    return exit_code_for_fabric(res)


def _cmd_comm_bench(args: argparse.Namespace) -> int:
    if args.compare_parent is not None or args.compare_candidate is not None:
        if not (args.compare_parent and args.compare_candidate):
            _emit_error("Both --compare-parent and --compare-candidate are required together.")
            return 1
        parent = _load_json_object(args.compare_parent, "compare-parent")
        candidate = _load_json_object(args.compare_candidate, "compare-candidate")
        res = compare_comm_benches(parent, candidate)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            _emit_json(_summarize_for_out("comm-bench", res, args.out))
        else:
            _emit_json(res)
        return exit_code_for_comm_bench(res)

    tool = args.tool or ("ibverbs-ring" if args.ledger_json else None)
    if not tool:
        _emit_error("comm-bench requires --tool (or --ledger-json, or --compare-parent with --compare-candidate).")
        return 1

    fabric_info = _load_json_object(args.fabric_json, "fabric-json") if args.fabric_json else None
    nccl_log_text = Path(args.nccl_log).read_text(encoding="utf-8") if args.nccl_log else None
    perftest_log_text = Path(args.perftest_log).read_text(encoding="utf-8") if args.perftest_log else None
    doca_log_text = Path(args.doca_log).read_text(encoding="utf-8") if args.doca_log else None
    ledger_obj = _load_json_object(args.ledger_json, "ledger-json") if args.ledger_json else None
    hca_arg = (args.hca[0] if len(args.hca) == 1 else list(args.hca)) if args.hca else None

    res = run_comm_bench(
        tool=tool,
        fabric_info=fabric_info,
        min_bytes=_parse_byte_size(args.min_bytes),
        max_bytes=_parse_byte_size(args.max_bytes),
        iters=args.iters,
        warmup=args.warmup,
        hca=hca_arg,
        gid_index=args.gid_index,
        peer_host=args.peer_host,
        role=args.role,
        port=args.port,
        ranks=args.ranks,
        nccl_log_text=nccl_log_text,
        perftest_log_text=perftest_log_text,
        doca_log_text=doca_log_text,
        ledger_obj=ledger_obj,
        allow_tcp=args.allow_tcp,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("comm-bench", res, args.out))
    else:
        _emit_json(res)
    return exit_code_for_comm_bench(res)


def _cmd_analyze_comm(args: argparse.Namespace) -> int:
    nic_counters = _parse_nic_counters_arg(args.nic_counters)
    nccl_log_text = Path(args.nccl_log).read_text(encoding="utf-8") if args.nccl_log else None
    res = analyze_comm(
        args.rank_trace or [],
        clock_sync_receipt=args.clock_sync_receipt,
        max_skew_us=args.max_skew_us,
        allow_unverified_skew=args.allow_unverified_skew,
        comm_nvtx_regex=args.comm_nvtx_regex,
        nic_counters=nic_counters,
        fabric_info=args.fabric_json,
        comm_bench=args.comm_bench_json,
        barrier_nvtx=args.barrier_nvtx,
        single_host=bool(args.single_host),
        single_host_sqlite=args.single_host_sqlite,
        topo_info=args.topo_json,
        nccl_log_text=nccl_log_text,
        tp_size=args.tp,
        pp_size=args.pp,
        ep_size=args.ep,
        microbatches=args.microbatches,
        out_path=args.out,
    )
    _emit_json(_summarize_for_out("analyze-comm", res, args.out) if args.out else res)
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_topo_info(args: argparse.Namespace) -> int:
    nccl_log_text = Path(args.nccl_log).read_text(encoding="utf-8") if args.nccl_log else None
    p2p_raw: Any = None
    if args.p2p_matrix:
        p2p_path = Path(args.p2p_matrix)
        if p2p_path.is_file():
            p2p_raw = p2p_path.read_text(encoding="utf-8")
        else:
            p2p_raw = args.p2p_matrix
    res = probe_topology(
        device_uuid=args.device_uuid,
        nccl_log_text=nccl_log_text,
        p2p_matrix=p2p_raw,
        out_path=args.out,
    )
    _emit_json(_summarize_for_out("topo-info", res, args.out) if args.out else res)
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_parallel_plan(args: argparse.Namespace) -> int:
    res = plan_parallelism(
        topo_info=args.topo_file,
        gpus_spec=args.gpus,
        layers=args.layers,
        hidden_size=args.hidden_size,
        kv_heads=args.kv_heads,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        vocab_size=args.vocab_size,
        params_b=args.params_b,
        quant_bits=args.quant_bits,
        kv_bits=args.kv_bits,
        context_len=args.context_len,
        concurrency=args.concurrency,
        moe_experts=args.moe_experts,
        active_experts=args.active_experts,
        interconnect=args.interconnect,
        optimize_for=args.optimize_for,
        out_path=args.out,
    )
    _emit_json(_summarize_for_out("parallel-plan", res, args.out) if args.out else res)
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _strip_single_separator(extra: Sequence[str] | None) -> list[str]:
    out = list(extra or [])
    if out and out[0] == "--":
        out = out[1:]
    return out


def _write_fleet_outputs(res: dict[str, Any], args: argparse.Namespace, subcmd: str) -> None:
    out_dir = getattr(args, "out_dir", None)
    out_path = getattr(args, "out", None)
    written_ref: str | None = None
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        main_file = d / f"fleet_{subcmd}.json"
        main_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        written_ref = str(main_file)
        nodes_obj = res.get("nodes")
        if isinstance(nodes_obj, dict):
            for node_id, row in nodes_obj.items():
                if isinstance(row, dict) and "receipt" in row:
                    filename = f"node-{node_id}.json" if subcmd == "dispatch" else f"{node_id}.json"
                    (d / filename).write_text(
                        json.dumps(row["receipt"], indent=2) + "\n", encoding="utf-8"
                    )
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        written_ref = str(p)
    if written_ref is not None:
        _emit_json(_summarize_for_out("fleet", res, written_ref))
    else:
        _emit_json(res)


def _build_fleet_remote_args(action: str, args: argparse.Namespace) -> list[str]:
    extra = _strip_single_separator(getattr(args, "extra_args", None))
    remote_args: list[str] = []
    if action == "pick":
        if args.spec:
            remote_args.extend(["--spec", args.spec])
        if args.diff_receipt:
            remote_args.extend(["--diff-receipt", args.diff_receipt])
    elif action == "comm-bench":
        if args.tool:
            remote_args.extend(["--tool", args.tool])
    remote_args.extend(extra)
    return remote_args


def _cmd_fleet(args: argparse.Namespace) -> int:
    subcmd = args.fleet_cmd
    if subcmd == "dispatch":
        from .fleet_dispatch import run_dispatch
        out = Path(args.out_dir)
        if out.exists():
            raise ValueError("dispatch requires a fresh controller output directory")
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        res = run_dispatch(args.fleet, args.jobs)
        _write_fleet_outputs(res, args, subcmd)
        return res["exit_code"]
    if subcmd == "validate":
        try:
            cfg = load_fleet_config(args.fleet)
        except _BlockedTransport as exc:
            res = {
                "schema": FLEET_SCHEMA,
                "ok": False,
                "action": "validate",
                "code": "CROSS_SITE_COLLECTIVE_BLOCKED",
                "exit_code": 3,
                "error": str(exc),
            }
            _write_fleet_outputs(res, args, "validate")
            return 3
        res = {
            **cfg,
            "ok": True,
            "action": "validate",
            "exit_code": 0,
            "site_count": len(cfg["sites"]),
            "node_count": len(cfg["nodes"]),
            "cluster_count": len(cfg["clusters"]),
        }
        _write_fleet_outputs(res, args, "validate")
        return 0

    if subcmd == "discover":
        res = discover_configured(args.fleet) if args.fleet else discover_fleet(
            args.host or [],
            site=args.site or "site_a",
            user=args.user,
            port=args.port,
            proxy_jump=args.proxy_jump,
            identity_file=args.identity_file,
            cuda_xray_bin=args.cuda_xray_bin,
        )
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            # When --out is specified on fleet discover and draft succeeded, write the validated fleet JSON
            payload = res["fleet"] if res.get("fleet") is not None else res
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            _emit_json({
                "schema": res.get("schema"),
                "ok": bool(res.get("ok")),
                "exit_code": int(res.get("exit_code", 0 if res.get("ok") else 2)),
                "out": str(p),
                "node_count": len((res.get("fleet") or {}).get("nodes") or {}),
                "cluster_count": len((res.get("fleet") or {}).get("clusters") or {}),
                "errors": res.get("errors") or [],
            })
        else:
            _emit_json(res)
        return int(res.get("exit_code", 0 if res.get("ok") else 2))

    if subcmd == "plan":
        extra = _strip_single_separator(getattr(args, "extra_args", None))
        action = args.action
        if not action:
            if args.cluster and not args.node:
                action = "comm-bench"
            elif args.spec or args.diff_receipt:
                action = "pick"
            elif extra:
                action = "profile"
            else:
                action = "status"
        remote_args = _build_fleet_remote_args(action, args)
        res = plan_fleet_action(
            args.fleet,
            action,
            site=args.site,
            node=args.node,
            cluster=args.cluster,
            probed_rtt_ms=args.probed_rtt_ms,
            args=remote_args,
            hca=args.hca,
            server_node=args.server_node,
            port=args.port,
            peer_map=_parse_node_kv_arg(args.peer_map, "--peer-map"),
            hca_map=_parse_node_kv_arg(args.hca_map, "--hca-map"),
            tp=args.tp,
            pp=args.pp,
            ep=args.ep,
        )
        _write_fleet_outputs(res, args, "plan")
        return int(res.get("exit_code", 0 if res.get("ok") else 2))

    if subcmd == "status":
        res = run_fleet_status(args.fleet, site=args.site, node=args.node, cluster=args.cluster)
    elif subcmd == "fabric":
        res = run_fleet_fabric(
            args.fleet,
            site=args.site,
            node=args.node,
            cluster=args.cluster,
            hca=args.hca,
        )
    elif subcmd == "topo":
        res = run_fleet_topo(args.fleet, site=args.site, node=args.node, cluster=args.cluster)
    elif subcmd == "profile":
        if not args.node:
            _emit_error("fleet profile requires --node.")
            return 1
        remote_args = _build_fleet_remote_args("profile", args)
        res = run_fleet_profile(args.fleet, args.node, site=args.site, args=remote_args)
    elif subcmd == "pick":
        if not args.node:
            _emit_error("fleet pick requires --node.")
            return 1
        remote_args = _build_fleet_remote_args("pick", args)
        res = run_fleet_pick(args.fleet, args.node, site=args.site, args=remote_args)
    elif subcmd == "comm-bench":
        if not args.cluster:
            _emit_error("fleet comm-bench requires --cluster.")
            return 1
        remote_args = _build_fleet_remote_args("comm-bench", args)
        res = run_fleet_comm_bench(
            args.fleet,
            args.cluster,
            probed_rtt_ms=args.probed_rtt_ms,
            args=remote_args,
            hca=args.hca,
            server_node=args.server_node,
            port=args.port,
            peer_map=_parse_node_kv_arg(args.peer_map, "--peer-map"),
            hca_map=_parse_node_kv_arg(args.hca_map, "--hca-map"),
            tp=args.tp,
            pp=args.pp,
            ep=args.ep,
        )
    else:
        _emit_error(f"Unknown fleet subcommand: {subcmd!r}")
        return 1

    _write_fleet_outputs(res, args, subcmd)
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _cmd_arch_check(args: argparse.Namespace) -> int:
    mem_pressure = (
        _load_json_object(args.mem_pressure_json, "mem-pressure-json")
        if args.mem_pressure_json
        else None
    )
    res = check_arch_portability(
        input_path=args.input,
        entry=args.entry,
        analyze_json=args.analyze_json,
        receipt_json=args.receipt,
        source_chip=args.source_chip,
        source_arch=args.source_arch,
        source_host_isa=args.source_host_isa,
        target_chip=args.target_chip,
        target_arch=args.target_arch,
        target_host_isa=args.target_host_isa,
        target_device_uuid=args.target_device_uuid,
        grid_ctas=args.grid_ctas,
        resident_ctas_per_sm=args.resident_ctas_per_sm,
        dynamic_smem_bytes=args.dynamic_smem_bytes,
        mem_pressure=mem_pressure,
        host_diagnostics=True if args.host_diagnostics else None,
        cuobjdump_path=getattr(args, "cuobjdump", None),
        ptxas_diff=bool(getattr(args, "ptxas_diff", False)),
        ptxas_13_0=getattr(args, "ptxas_13_0", None),
        ptxas_13_1=getattr(args, "ptxas_13_1", None),
        ptxas_log_13_0=getattr(args, "ptxas_log_13_0", None),
        ptxas_log_13_1=getattr(args, "ptxas_log_13_1", None),
        block_threads=int(getattr(args, "block_threads", 256) or 256),
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("arch-check", res, args.out))
    else:
        _emit_json(res)
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _emit_verify_sync(res: dict[str, Any], out_path: str | None) -> int:
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        _emit_json(_summarize_for_out("verify-sync", res, out_path))
    else:
        _emit_json(res)
    return int(res.get("exit_code", 0 if res.get("ok") else 2))


def _parse_verify_sync_params(args: argparse.Namespace) -> tuple[dict[str, Any] | None, str | None]:
    params: dict[str, Any] = {}
    if args.params_json:
        raw_pj = args.params_json.strip()
        try:
            if raw_pj.startswith("{"):
                loaded = json.loads(raw_pj)
            else:
                loaded = json.loads(Path(raw_pj).read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("--params-json must be a JSON object.")
            params.update(loaded)
        except (OSError, ValueError) as exc:
            return None, f"Failed to parse --params-json: {exc}"
    if args.param:
        try:
            params.update(parse_param_pairs(args.param))
        except ValueError as exc:
            return None, str(exc)
    return params, None


def _cmd_verify_sync(args: argparse.Namespace) -> int:
    if getattr(args, "install_hint", False):
        arch_m = platform.machine() or "aarch64"
        hint = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": True,
            "mode": "install_hint",
            "host_arch": arch_m,
            "script": "scripts/install_lachesis_arm64.sh",
            "patch_script": "patches/build-lachesis-evtchk.sh",
            "steps": [
                "curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --no-modify-path",
                'export PATH="$HOME/.elan/bin:$PATH"',
                'CUDA_VISIBLE_DEVICES="" ./scripts/install_lachesis_arm64.sh',
                'export CUDA_XRAY_EVTCHK="$HOME/.local/bin/evtchk"',
            ],
            "note": (
                f"Portable CPU-only Lean 4 Lachesis evtchk build instructions for {arch_m} "
                "(works identically on ARM64/aarch64 and x86_64 Linux CUDA hosts)."
            ),
            "exit_code": 0,
        }
        return _emit_verify_sync(hint, args.out)

    if args.list_templates:
        return _emit_verify_sync(list_litmus_templates(), args.out)

    if args.list_entries:
        ptx_src = args.ptx or args.from_ptx
        if not ptx_src:
            res_err = {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "list_entries",
                "code": "INVALID_INPUT",
                "error": "--list-entries requires --ptx <file.ptx> or --from-ptx <file.ptx>.",
                "exit_code": 1,
            }
            return _emit_verify_sync(res_err, args.out)
        p = Path(ptx_src)
        if not p.is_file():
            res_err = {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "list_entries",
                "code": "FILE_NOT_FOUND",
                "error": f"PTX file not found: {p}",
                "exit_code": 1,
            }
            return _emit_verify_sync(res_err, args.out)
        entries = list_ptx_entries(p.read_text(encoding="utf-8", errors="replace"))
        res_le = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": True,
            "mode": "list_entries",
            "input": str(p),
            "entry_count": len(entries),
            "entries": entries,
            "runtime_verified": False,
            "exit_code": 0,
        }
        return _emit_verify_sync(res_le, args.out)

    mode_extract = bool(args.from_ptx or args.extract_templates)
    mode_a = bool(args.ptx or args.cu)
    mode_b = bool(args.template or args.litmus)

    if args.from_ptx and (args.ptx or args.cu or mode_b):
        res_err = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "from_ptx",
            "code": "INVALID_INPUT",
            "error": "Cannot combine --from-ptx with --ptx, --cu, --template, or --litmus.",
            "extraction_scope": EXTRACTION_SCOPE,
            "exit_code": 1,
        }
        return _emit_verify_sync(res_err, args.out)

    if args.extract_templates and not (args.from_ptx or args.ptx or args.cu):
        res_err = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "from_ptx",
            "code": "INVALID_INPUT",
            "error": "--extract-templates requires --cu <file.cu>, --ptx <file.ptx>, or --from-ptx <file.ptx>.",
            "extraction_scope": EXTRACTION_SCOPE,
            "exit_code": 1,
        }
        return _emit_verify_sync(res_err, args.out)

    if mode_extract and mode_b:
        res_err = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "from_ptx",
            "code": "INVALID_INPUT",
            "error": "Cannot combine --from-ptx/--extract-templates with manual --template/--litmus.",
            "extraction_scope": EXTRACTION_SCOPE,
            "exit_code": 1,
        }
        return _emit_verify_sync(res_err, args.out)

    if mode_a and mode_b:
        res_err = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "verify_sync",
            "code": "INVALID_INPUT",
            "error": "Cannot combine Mode A (--ptx/--cu) with Mode B (--template/--litmus).",
            "exit_code": 1,
        }
        return _emit_verify_sync(res_err, args.out)
    if not mode_a and not mode_b and not mode_extract:
        res_err = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "verify_sync",
            "code": "INVALID_INPUT",
            "error": (
                "Specify --from-ptx <file.ptx>, --ptx <file.ptx>, --cu <file.cu>, "
                "--template <name>, --litmus <file.litmus>, --list-templates, or --list-entries."
            ),
            "exit_code": 1,
        }
        return _emit_verify_sync(res_err, args.out)

    if mode_extract:
        parsed_overrides, err_msg = _parse_verify_sync_params(args)
        if err_msg is not None:
            res_err = {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "from_ptx",
                "code": "INVALID_TEMPLATE_PARAM",
                "error": err_msg,
                "extraction_scope": EXTRACTION_SCOPE,
                "exit_code": 1,
            }
            return _emit_verify_sync(res_err, args.out)
        res = verify_sync_from_ptx(
            ptx_path=args.from_ptx or args.ptx,
            cu_path=args.cu,
            arch=args.arch,
            entry=args.entry,
            allow_blackwell_shims=bool(args.allow_blackwell_shims),
            strict_bra_uni=bool(args.strict_bra_uni),
            allow_param_overrides=bool(args.allow_param_overrides),
            param_overrides=parsed_overrides or None,
            timeout_s=float(args.timeout),
            check_s=int(args.check_s),
            audit=bool(args.audit),
            evtchk_bin=args.evtchk_bin,
            include_dirs=args.include_dir,
            defines=args.define,
            nvcc_flags=args.nvcc_flag,
        )
        return _emit_verify_sync(res, args.out)

    if mode_a:
        res = verify_ptx_sync(
            ptx_path=args.ptx,
            cu_path=args.cu,
            arch=args.arch,
            entry=args.entry,
            allow_blackwell_shims=bool(args.allow_blackwell_shims),
            strict_bra_uni=bool(args.strict_bra_uni),
            timeout_s=float(args.timeout),
            evtchk_bin=args.evtchk_bin,
            include_dirs=args.include_dir,
            defines=args.define,
            nvcc_flags=args.nvcc_flag,
        )
        return _emit_verify_sync(res, args.out)

    params, err_msg = _parse_verify_sync_params(args)
    if err_msg is not None:
        res_err = {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "litmus_template",
            "code": "INVALID_TEMPLATE_PARAM",
            "error": err_msg,
            "exit_code": 1,
        }
        return _emit_verify_sync(res_err, args.out)

    res = verify_litmus_sync(
        template=args.template,
        params=params if args.template else None,
        litmus_path=args.litmus,
        timeout_s=float(args.timeout),
        check_s=int(args.check_s),
        audit=bool(args.audit),
        match_expect=bool(args.match_expect),
        emit_litmus_path=args.emit_litmus,
        evtchk_bin=args.evtchk_bin,
    )
    return _emit_verify_sync(res, args.out)


def _cmd_lean_proof(args: argparse.Namespace) -> int:
    subcmd = args.lean_proof_cmd
    if subcmd == "gate":
        res = evaluate_lean_proof_gate(
            ptx_path=args.ptx,
            cu_path=args.cu,
            arch=args.arch,
            entry=args.entry,
            pick_json=args.pick_json,
            diff_receipt=args.diff_receipt,
            graduation=bool(args.graduation),
            agent_tier=args.agent_tier,
            lachesis_root=args.lachesis_root,
            max_attempts=int(args.max_attempts),
            max_wall_seconds=float(args.max_wall_seconds),
            include_dirs=args.include_dir,
            defines=args.define,
            nvcc_flags=args.nvcc_flag,
        )
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            _emit_json(_summarize_for_out("lean-proof-gate", res, p))
        else:
            _emit_json(res)
        return int(res.get("exit_code", 0 if res.get("ok") else 1))

    if subcmd == "scaffold":
        res = scaffold_lean_proof(
            out_path=args.out,
            ptx_path=args.ptx,
            cu_path=args.cu,
            arch=args.arch,
            entry=args.entry,
            kind=args.kind,
            state_out=args.state_out,
            lachesis_root=args.lachesis_root,
            max_attempts=int(args.max_attempts),
            max_wall_seconds=float(args.max_wall_seconds),
            include_dirs=args.include_dir,
            defines=args.define,
            nvcc_flags=args.nvcc_flag,
        )
        _emit_json(res)
        return int(res.get("exit_code", 0 if res.get("ok") else 1))

    if subcmd == "check":
        res = check_lean_proof(
            lean_path=args.lean,
            state_path=args.state,
            lachesis_root=args.lachesis_root,
            max_attempts=args.max_attempts,
            timeout_s=float(args.timeout_s),
            max_wall_seconds=args.max_wall_seconds,
        )
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            _emit_json(_summarize_for_out("lean-proof-check", res, p))
        else:
            _emit_json(res)
        return int(res.get("exit_code", 0 if res.get("ok") else 2))

    _emit_error(f"Unknown lean-proof subcommand: {subcmd!r}")
    return 1


def _cmd_evolve(args: argparse.Namespace) -> int:
    subcmd = args.evolve_cmd
    if subcmd == "record":
        res = record_candidate(
            archive_path=args.archive,
            variant_id=args.variant_id,
            us=float(args.us),
            regs=int(args.regs),
            smem_bytes=int(args.smem_bytes),
            spills=int(args.spills),
            parity_pass=bool(args.parity_pass),
            source_path=args.source,
            island=args.island,
            notes=args.notes or "",
        )
        if args.as_json:
            _emit_json(res)
        else:
            niche = res["niche"]
            print(
                f"[{res['action']}] {args.variant_id} -> {niche['niche_key']} "
                f"(us={args.us}, parity_pass={bool(args.parity_pass)}, "
                f"occupied={res['archive_stats']['occupied_cells']})"
            )
        return 0
    if subcmd == "grid":
        res = inspect_grid(args.archive)
        if args.as_json:
            _emit_json(res)
        else:
            print(format_grid_text(res))
        return 0
    if subcmd == "prompt":
        res = build_evolution_prompt(
            archive_path=args.archive,
            mode=args.mode,
            arch=args.arch,
            bottleneck=args.bottleneck,
            family=args.family,
            experience_db_path=args.experience_db,
            top_k_tricks=int(args.top_k),
        )
        if args.as_json:
            _emit_json(res)
        else:
            print(res["prompt_text"], end="")
        return 0
    _emit_error(f"Unknown evolve subcommand: {subcmd!r}")
    return 1


def _cmd_experience(args: argparse.Namespace) -> int:
    subcmd = args.experience_cmd
    if subcmd == "query":
        res = query_experiences(
            arch=args.arch,
            bottleneck=args.bottleneck,
            family=args.family,
            query_text=args.query,
            top_k=int(args.top_k),
            db_path=args.db,
        )
        if args.as_json:
            _emit_json(res)
        else:
            print(format_experience_query_text(res))
        return 0
    if subcmd == "add":
        res = add_experience(
            arch=args.arch,
            bottleneck=args.bottleneck,
            family=args.family,
            title=args.title,
            do_text=args.do_text,
            avoid_text=args.avoid_text,
            gain_pct=float(args.gain_pct),
            evidence=args.evidence or "",
            db_path=args.db,
        )
        if args.as_json:
            _emit_json(res)
        else:
            ent = res["entry"]
            print(f"Added experience [{ent['id']}] to {res['db_path']}: {ent['title']}")
        return 0
    _emit_error(f"Unknown experience subcommand: {subcmd!r}")
    return 1


def _cmd_surrogate(args: argparse.Namespace) -> int:
    subcmd = args.surrogate_cmd
    if subcmd == "score":
        ptx_opt = getattr(args, "ptx_opt", None)
        ptx_pos = getattr(args, "ptx_path", None)
        if ptx_opt and ptx_pos and ptx_opt != ptx_pos:
            _emit_error("Pass candidate PTX either positionally or via --ptx, not two different paths.")
            return 1
        ptx_target = ptx_opt or ptx_pos
        if not ptx_target:
            _emit_error("Missing candidate PTX path: pass a positional ptx_path or --ptx <file.ptx>.")
            return 1
        res = score_ptx(
            ptx_target,
            arch=args.arch,
            baseline_ptx_path=args.baseline_ptx,
            entry=args.entry,
            block_threads=int(args.block_threads),
            dynamic_smem_bytes=int(args.dynamic_smem_bytes),
        )
        if args.as_json:
            _emit_json(res)
        else:
            print(format_surrogate_score_text(res))
        return 0
    if subcmd == "fusion-hints":
        res = analyze_fusion_hints(
            args.sqlite,
            min_gap_us=float(args.min_gap_us),
            top_k=int(args.top_k),
            arch=args.arch,
            max_kernel_us=float(args.max_kernel_us),
        )
        if args.as_json:
            _emit_json(res)
        else:
            print(format_fusion_hints_text(res))
        return 0
    _emit_error(f"Unknown surrogate subcommand: {subcmd!r}")
    return 1


def _cmd_fuzz_spec(args: argparse.Namespace) -> int:
    res = generate_fuzz_spec(
        op=args.op,
        shapes=args.shapes,
        seed=int(args.seed),
        emit_header=args.emit_header,
    )
    if args.as_json:
        _emit_json(res)
    else:
        print(format_fuzz_spec_text(res))
    return 0


def _add_fleet_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fleet", required=True, help="Path to cuda-xray-fleet/1 JSON configuration")
    p.add_argument("--site", default=None, help="Optional site ID filter")
    p.add_argument("--node", default=None, help="Optional node ID selector")
    p.add_argument("--cluster", default=None, help="Optional intra-site cluster ID selector")
    p.add_argument("--tool", default=None, help="Optional comm-bench tool name")
    p.add_argument("--hca", default=None, help="Optional explicit RDMA HCA filter (single or comma-separated)")
    p.add_argument("--server-node", default=None, help="Optional server node ID for paired two-host comm-bench")
    p.add_argument("--port", type=int, default=None, help="Optional isolated TCP/RDMA rendezvous port for paired comm-bench")
    p.add_argument("--peer-map", action="append", default=[], help="Repeatable per-node peer mapping for comm-bench: node_id=host_or_ip")
    p.add_argument("--hca-map", action="append", default=[], help="Repeatable per-node HCA mapping for comm-bench: node_id=hca1[,hca2]")
    p.add_argument("--tp", type=int, default=None, help="Optional Tensor Parallel degree for N-rank placement")
    p.add_argument("--pp", type=int, default=None, help="Optional Pipeline Parallel degree for N-rank placement")
    p.add_argument("--ep", type=int, default=None, help="Optional Expert Parallel degree for N-rank placement")
    p.add_argument("--spec", default=None, help="Optional diff/pick spec JSON path for remote pick")
    p.add_argument("--diff-receipt", default=None, help="Optional diff-test receipt JSON path for remote pick")
    p.add_argument("--probed-rtt-ms", type=float, default=None, help="Optional probed inter-node RTT in ms")
    p.add_argument("--out", default=None, help="Write full JSON output to file and print concise summary to stdout")
    p.add_argument("--out-dir", default=None, help="Write fleet report and per-node receipts into directory")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")


_DASHED_VALUE_FLAGS = ("--nvcc-flag", "--build-flag")


def _normalize_dashed_flag_values(argv_list: Sequence[str]) -> list[str]:
    """Rewrite `['--nvcc-flag', '-O3']` -> `['--nvcc-flag=-O3']` so argparse accepts leading dashes."""
    out: list[str] = []
    items = list(argv_list)
    i = 0
    n = len(items)
    while i < n:
        tok = items[i]
        if tok == "--":
            out.extend(items[i:])
            break
        if tok in _DASHED_VALUE_FLAGS and i + 1 < n and items[i + 1].startswith("-"):
            out.append(f"{tok}={items[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


class _CudaXrayArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args: Sequence[str] | None = None, namespace: argparse.Namespace | None = None) -> argparse.Namespace:  # type: ignore[override]
        norm_args = None if args is None else _normalize_dashed_flag_values(args)
        return super().parse_args(norm_args, namespace)


def build_parser() -> argparse.ArgumentParser:
    ap = _CudaXrayArgumentParser(
        prog="cuda-xray",
        description="CUDA X-Ray: offline compiler forensics, Nsight profiling, RoCEv2/RDMA/NCCL fabric & comm analysis, fleet orchestration, cross-arch portability, diff-testing, ABBA picking, and E2E engine benchmarking.",
    )
    ap.add_argument("--version", action="version", version=f"cuda-xray {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # worker-status
    p_ws = sub.add_parser("worker-status", help="Check GPU contention, active compute processes, and benchmark lockfile status")
    p_ws.add_argument("--device-index", type=int, default=None, help="Target GPU PCI index")
    p_ws.add_argument("--device-uuid", default=None, help="Target GPU UUID")
    p_ws.add_argument("--lock-path", default=None, help="Optional GPU lockfile path")
    p_ws.add_argument("--max-util-pct", type=float, default=15.0, help="Maximum idle GPU utilization threshold in percent (default: 15.0)")
    p_ws.add_argument("--strict-inventory", action="store_true", help="Fail closed if GPU/process inventory rows are missing or malformed")
    p_ws.add_argument("--allow-gui-procs", action="store_true", help="Opt-in workstation mode: admit well-known desktop compositor/browser/Electron GUI processes below --max-gui-proc-mib (recorded in ignored_gui_procs)")
    p_ws.add_argument("--max-gui-proc-mib", "--max-gui-mib", "--gui-max-vram-mib", dest="max_gui_proc_mib", type=float, default=None, help="Maximum VRAM (MiB) for GUI processes admitted by --allow-gui-procs (default: 2048.0)")
    p_ws.add_argument("--ignore-process-pattern", action="append", default=[], help="Repeatable validated substring pattern for workstation helper processes to admit (recorded in ignored_gui_procs)")
    p_ws.add_argument("--host-diagnostics", action="store_true", help="Include read-only host CPU/L3, 64 KiB UVM/buddyinfo, clock-latch, and RTC-sync diagnostics")
    p_ws.add_argument("--reservation-cmd", default=None, help="JSON argv array string for external GPU reservation check hook")
    p_ws.add_argument("--reservation-timeout-s", type=float, default=None, help="Timeout in seconds for external reservation hook (default: 10.0)")
    p_ws.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_ws.set_defaults(func=_cmd_worker_status)

    # chip-info
    p_ci = sub.add_parser("chip-info", help="Show curated reference GPU specs and optional separate live query")
    p_ci.add_argument(
        "--chip",
        default=None,
        help="Exact curated SKU key or unambiguous display name (e.g. rtx_5090, rtx_pro_5000_blackwell_72gb, rtx_pro_6000_blackwell_workstation, gb10)",
    )
    p_ci.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (sm_86, sm_89, sm_120/120a, sm_121/121a)")
    p_ci.add_argument("--list", action="store_true", dest="list_all", help="List all supported curated architectures and chips")
    p_ci.add_argument("--brief", action="store_true", help="Emit compact context-safe summary (<5 KB)")
    p_ci.add_argument("--full", action="store_true", help="Emit full curated catalog/SKU provenance JSON")
    p_ci.add_argument("--live", action="store_true", help="Also run separate live nvidia-smi / CUDA device query")
    p_ci.add_argument("--cuda-query-bin", default=None, help="Optional compiled cuda_xray_runner / cuda_generic_runner binary for live CUDA query")
    p_ci.set_defaults(func=_cmd_chip_info)

    # toolchain
    p_tc = sub.add_parser("toolchain", help="Inspect discovered CUDA/Nsight tools or compare A/B toolchains")
    p_tc.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (sm_86, sm_89, sm_120/120a, sm_121/121a)")
    p_tc.add_argument("--compare-parent", default=None)
    p_tc.add_argument("--compare-candidate", default=None)
    p_tc.add_argument("--allow-mismatch", action="store_true")
    p_tc.set_defaults(func=_cmd_toolchain)

    # analyze
    p_an = sub.add_parser("analyze", help="Offline compiler/SASS/PTX analysis for .cu, .ptx, or .cubin")
    p_an.add_argument("input", help="Path to .cu, .ptx, or .cubin file")
    p_an.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (derived from --chip when omitted, otherwise defaults to sm_120)")
    p_an.add_argument("--chip", default=None, help="Optional curated GPU SKU for L2/memory-model heuristics")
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
    p_pr.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Optional target SM architecture (selects unified sysmem NCU counters on sm_121/sm_121a)")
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
    p_dos.add_argument("--next-json", default=None, help="Optional cuda-xray-next/1 JSON fallback when NCU profile is unavailable (e.g. RmProfilingAdminOnly=1)")
    p_dos.add_argument("--comm-json", default=None, help="Optional cuda-xray-comm-analysis/1 JSON report")
    p_dos.add_argument("--fabric-json", default=None, help="Optional cuda-xray-fabric/1 JSON report")
    p_dos.add_argument("--expected-host-isa", default=None, help="Expected host ISA (x86_64 or aarch64) for identity binding")
    p_dos.add_argument("--observed-host-isa", default=None, help="Observed host ISA for identity binding")
    p_dos.add_argument("--sol-bw-pct", type=float, default=None)
    p_dos.add_argument("--sol-memory-pct", type=float, default=None)
    p_dos.add_argument("--sol-compute-pct", type=float, default=None)
    p_dos.add_argument("--e2e-share-pct", type=float, default=None)
    p_dos.add_argument("--overlap-ratio", type=float, default=None)
    p_dos.add_argument("--grid-ctas", type=int, default=None)
    p_dos.add_argument("--host-gap-pct", type=float, default=None)
    p_dos.add_argument("--world-model", required=True, help="Required persistent world-model JSON path (enforces hard 2-attempt cap)")
    p_dos.add_argument("--hypothesis", default="")
    p_dos.add_argument("--hypothesis-class", default="structural", choices=tuple(sorted(ALLOWED_HYPOTHESIS_CLASSES)))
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
    p_dos.add_argument("--topo-json", default=None, help="Optional cuda-xray-topo/1 JSON report for intra-node multi-GPU context")
    p_dos.add_argument("--parallel-plan-json", default=None, help="Optional cuda-xray-parallel-plan/1 JSON report (non-authorizing analytical context)")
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
    p_wadd.add_argument("--kind", required=True, choices=tuple(sorted(VALID_ATTEMPT_KINDS)))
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
    p_dt.add_argument("--baseline", default=None, help="Optional baseline executable/command override (validated pre-exec)")
    p_dt.add_argument("--candidate", default=None, help="Optional candidate executable/command override (validated pre-exec)")
    p_dt.add_argument("--expected-host-isa", default=None, help="Optional expected host ISA binding (x86_64/aarch64)")
    p_dt.add_argument("--expected-chip", default=None, help="Optional expected curated chip SKU binding")
    p_dt.add_argument("--cuobjdump", default=None, help="Optional explicit path to cuobjdump binary")
    p_dt.add_argument("--parity-mode", default=None, choices=CLI_PARITY_MODES, help="Parity gate mode: kl_tol (default for FP inference) or bit_exact (strict integer/layout)")
    p_dt.add_argument("--max-kl", type=float, default=None, help=f"Maximum allowed KL divergence in kl_tol mode (default: {DEFAULT_MAX_KL})")
    p_dt.add_argument("--out", default=None, help="Write diff-test integrity receipt JSON (unkeyed SHA-256 manifest checksum)")
    p_dt.set_defaults(func=_cmd_diff_test)

    # pick
    p_pk = sub.add_parser("pick", help="Warm palindromic ABBA variant picker with cold-L2 flush, telemetry & drift guard")
    p_pk.add_argument("--spec", required=True)
    p_pk.add_argument("--diff-receipt", required=True, help="Path to verified diff-test receipt JSON")
    p_pk.add_argument("--chip", default=None, help="Optional target GPU SKU (e.g. gb10) for chip-aware ABBA telemetry defaults")
    p_pk.add_argument("--expected-host-isa", default=None, help="Optional expected host ISA binding (x86_64/aarch64)")
    p_pk.add_argument("--expected-chip", default=None, help="Optional expected curated chip SKU binding")
    p_pk.add_argument("--expected-arch", default=None, help="Optional expected SM architecture binding")
    p_pk.add_argument("--expected-device-uuid", default=None, help="Optional expected GPU UUID binding")
    p_pk.add_argument("--rounds", type=int, default=3)
    p_pk.add_argument("--warmup", type=int, default=2)
    p_pk.add_argument("--l2-flush-mib", type=int, default=None)
    p_pk.add_argument("--max-clock-drift-pct", type=float, default=None, help="Max SM clock drift %% (default: 2.0 discrete, 5.0 on GB10)")
    p_pk.add_argument("--max-power-drift-pct", type=float, default=None, help="Max power drift %% (default: 10.0 discrete, 50.0 on GB10)")
    p_pk.add_argument("--max-temp-drift-c", type=float, default=None, help="Max temp drift C (default: 5.0 discrete, 10.0 on GB10)")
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
    p_pk.add_argument("--allow-tolerance-parity", action="store_true", help="Authorize diff-test receipts passed in tolerance mode with explicit atol/rtol bounds and zero non-finites")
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
    p_rp.add_argument("--expected-host-isa", default=None, help="Optional expected host ISA binding (x86_64/aarch64)")
    p_rp.add_argument("--expected-chip", default=None, help="Optional expected curated chip SKU binding")
    p_rp.add_argument("--expected-arch", default=None, help="Optional expected SM architecture binding")
    p_rp.add_argument("--expected-device-uuid", default=None, help="Optional expected GPU UUID binding")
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

    # fabric-info
    p_fi = sub.add_parser("fabric-info", help="Probe RoCEv2 / RDMA HCA, GPUDirect RDMA, PFC/ECN, and NCCL fabric configuration")
    p_fi.add_argument("--hca", action="append", default=None, help="Optional RDMA HCA filter (repeatable or comma-separated, e.g. mlx5_0 or rocep1s0f0,roceP2p1s0f0)")
    p_fi.add_argument("--chip", default=None, help="Optional curated GPU SKU (e.g. gb10, rtx_5090)")
    p_fi.add_argument("--require-roce", action="store_true", help="Fail closed (exit 2) unless an active RoCEv2 Ethernet RDMA port is verified")
    p_fi.add_argument("--require-gdr", action="store_true", help="Fail closed (exit 2) unless GPUDirect RDMA or verified unified memory is available")
    p_fi.add_argument("--policy-mode", default="auto", choices=VALID_POLICY_MODES, help="Congestion policy mode: auto, lossless_pfc, or lossy_ecn (default: auto)")
    p_fi.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_fi.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_fi.set_defaults(func=_cmd_fabric_info)

    # comm-bench
    p_cb = sub.add_parser("comm-bench", allow_abbrev=False, help="Run or parse NCCL / rdma-perftest / DOCA / raw ibverbs ring benchmarks and alpha-beta roofline")
    p_cb.add_argument("--tool", default=None, help="Benchmark tool (e.g. nccl-allreduce, ib_write_bw, doca_perftest, ibverbs-ring)")
    p_cb.add_argument("--fabric-json", default=None, help="Optional cuda-xray-fabric/1 JSON report for line-rate efficiency")
    p_cb.add_argument("--min-bytes", default="8", help="Minimum message size in bytes or suffix like 64K (default: 8)")
    p_cb.add_argument("--max-bytes", default="268435456", help="Maximum message size in bytes or suffix like 256M (default: 268435456)")
    p_cb.add_argument("--iters", type=int, default=20, help="Benchmark iterations per message size (default: 20)")
    p_cb.add_argument("--warmup", type=int, default=5, help="Warmup iterations per message size (default: 5)")
    p_cb.add_argument("--hca", action="append", default=None, help="Target RDMA HCA device name (repeatable or comma-separated)")
    p_cb.add_argument("--gid-index", type=int, default=None, help="RoCEv2 GID table index")
    p_cb.add_argument("--role", choices=("server", "client"), default=None, help="Explicit paired perftest role (server or client)")
    p_cb.add_argument("--peer", "--peer-host", dest="peer_host", default=None, help="Peer hostname/IP for point-to-point perftest")
    p_cb.add_argument("--port", type=int, default=None, help="Isolated TCP/RDMA rendezvous port (1-65535)")
    p_cb.add_argument("--ranks", type=int, default=2, help="Number of collective ranks (default: 2)")
    p_cb.add_argument("--nccl-log", default=None, help="Offline NCCL test + NCCL_DEBUG=INFO log file to parse")
    p_cb.add_argument("--perftest-log", default=None, help="Offline rdma-perftest / doca_perftest log file to parse")
    p_cb.add_argument("--doca-log", default=None, help="Offline doca_perftest log file to parse (requires doca-perftest tool)")
    p_cb.add_argument("--ledger-json", default=None, help="Offline cuda-xray-ibverbs-ledger/1 JSON file to parse")
    p_cb.add_argument("--allow-tcp", action="store_true", help="Allow TCP/Socket transport without failing closed (still marked socket)")
    p_cb.add_argument("--compare-parent", default=None, help="Parent cuda-xray-comm-bench/1 JSON for fail-closed A/B comparison")
    p_cb.add_argument("--compare-candidate", default=None, help="Candidate cuda-xray-comm-bench/1 JSON for fail-closed A/B comparison")
    p_cb.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_cb.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_cb.set_defaults(func=_cmd_comm_bench)

    # analyze-comm
    p_ac = sub.add_parser("analyze-comm", help="Analyze multi-rank comm/compute overlap, stragglers, TP/PP/EP, and fail-closed clock sync")
    p_ac.add_argument("--rank-trace", action="append", default=[], help="Repeatable per-rank trace input: rank0=path (SQLite/CSV/JSON)")
    p_ac.add_argument("--single-host", action="store_true", help="Split a single multi-GPU SQLite capture by device (independent files require clock evidence)")
    p_ac.add_argument("--single-host-sqlite", default=None, help="Single-host multi-GPU nsys SQLite trace to split by CUDA deviceId")
    p_ac.add_argument("--clock-sync-receipt", default=None, help="Optional cuda-xray-clock-sync/1 receipt JSON")
    p_ac.add_argument("--max-skew-us", type=float, default=DEFAULT_MAX_SKEW_US, help="Maximum allowed cross-rank clock skew in microseconds (default: 500.0)")
    p_ac.add_argument("--allow-unverified-skew", action="store_true", help="Emit diagnostic exit 0 without verified clock sync (still unauthorized for dossier)")
    p_ac.add_argument("--comm-nvtx-regex", default=DEFAULT_COMM_NVTX_REGEX, help="Regex classifying communication NVTX ranges")
    p_ac.add_argument("--barrier-nvtx", default=None, help="Optional NVTX barrier range name for causal inversion checks")
    p_ac.add_argument("--nic-counters", action="append", default=[], help="Repeatable per-rank NIC counter delta snapshot: rank0=path (CSV or JSON)")
    p_ac.add_argument("--fabric-json", default=None, help="Optional cuda-xray-fabric/1 JSON report")
    p_ac.add_argument("--comm-bench-json", default=None, help="Optional cuda-xray-comm-bench/1 JSON report")
    p_ac.add_argument("--topo-json", default=None, help="Optional cuda-xray-topo/1 JSON report for intra-node P2P/asymmetry diagnostics")
    p_ac.add_argument("--nccl-log", default=None, help="Optional NCCL_DEBUG=INFO log file for P2P/SHM/NVLS transport correlation")
    p_ac.add_argument("--tp", type=int, default=None, help="Optional Tensor Parallel degree")
    p_ac.add_argument("--pp", type=int, default=None, help="Optional Pipeline Parallel degree")
    p_ac.add_argument("--ep", type=int, default=None, help="Optional Expert Parallel degree")
    p_ac.add_argument("--microbatches", type=int, default=None, help="Optional microbatch count for GPipe pipeline bubble comparison")
    p_ac.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_ac.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_ac.set_defaults(func=_cmd_analyze_comm)

    # topo-info
    p_ti = sub.add_parser("topo-info", help="Read-only intra-node multi-GPU topology, PCIe/NVLink/ACS/ReBAR/NUMA & P2P diagnostics")
    p_ti.add_argument("--device-uuid", help="Limit inventory to this GPU and omit host-wide peer probes")
    p_ti.add_argument("--nccl-log", default=None, help="Optional NCCL_DEBUG=INFO log file to check P2P/SHM/NVLS transports")
    p_ti.add_argument("--p2p-matrix", default=None, help="Optional peer-access matrix JSON/CSV path or inline JSON string")
    p_ti.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_ti.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_ti.set_defaults(func=_cmd_topo_info)

    # parallel-plan
    p_pp = sub.add_parser("parallel-plan", help="Offline analytical TP/PP/hybrid/EP parallelism advisor (runtime_verified: false)")
    p_pp.add_argument("--topo-file", default=None, help="Path to cuda-xray-topo/1 JSON report from topo-info")
    p_pp.add_argument("--gpus", default=None, help="Offline GPU spec resolved via SKU catalog (e.g. rtx5090:2, rtx5090,rtx4090, dgx-spark:4)")
    p_pp.add_argument("--layers", type=int, default=32, help="Number of transformer layers (default: 32)")
    p_pp.add_argument("--hidden-size", type=int, default=4096, help="Model hidden dimension (default: 4096)")
    p_pp.add_argument("--kv-heads", type=int, default=8, help="Number of KV attention heads (default: 8)")
    p_pp.add_argument("--num-heads", type=int, default=None, help="Optional number of query attention heads")
    p_pp.add_argument("--head-dim", type=int, default=None, help="Optional attention head dimension (default: 128 or hidden_size/num_heads)")
    p_pp.add_argument("--vocab-size", type=int, default=128256, help="Optional vocabulary size for TP divisibility check (default: 128256)")
    p_pp.add_argument("--params-b", type=float, default=8.0, help="Total model parameters in billions (default: 8.0)")
    p_pp.add_argument("--quant-bits", type=float, default=4.0, help="Effective weight quantization bits/param (default: 4.0)")
    p_pp.add_argument("--kv-bits", type=float, default=16.0, help="KV cache precision in bits (default: 16.0)")
    p_pp.add_argument("--context-len", type=int, default=4096, help="Sequence context length per request (default: 4096)")
    p_pp.add_argument("--concurrency", type=int, default=1, help="Concurrent decode streams / microbatches (default: 1)")
    p_pp.add_argument("--moe-experts", type=int, default=None, help="Optional total MoE experts per layer")
    p_pp.add_argument("--active-experts", type=int, default=None, help="Optional active MoE experts per token")
    p_pp.add_argument("--interconnect", default="auto", help="Interconnect profile (auto, pcie5_x16, pcie4_x16, pcie3_x4, nvlink, shm, rocev2_200g, ib_400g)")
    p_pp.add_argument(
        "--optimize-for",
        default="single_device_default",
        choices=VALID_OPTIMIZE_FOR,
        help="Placement policy: single_device_default (default: prefer single_gpu tp=1 whenever a model fits on 1 GPU) or multi_gpu_latency (shard fitting models across GPUs for lower single-stream latency)",
    )
    p_pp.add_argument("--out", default=None, help="Write full JSON plan to file and print concise summary to stdout")
    p_pp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_pp.set_defaults(func=_cmd_parallel_plan)

    # fleet
    p_fl = sub.add_parser("fleet", help="Multi-host fleet validation, discovery, planning, status, fabric, topo, profile, pick, and intra-site comm-bench orchestration")
    fl_sub = p_fl.add_subparsers(dest="fleet_cmd", required=True)
    dispatch = fl_sub.add_parser("dispatch", help="Run independent UUID-bound ABBA picks concurrently")
    dispatch.add_argument("--fleet", required=True)
    dispatch.add_argument("--jobs", required=True, help="JSON object keyed by fleet node")
    dispatch.add_argument("--out-dir", required=True, help="Fresh controller report directory")
    dispatch.add_argument("--json", action="store_true", dest="as_json")
    dispatch.set_defaults(func=_cmd_fleet)

    p_fl_val = fl_sub.add_parser("validate", help="Validate cuda-xray-fleet/1 configuration fail-closed")
    _add_fleet_common_args(p_fl_val)

    p_fl_plan = fl_sub.add_parser("plan", help="Produce deterministic canonical fleet execution plan and locality pre-gate")
    _add_fleet_common_args(p_fl_plan)
    p_fl_plan.add_argument("--action", default=None, choices=("status", "fabric", "topo", "profile", "pick", "comm-bench"), help="Fleet action to plan")
    p_fl_plan.add_argument("extra_args", nargs=argparse.REMAINDER, help="Optional remote passthrough arguments after --")

    p_fl_st = fl_sub.add_parser("status", help="Run remote strict worker-status across selected fleet nodes")
    _add_fleet_common_args(p_fl_st)

    p_fl_fb = fl_sub.add_parser("fabric", help="Run remote fabric-info across selected fleet nodes")
    _add_fleet_common_args(p_fl_fb)

    p_fl_tp = fl_sub.add_parser("topo", help="Run read-only remote topo-info across selected fleet nodes and aggregate GPU topology")
    _add_fleet_common_args(p_fl_tp)

    p_fl_disc = fl_sub.add_parser("discover", help="Read-only SSH probe across host targets emitting a validated draft cuda-xray-fleet/1 JSON")
    discovery = p_fl_disc.add_mutually_exclusive_group(required=True)
    discovery.add_argument("--host", action="append", help="Repeatable target host (host, user@host, or user@host:port)")
    discovery.add_argument("--fleet", help="Re-probe configured local and SSH nodes with per-node binaries and UUIDs")
    p_fl_disc.add_argument("--site", default="site_a", help="Site ID to assign discovered hosts (default: site_a)")
    p_fl_disc.add_argument("--user", default=None, help="Default SSH username")
    p_fl_disc.add_argument("--port", type=int, default=22, help="Default SSH port (default: 22)")
    p_fl_disc.add_argument("--proxy-jump", default=None, help="Optional safe SSH ProxyJump (-J) specification")
    p_fl_disc.add_argument("--identity-file", default=None, help="Optional safe SSH identity file (-i) path")
    p_fl_disc.add_argument("--cuda-xray-bin", default="cuda-xray", help="Remote cuda-xray binary path (default: cuda-xray)")
    p_fl_disc.add_argument("--out", default=None, help="Write validated draft cuda-xray-fleet/1 JSON to file")
    p_fl_disc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")

    p_fl_pr = fl_sub.add_parser("profile", help="Run supervised remote profile on a single fleet node")
    _add_fleet_common_args(p_fl_pr)
    p_fl_pr.add_argument("extra_args", nargs=argparse.REMAINDER, help="Remote profile passthrough arguments after --")

    p_fl_pk = fl_sub.add_parser("pick", help="Run supervised remote ABBA pick on a single fleet node")
    _add_fleet_common_args(p_fl_pk)
    p_fl_pk.add_argument("extra_args", nargs=argparse.REMAINDER, help="Optional remote pick passthrough arguments after --")

    p_fl_cb = fl_sub.add_parser("comm-bench", help="Run intra-site collective comm-bench across a fleet cluster")
    _add_fleet_common_args(p_fl_cb)
    p_fl_cb.add_argument("extra_args", nargs=argparse.REMAINDER, help="Optional remote comm-bench passthrough arguments after --")

    p_fl.set_defaults(func=_cmd_fleet)

    # arch-check
    p_arch = sub.add_parser("arch-check", help="Offline cross-arch portability check (sm_120/120a/120f <-> sm_121/121a, host ELF ISA, roofline/L2/wave shifts, receipt target binding)")
    p_arch.add_argument("--input", default=None, help="Path to .cu, .ptx, .cubin, .o, .so, or ELF binary to inspect")
    p_arch.add_argument("--entry", default=None, help="Optional kernel entry symbol to verify coverage for")
    p_arch.add_argument("--analyze-json", default=None, help="Optional cuda-xray-analyze/1 JSON report")
    p_arch.add_argument("--receipt", default=None, help="Optional diff-test/pick/dossier receipt JSON to verify against target")
    p_arch.add_argument("--source-chip", default=None, help="Source curated GPU SKU (e.g. rtx_5090)")
    p_arch.add_argument("--source-arch", default=None, help="Source SM architecture (e.g. sm_120, sm_120a, sm_120f, sm_121a)")
    p_arch.add_argument("--source-host-isa", default=None, help="Source host ISA (x86_64/amd64 or aarch64/arm64)")
    p_arch.add_argument("--target-chip", default=None, help="Target curated GPU SKU (e.g. gb10)")
    p_arch.add_argument("--target-arch", default=None, help="Target SM architecture (e.g. sm_121a, sm_120f)")
    p_arch.add_argument("--target-host-isa", default=None, help="Target host ISA (x86_64/amd64 or aarch64/arm64)")
    p_arch.add_argument("--target-device-uuid", default=None, help="Target GPU UUID for receipt binding")
    p_arch.add_argument("--grid-ctas", type=int, default=None, help="Total grid CTAs for wave quantization shift modeling")
    p_arch.add_argument("--resident-ctas-per-sm", type=int, default=None, help="Resident CTAs per SM for wave quantization modeling")
    p_arch.add_argument("--dynamic-smem-bytes", type=int, default=None, help="Dynamic shared memory bytes per CTA for launch feasibility check")
    p_arch.add_argument("--mem-pressure-json", default=None, help="Optional host memory/cgroup pressure JSON snapshot (e.g. GB10 unified memory)")
    p_arch.add_argument("--host-diagnostics", action="store_true", help="Include read-only host CPU/L3, 64 KiB UVM/buddyinfo, clock-latch, and RTC-sync diagnostics")
    p_arch.add_argument("--cuobjdump", default=None, help="Optional explicit path to cuobjdump binary")
    p_arch.add_argument("--ptxas-diff", action="store_true", help="Run dual-ptxas 13.0/13.1 spill-clue & register-cliff diff on .ptx/.cu input")
    p_arch.add_argument("--ptxas-13-0", default=None, help="Explicit path to CUDA 13.0 ptxas binary for dual-ptxas diff")
    p_arch.add_argument("--ptxas-13-1", default=None, help="Explicit path to CUDA 13.1 ptxas binary for dual-ptxas diff")
    p_arch.add_argument("--ptxas-log-13-0", default=None, help="Pre-captured CUDA 13.0 ptxas -v verbose log path")
    p_arch.add_argument("--ptxas-log-13-1", default=None, help="Pre-captured CUDA 13.1 ptxas -v verbose log path")
    p_arch.add_argument("--block-threads", type=int, default=256, help="Block size for register-cliff occupancy modeling (default: 256)")
    p_arch.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_arch.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_arch.set_defaults(func=_cmd_arch_check)

    # verify-sync (alias: lachesis-check)
    p_vs = sub.add_parser(
        "verify-sync",
        aliases=["lachesis-check"],
        help="CPU-only formal PTX decode audit and parameterized sync-litmus verification via Lachesis + evtchk (zero hand-written Lean)",
    )
    p_vs.add_argument("--from-ptx", default=None, help="Auto-extract sync parameters from .ptx entry, run Mode A decode audit, and execute matched Mode B litmus templates")
    p_vs.add_argument("--ptx", default=None, help="Mode A: Path to .ptx module to slice and decode-audit")
    p_vs.add_argument("--cu", default=None, help="Mode A: Path to .cu source to compile to PTX on CPU and decode-audit (add --extract-templates for Mode A+B extraction)")
    p_vs.add_argument("--extract-templates", action="store_true", help="With --cu or --ptx: deterministically extract Mode B template parameters from PTX and execute matched templates alongside Mode A")
    p_vs.add_argument("--allow-param-overrides", action="store_true", help="Explicitly permit --param/--params-json overrides on top of --from-ptx/--extract-templates (refused by default to prevent drift)")
    p_vs.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture for --cu compilation (default: sm_120a)")
    p_vs.add_argument("--entry", default=None, help="Kernel .entry symbol (exact or unambiguous substring) to slice out of multi-entry PTX")
    p_vs.add_argument("--allow-blackwell-shims", action="store_true", help="Apply explicit dependency-preserving shims for unpatched evtchk (Blackwell/INT8 MMA, bar.red, cache hints; transparently reported in receipt)")
    p_vs.add_argument("--strict-bra-uni", action="store_true", help="Fail closed (exit 2) when guarded bra.uni (D-UNI) warnings are reported")
    p_vs.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for --cu compilation")
    p_vs.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for --cu compilation")
    p_vs.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for --cu compilation")
    p_vs.add_argument("--list-entries", action="store_true", help="List .entry kernel symbols in --ptx as JSON and exit")
    p_vs.add_argument("--template", default=None, help="Mode B: Parameterized sync-litmus template (cta-barsync, cpasync-ring, tma-mbarrier-ring, splitkv-cross-cta, atomic-global-reduce)")
    p_vs.add_argument("--param", action="append", default=[], help="Repeatable template parameter override: key=value")
    p_vs.add_argument("--params-json", default=None, help="JSON object string or file path of template parameters")
    p_vs.add_argument("--emit-litmus", default=None, help="Optional path to write generated .litmus text for inspection")
    p_vs.add_argument("--litmus", default=None, help="Mode B: Path to an existing .litmus file to check with evtchk")
    p_vs.add_argument("--audit", action="store_true", help="Run evtchk --audit against the Lean model definitions (Mode B)")
    p_vs.add_argument("--match-expect", action="store_true", help="For --litmus files: exit 0 when evtchk mark is PASS (including negative expect-bad tests)")
    p_vs.add_argument("--list-templates", action="store_true", help="List available sync-litmus templates and parameters as JSON")
    p_vs.add_argument("--install-hint", action="store_true", help="Print reproducible CPU-only ARM64/x86_64 Lean 4 evtchk build instructions")
    p_vs.add_argument("--evtchk-bin", default=None, help="Explicit path to Lachesis evtchk binary (else CUDA_XRAY_EVTCHK, PATH, or default search)")
    p_vs.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Timeout in seconds for evtchk (default: 30)")
    p_vs.add_argument("--check-s", type=int, default=DEFAULT_CHECK_S, help="Per-run witness certification limit in seconds for evtchk --check-s (default: 5)")
    p_vs.add_argument("--out", default=None, help="Write full JSON report to file and print concise summary to stdout")
    p_vs.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")
    p_vs.set_defaults(func=_cmd_verify_sync)

    # lean-proof (auto-gated agent-authored Lean 4 graduation proof path)
    p_lp = sub.add_parser(
        "lean-proof",
        help="CPU-only auto-gated agent-authored Lean 4 graduation proof workflow (gate, scaffold, check)",
    )
    lp_sub = p_lp.add_subparsers(dest="lean_proof_cmd", required=True)

    p_lp_gate = lp_sub.add_parser(
        "gate",
        help="Run the 4-check automatic eligibility gate (stage, kernel class, agent tier + toolchain, circuit breaker)",
    )
    p_lp_gate.add_argument("--ptx", default=None, help="Path to .ptx module")
    p_lp_gate.add_argument("--cu", default=None, help="Path to .cu source (compiled to PTX on CPU)")
    p_lp_gate.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture for --cu (default: sm_120a)")
    p_lp_gate.add_argument("--entry", default=None, help="Kernel .entry symbol (exact or unambiguous substring)")
    p_lp_gate.add_argument("--pick-json", default=None, help="Optional verified cuda-xray pick result JSON")
    p_lp_gate.add_argument("--diff-receipt", default=None, help="Optional passing cuda-xray diff-test receipt JSON")
    p_lp_gate.add_argument("--graduation", action="store_true", help="Explicitly declare graduation/shipping stage")
    p_lp_gate.add_argument("--agent-tier", default="auto", choices=ALLOWED_AGENT_TIERS, help="Agent capability tier (default: auto)")
    p_lp_gate.add_argument("--lachesis-root", default=None, help="Read-only path to pre-built Lachesis Lean 4 project root")
    p_lp_gate.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS, help="Circuit-breaker max attempts (default: 3)")
    p_lp_gate.add_argument("--max-wall-seconds", type=float, default=DEFAULT_MAX_WALL_SECONDS, help="Circuit-breaker max wall seconds (default: 300)")
    p_lp_gate.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for --cu compilation")
    p_lp_gate.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for --cu compilation")
    p_lp_gate.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for --cu compilation")
    p_lp_gate.add_argument("--out", default=None, help="Write full JSON gate report to file and print concise summary to stdout")
    p_lp_gate.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")

    p_lp_scaf = lp_sub.add_parser(
        "scaffold",
        help="Generate a compiling Lean 4 graduation proof skeleton (verified Lachesis imports + budget state.json)",
    )
    p_lp_scaf.add_argument("--ptx", default=None, help="Path to .ptx module")
    p_lp_scaf.add_argument("--cu", default=None, help="Path to .cu source (compiled to PTX on CPU)")
    p_lp_scaf.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture for --cu (default: sm_120a)")
    p_lp_scaf.add_argument("--entry", default=None, help="Kernel .entry symbol (exact or unambiguous substring)")
    p_lp_scaf.add_argument("--kind", default="auto", choices=ALLOWED_PROOF_KINDS, help="Proof skeleton kind (default: auto)")
    p_lp_scaf.add_argument("--out", required=True, help="Output path for generated .lean proof skeleton")
    p_lp_scaf.add_argument("--state-out", default=None, help="Optional path for budget state.json (default: <out>.state.json)")
    p_lp_scaf.add_argument("--lachesis-root", default=None, help="Read-only path to pre-built Lachesis Lean 4 project root")
    p_lp_scaf.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS, help="Circuit-breaker max attempts (default: 3)")
    p_lp_scaf.add_argument("--max-wall-seconds", type=float, default=DEFAULT_MAX_WALL_SECONDS, help="Circuit-breaker max wall seconds (default: 300)")
    p_lp_scaf.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for --cu compilation")
    p_lp_scaf.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for --cu compilation")
    p_lp_scaf.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for --cu compilation")
    p_lp_scaf.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")

    p_lp_chk = lp_sub.add_parser(
        "check",
        help="Check a Lean 4 proof with hard 3-attempt/5-minute circuit breaker, escape-hatch scan, and fast single-file `lake env lean`",
    )
    p_lp_chk.add_argument("--lean", required=True, help="Path to Lean 4 proof file (.lean)")
    p_lp_chk.add_argument("--state", default=None, help="Optional budget tracker state.json path")
    p_lp_chk.add_argument("--lachesis-root", default=None, help="Read-only path to pre-built Lachesis Lean 4 project root")
    p_lp_chk.add_argument("--max-attempts", type=int, default=None, help="Max allowed attempts before LEAN_BUDGET_EXCEEDED (default: state or 3)")
    p_lp_chk.add_argument("--timeout-s", type=float, default=DEFAULT_LEAN_TIMEOUT_S, help="Per-attempt `lake env lean` timeout in seconds (default: 120)")
    p_lp_chk.add_argument("--max-wall-seconds", type=float, default=None, help="Max total wall-clock budget in seconds (default: state or 300)")
    p_lp_chk.add_argument("--out", default=None, help="Write full JSON receipt to file and print concise summary to stdout")
    p_lp_chk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output (default)")

    p_lp.set_defaults(func=_cmd_lean_proof)

    # Flagship Native Agent Workflow: next, dev-check, graduate
    p_nxt = sub.add_parser(
        "next",
        help="Hierarchical Amdahl priority engine: rank #1 bottleneck, classify 4-tier ladder, soft ROI rotation & stateful coach",
    )
    p_nxt.add_argument("target", help="Path to nsys .sqlite, NCU/nsys .csv[.gz], or cuda-xray profile .json")
    p_nxt.add_argument("--compare", default=None, help="Optional baseline trace/profile to diff against (e.g. candidate vs baseline)")
    p_nxt.add_argument("--chip", default=None, help="Optional GPU SKU for L2/SM sizing (e.g. rtx_pro_6000_blackwell, rtx_5090, gb10)")
    p_nxt.add_argument("--src-dir", default=None, help="Optional source root to map #1 hotspot directly to a .cu/.ptx file")
    p_nxt.add_argument("--top-n", type=int, default=5, help="Number of top kernels to include in report (default: 5)")
    p_nxt.add_argument("--decode-only", action="store_true", help="Auto-trim initial and interleaved eager prefill bursts (NVTX decode / multi-phase CUDA Graph steady state) and report trimmed window")
    p_nxt.add_argument("--prefill", action="store_true", help="Inspect prefill bursts without stripping prefill kernels; enables PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE & TC SOL audit")
    p_nxt.add_argument("--all-phases", action="store_true", help="Inspect all trace phases (prefill + decode + draft + verify) without stripping prefill bursts")
    p_nxt.add_argument("--prefill-tokens", type=int, default=None, help="Optional prefill prompt token count for analytical prefill TC SOL roofline calculation")
    p_nxt.add_argument("--active-params-b", type=float, default=None, help="Optional active model parameters in billions for analytical prefill TC SOL calculation")
    p_nxt.add_argument("--drafter-regex", default=None, help="Optional regex identifying speculative drafter kernels in trace or packed CUDA graphs")
    p_nxt.add_argument("--drafter-bpw", type=float, default=None, help="Optional drafter bits-per-weight (e.g. 6.0) for DRAFTER_AUDIT oversized check")
    p_nxt.add_argument("--drafter-launches", type=int, default=None, help="Optional drafter launch count per step override for DRAFTER_AUDIT unfused check")
    p_nxt.add_argument("--nvtx-range", default=None, help="Scope strictly to kernels inside NVTX ranges matching this regex")
    p_nxt.add_argument("--after-kernel", default=None, help="Scope strictly to kernels starting after the last occurrence of a kernel matching this regex")
    p_nxt.add_argument("--min-ts-ms", type=float, default=None, help="Lower timestamp bound in trace milliseconds")
    p_nxt.add_argument("--max-ts-ms", type=float, default=None, help="Upper timestamp bound in trace milliseconds")
    p_nxt.add_argument("--state-file", default=None, help="Optional stateful coach session JSON (e.g. .cuda-xray/session_state.json)")
    p_nxt.add_argument("--active-bytes-gb", type=float, default=None, help="Optional active step memory footprint in GB for analytical BW roofline estimation")
    p_nxt.add_argument("--out", "--json-out", dest="out", default=None, help="Write full JSON report to file")
    p_nxt.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of the plain-text Agent Action Card")
    p_nxt.set_defaults(func=_cmd_next)

    p_dc = sub.add_parser(
        "dev-check",
        help="Fast (<0.5s cached) zero-ceremony CPU inner-loop check: PTX/cubin-meta cache, spills/baseline diff, Blackwell linter, gated verify-sync -> GO_TO_GPU or FIX_BEFORE_GPU",
    )
    p_dc.add_argument("target", help="Path to edited .cu or .ptx file")
    p_dc.add_argument("--mode", default="dev", choices=("dev",), help="Execution mode (default: dev)")
    p_dc.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a or derived from --chip)")
    p_dc.add_argument("--chip", default=None, help="Optional curated GPU SKU")
    p_dc.add_argument("--entry", "--kernel", dest="entry", default=None, help="Kernel entry symbol or filter")
    p_dc.add_argument("--baseline", default=None, help="Optional previous dev-check .json, .cu, or .ptx to flag spill or register regressions")
    p_dc.add_argument("--block-threads", type=int, default=256, help="Block size for occupancy model (default: 256)")
    p_dc.add_argument("--dynamic-smem-bytes", type=int, default=0, help="Dynamic shared memory bytes per block (default: 0)")
    p_dc.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for .cu compilation")
    p_dc.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for .cu compilation")
    p_dc.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for .cu compilation")
    p_dc.add_argument("--allow-blackwell-shims", action="store_true", help="Allow dependency-preserving Blackwell shims for unpatched evtchk")
    p_dc.add_argument("--strict-bra-uni", action="store_true", help="Fail closed on guarded bra.uni warnings")
    p_dc.add_argument("--allow-spills", action="store_true", help="Downgrade non-zero spills to warning (baseline spill regression still blocks)")
    p_dc.add_argument("--sass", action="store_true", help="Explicitly run entry-scoped cuobjdump --dump-sass (skipped by default for <0.5s dev-check)")
    p_dc.add_argument("--evtchk-bin", default=None, help="Explicit path to Lachesis evtchk binary")
    p_dc.add_argument("--cache-dir", default=None, help="Override PTX cache directory (default: ~/.cache/cuda-xray/ptx-cache)")
    p_dc.add_argument("--no-cache", action="store_true", help="Bypass PTX/cubin cache for this run")
    p_dc.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Timeout in seconds for evtchk (default: 30)")
    p_dc.add_argument("--check-s", type=int, default=DEFAULT_CHECK_S, help="Per-run witness limit for evtchk (default: 5)")
    p_dc.add_argument("--out", default=None, help="Write full JSON report to file")
    p_dc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of compact summary")
    p_dc.set_defaults(func=_cmd_dev_check)

    p_gr = sub.add_parser(
        "graduate",
        help="Strict ship gate ONLY for winning candidates (>= +3%%): pins commit/PTX/binary SHA, strict verify-sync, ABBA timing, KL=0.0 parity, and auto-gated lean-proof",
    )
    p_gr.add_argument("--mode", default="graduate", choices=("graduate",), help="Execution mode (default: graduate)")
    p_gr.add_argument("--ptx", default=None, help="Path to winning .ptx file")
    p_gr.add_argument("--cu", default=None, help="Path to winning .cu file")
    p_gr.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a)")
    p_gr.add_argument("--entry", default=None, help="Kernel .entry symbol")
    p_gr.add_argument("--pick-json", default=None, help="Verified ABBA timing receipt JSON (required for GRADUATED)")
    p_gr.add_argument("--diff-receipt", default=None, help="Verified parity/KL=0.0 receipt JSON (required for GRADUATED)")
    p_gr.add_argument("--binary", default=None, help="Winning compiled binary to rehash (required for GRADUATED)")
    p_gr.add_argument("--lean-receipt", default=None, help="Optional PROVED lean-proof check receipt JSON")
    p_gr.add_argument("--min-gain-pct", type=float, default=3.0, help="Minimum measured speedup percentage to graduate (default: 3.0)")
    p_gr.add_argument("--parity-mode", default=DEFAULT_PARITY_MODE, choices=CLI_PARITY_MODES, help="Parity mode: kl_tol (default for FP16/BF16/TC inference) or bit_exact")
    p_gr.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL, help=f"Maximum allowed KL divergence in kl_tol mode (default: {DEFAULT_MAX_KL})")
    p_gr.add_argument("--state-file", default=None, help="Optional stateful coach session JSON to record graduation/salvage/variance verdict")
    p_gr.add_argument("--require-clean-git", action="store_true", help="Fail graduation if git working tree has uncommitted changes")
    p_gr.add_argument("--baseline-kind", default="autotuned", choices=("autotuned", "untuned", "eager"), help="Baseline quality class (default: autotuned; untuned/eager emit PROVISIONAL_MICRO_ONLY)")
    p_gr.add_argument("--require-clean-eviction", action="store_true", help="Require read-only eviction on every timed graduation slot")
    p_gr.add_argument("--breaks-fusion", action="store_true", help="Flag candidate as breaking an existing fused kernel/epilogue boundary (emits PROVISIONAL_MICRO_ONLY)")
    p_gr.add_argument("--agent-tier", default="auto", choices=ALLOWED_AGENT_TIERS, help="Agent capability tier for lean-proof gate (default: auto)")
    p_gr.add_argument("--lachesis-root", default=None, help="Read-only path to pre-built Lachesis Lean 4 project root")
    p_gr.add_argument("--evtchk-bin", default=None, help="Explicit path to Lachesis evtchk binary")
    p_gr.add_argument("--allow-blackwell-shims", action="store_true", help="Allow Blackwell shims for unpatched evtchk")
    p_gr.add_argument("--strict-bra-uni", action="store_true", help="Fail closed on guarded bra.uni warnings")
    p_gr.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for --cu compilation")
    p_gr.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for --cu compilation")
    p_gr.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for --cu compilation")
    p_gr.add_argument("--cache-dir", default=None, help="Override PTX cache directory")
    p_gr.add_argument("--donor-id", default=None, help="Optional external library ID for opt-in write-back on GRADUATED")
    p_gr.add_argument("--out", default=None, help="Write full JSON graduation receipt to file")
    p_gr.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of compact summary")
    p_gr.set_defaults(func=_cmd_graduate)

    # Fast (<10s) standalone kernel inner-loop benchmarker & scaffold generator
    p_bk = sub.add_parser(
        "bench-kernel",
        help="Fast (<10s) standalone kernel inner-loop benchmarker: CPU dev-check pre-gate -> compile/run -> warm median timing + numeric parity -> KEEP/REVERT",
    )
    p_bk.add_argument("--baseline", default=None, help="Baseline standalone .cu source or compiled executable")
    p_bk.add_argument("--candidate", default=None, help="Candidate standalone .cu source or compiled executable")
    p_bk.add_argument("--runner", default=None, help="Optional runner command template (supports {variant}, {binary}, {shape}, {warmup}, {iters}, {out_bin})")
    p_bk.add_argument("--shapes", "--shape", dest="shapes", action="append", default=[], help="Workload shape spec(s): repeatable (--shapes 'M=1,N=4096' --shapes 'M=4,N=4096') or semicolon-separated (--shapes 'M=1,N=4096;M=4,N=4096')")
    p_bk.add_argument("--entry", "--kernel", dest="entry", default=None, help="Kernel entry symbol for CPU dev-check pre-gate")
    p_bk.add_argument("--arch", default="sm_120a", choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a)")
    p_bk.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for .cu compilation")
    p_bk.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for .cu compilation")
    p_bk.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for .cu compilation")
    p_bk.add_argument("--atol", type=float, default=1e-4, help="Absolute parity tolerance (default: 1e-4)")
    p_bk.add_argument("--rtol", type=float, default=1e-4, help="Relative parity tolerance (default: 1e-4)")
    p_bk.add_argument("--parity-mode", default=DEFAULT_PARITY_MODE, choices=CLI_PARITY_MODES, help="Parity mode: kl_tol (default) or bit_exact")
    p_bk.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL, help=f"Maximum allowed KL divergence in kl_tol mode (default: {DEFAULT_MAX_KL})")
    p_bk.add_argument("--min-gain-pct", type=float, default=0.0, help="Minimum standalone speedup percent to KEEP (default: 0.0)")
    p_bk.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5)")
    p_bk.add_argument("--iters", type=int, default=30, help="Measured timing iterations (default: 30)")
    p_bk.add_argument("--l2-flush-mib", type=int, default=256, help="Default L2 flush size in MiB for --scaffold (default: 256)")
    p_bk.add_argument("--no-gpu", action="store_true", help="Dry-run / CPU-only mode: run dev-check pre-gate without executing on GPU")
    p_bk.add_argument("--dry-run", action="store_true", help="CPU-only dry-run mode (for tournament: pre-gate variants + emit unified harness without GPU execution)")
    p_bk.add_argument("--tournament", action="store_true", help="Multi-variant tournament mode: CPU pre-gate all variants, race survivors in randomized interleaved order against shared FP64 oracle")
    p_bk.add_argument("--variants", action="append", default=[], help="Comma-separated or repeatable candidate variant .cu/.ptx paths for --tournament")
    p_bk.add_argument("--variants-dir", default=None, help="Directory of candidate variant .cu/.ptx files for --tournament")
    p_bk.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed for randomized interleaved tournament schedule (default: 42)")
    p_bk.add_argument("--harness-out", default=None, help="Optional output path for generated unified single-binary tournament .cu harness")
    p_bk.add_argument("--donor-map", default=None, help="Optional JSON map of variant names to external library IDs for opt-in write-back")
    p_bk.add_argument("--donor-id", default=None, help="Optional external library ID for opt-in write-back on --graduate")
    p_bk.add_argument("--allow-spills", action="store_true", help="Downgrade non-zero spills to warning in dev-check pre-gate")
    p_bk.add_argument("--skip-dev-check", action="store_true", help="Skip CPU dev-check pre-gate (for precompiled binaries)")
    p_bk.add_argument("--scaffold", default=None, help="Emit a ready-to-fill standalone .cu benchmark harness (or unified tournament harness with --tournament)")
    p_bk.add_argument("--graduate", action="store_true", help="One-command graduation: auto-resolve mangled entry -> diff-test -> cold-L2 rotated ABBA pick -> verify-sync -> signed GRADUATED receipt")
    p_bk.add_argument("--dry-run-plan", action="store_true", help="With --graduate: resolve entry and emit ephemeral diff_spec + execution plan on CPU without touching GPU")
    p_bk.add_argument("--chip", default=None, help="Optional GPU SKU for --graduate telemetry thresholds (e.g. gb10, rtx_5090)")
    p_bk.add_argument("--rounds", type=int, default=3, help="ABBA pick rounds for --graduate (default: 3)")
    p_bk.add_argument("--output-elements", default=None, help="Explicit output element count or shape expression (e.g. 2048 or 'T*K') for --graduate")
    p_bk.add_argument("--max-clock-drift-pct", type=float, default=None, help="Override SM clock drift threshold percent for --graduate ABBA pick")
    p_bk.add_argument("--fuzz-odd-tails", action="store_true", help="Append odd-block and non-power-of-2 tail shapes (M=1,3,15,17; odd N>>7 incl. 384 and 202112)")
    p_bk.add_argument("--baseline-kind", default="autotuned", choices=("autotuned", "untuned", "eager"), help="Baseline quality class for --graduate (default: autotuned; untuned/eager emit PROVISIONAL_MICRO_ONLY)")
    p_bk.add_argument("--require-clean-eviction", action="store_true", help="Require read-only eviction on every timed graduation slot")
    p_bk.add_argument("--breaks-fusion", action="store_true", help="Flag candidate as breaking an existing fused kernel/epilogue boundary (emits PROVISIONAL_MICRO_ONLY)")
    p_bk.add_argument("--cuobjdump", default=None, help="Optional explicit path to cuobjdump binary for --graduate diff-test")
    p_bk.add_argument("--cache-dir", default=None, help="Override PTX/binary cache directory")
    p_bk.add_argument("--out", default=None, help="Write scaffold .cu (with --scaffold) or full JSON report to file")
    p_bk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of compact 5-line verdict")
    p_bk.set_defaults(func=_cmd_bench_kernel)

    # evolve (MAP-Elites multi-island evolutionary archive)
    p_ev = sub.add_parser(
        "evolve",
        help="MAP-Elites multi-island evolutionary kernel archive (record, grid, prompt)",
    )
    ev_sub = p_ev.add_subparsers(dest="evolve_cmd", required=True)

    p_ev_rec = ev_sub.add_parser("record", help="Record a candidate kernel into its MAP-Elites behavioral niche")
    p_ev_rec.add_argument("--archive", required=True, help="Path to MAP-Elites JSONL archive (e.g. .cuda-xray/archive/<kernel>.jsonl)")
    p_ev_rec.add_argument("--variant-id", required=True, help="Unique candidate variant identifier")
    p_ev_rec.add_argument("--source", default=None, help="Path to candidate .cu or .ptx source file")
    p_ev_rec.add_argument("--us", type=float, required=True, help="Measured kernel latency in microseconds")
    p_ev_rec.add_argument("--regs", type=int, required=True, help="Registers per thread")
    p_ev_rec.add_argument("--smem-bytes", type=int, required=True, help="Shared memory bytes per CTA")
    p_ev_rec.add_argument("--spills", type=int, default=0, help="Local-memory spill bytes/ops (default: 0)")
    p_ev_par = p_ev_rec.add_mutually_exclusive_group(required=True)
    p_ev_par.add_argument("--parity-pass", dest="parity_pass", action="store_true", help="Mark candidate as parity-verified")
    p_ev_par.add_argument("--parity-fail", dest="parity_pass", action="store_false", help="Mark candidate as parity-failed (stored for contrastive reflection)")
    p_ev_rec.add_argument("--island", default=None, help="Optional explicit strategy island (auto-classified if omitted)")
    p_ev_rec.add_argument("--notes", default="", help="Optional candidate notes or failure diagnosis")
    p_ev_rec.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_ev_grid = ev_sub.add_parser("grid", help="Display occupied MAP-Elites niches, island champions, and unexplored targets")
    p_ev_grid.add_argument("--archive", required=True, help="Path to MAP-Elites JSONL archive")
    p_ev_grid.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_ev_pr = ev_sub.add_parser("prompt", help="Generate crossover/mutate/contrastive optimization prompt with experience tricks")
    p_ev_pr.add_argument("--archive", required=True, help="Path to MAP-Elites JSONL archive")
    p_ev_pr.add_argument("--mode", default="crossover", choices=PROMPT_MODES, help="Prompt synthesis mode (default: crossover)")
    p_ev_pr.add_argument("--arch", default="sm_120a", choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a)")
    p_ev_pr.add_argument("--bottleneck", default=None, choices=VALID_BOTTLENECKS, help="Optional bottleneck filter for experience retrieval")
    p_ev_pr.add_argument("--family", default=None, choices=VALID_FAMILIES, help="Optional kernel family filter for experience retrieval")
    p_ev_pr.add_argument("--experience-db", default=None, help="Optional custom experience JSONL DB path")
    p_ev_pr.add_argument("--top-k", type=int, default=4, help="Number of experience tricks to embed (default: 4)")
    p_ev_pr.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_ev.set_defaults(func=_cmd_evolve)

    # experience (local hardware optimization experience library)
    p_exp = sub.add_parser(
        "experience",
        help="Local hardware optimization experience library with BM25/tag ranking (query, add)",
    )
    exp_sub = p_exp.add_subparsers(dest="experience_cmd", required=True)

    p_exp_q = exp_sub.add_parser("query", help="Query built-in Blackwell/Ada/Ampere + local optimization lessons")
    p_exp_q.add_argument("--arch", required=True, choices=TARGET_ARCHS, help="Target SM architecture (e.g. sm_120a, sm_121a)")
    p_exp_q.add_argument("--bottleneck", required=True, choices=VALID_BOTTLENECKS, help="Primary bottleneck class")
    p_exp_q.add_argument("--family", default=None, choices=VALID_FAMILIES, help="Optional kernel family filter")
    p_exp_q.add_argument("--query", default=None, help="Optional extra free-text keywords for BM25 ranking")
    p_exp_q.add_argument("--top-k", type=int, default=5, help="Maximum lessons to return (default: 5)")
    p_exp_q.add_argument("--db", default=None, help="Optional local user experience JSONL path")
    p_exp_q.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_exp_add = exp_sub.add_parser("add", help="Append a verified optimization lesson to the local experience JSONL")
    p_exp_add.add_argument("--arch", required=True, help="Target SM architecture(s), comma-separated (e.g. sm_120a or sm_120a,sm_121a)")
    p_exp_add.add_argument("--bottleneck", required=True, choices=VALID_BOTTLENECKS, help="Primary bottleneck class")
    p_exp_add.add_argument("--family", required=True, choices=VALID_FAMILIES, help="Kernel family")
    p_exp_add.add_argument("--title", required=True, help="Short lesson title")
    p_exp_add.add_argument("--do", dest="do_text", required=True, help="Recommended optimization action")
    p_exp_add.add_argument("--avoid", dest="avoid_text", required=True, help="Anti-pattern to avoid")
    p_exp_add.add_argument("--gain-pct", type=float, required=True, help="Measured speedup percentage")
    p_exp_add.add_argument("--evidence", default="", help="Optional measurement/profiling provenance note")
    p_exp_add.add_argument("--db", default=None, help="Optional local user experience JSONL path")
    p_exp_add.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_exp.set_defaults(func=_cmd_experience)

    # surrogate (static PTX roofline surrogate & uGraph CTA fusion hints)
    p_sur = sub.add_parser(
        "surrogate",
        help="CPU-only static PTX roofline pre-screening (score) and nsys uGraph CTA fusion detector (fusion-hints)",
    )
    sur_sub = p_sur.add_subparsers(dest="surrogate_cmd", required=True)

    p_sur_sc = sur_sub.add_parser("score", help="Score a PTX file on CPU (<1s) and emit PROMISING/NEUTRAL/DOMINATED_REJECT")
    p_sur_sc.add_argument("ptx_path", nargs="?", default=None, help="Candidate PTX file path (positional or via --ptx)")
    p_sur_sc.add_argument("--ptx", dest="ptx_opt", default=None, help="Candidate PTX file path (alternative to positional ptx_path)")
    p_sur_sc.add_argument("--arch", default="sm_120a", choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a)")
    p_sur_sc.add_argument("--baseline-ptx", default=None, help="Optional baseline PTX file for relative pre-screening")
    p_sur_sc.add_argument("--entry", default=None, help="Optional kernel .entry symbol selector")
    p_sur_sc.add_argument("--block-threads", type=int, default=256, help="Assumed threads/block if PTX lacks .maxntid (default: 256)")
    p_sur_sc.add_argument("--dynamic-smem-bytes", type=int, default=0, help="Dynamic shared memory bytes/CTA (default: 0)")
    p_sur_sc.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_sur_fh = sur_sub.add_parser("fusion-hints", help="Scan nsys SQLite trace for consecutive short memory-bound CTA fusion candidates")
    p_sur_fh.add_argument("--sqlite", required=True, help="Path to Nsight Systems .sqlite trace")
    p_sur_fh.add_argument("--min-gap-us", "--max-gap-us", dest="min_gap_us", type=float, default=15.0, help="Inter-kernel gap threshold window in microseconds (default: 15.0)")
    p_sur_fh.add_argument("--top-k", type=int, default=8, help="Maximum ranked fusion chains to return (default: 8)")
    p_sur_fh.add_argument("--arch", default="sm_120a", choices=TARGET_ARCHS, help="Target SM architecture for analytical DRAM traffic estimate (default: sm_120a)")
    p_sur_fh.add_argument("--max-kernel-us", type=float, default=150.0, help="Maximum single-kernel duration (us) eligible for CTA fusion (default: 150.0)")
    p_sur_fh.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_sur.set_defaults(func=_cmd_surrogate)

    # fuzz-spec (anti-reward-hacking multi-shape & edge-case fuzz suite)
    p_fz = sub.add_parser(
        "fuzz-spec",
        help="Generate KernelBench-style anti-reward-hacking fuzz cases and optional standalone C++/CUDA verification header",
    )
    p_fz.add_argument("--op", required=True, choices=FUZZ_SUPPORTED_OPS, help="Target kernel operator family")
    p_fz.add_argument("--shapes", required=True, help="Nominal shape spec (e.g. '128,4096,4096' or 'M=1,N=4096,K=14336')")
    p_fz.add_argument("--seed", type=int, default=42, help="Deterministic master RNG seed (default: 42)")
    p_fz.add_argument("--emit-header", default=None, help="Optional output path for standalone C++/CUDA verification header (.cuh)")
    p_fz.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    p_fz.set_defaults(func=_cmd_fuzz_spec)

    # Multi-kernel parallel authoring: split-plan & attribute-nsys
    p_sp = sub.add_parser(
        "split-plan",
        help="Plan orthogonal parallel single-kernel worker slices from `next` JSON or `nsys` SQLite with shared-TU collision detection",
    )
    p_sp.add_argument("--next-json", default=None, help="Path to `cuda-xray next --json` output file")
    p_sp.add_argument("--sqlite", default=None, help="Path to Nsight Systems `.sqlite` trace")
    p_sp.add_argument("--src-dir", default=None, help="Optional source root directory to map kernels to `.cu` translation units")
    p_sp.add_argument("--chip", default=None, help="Optional curated GPU SKU")
    p_sp.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture")
    p_sp.add_argument("--max-slices", type=int, default=5, help="Maximum orthogonal worker slices to emit (default: 5)")
    p_sp.add_argument("--context-budget-tokens", type=int, default=50000, help="Per-worker context budget in tokens (default: 50000)")
    p_sp.add_argument("--timeout-min", type=int, default=15, help="Per-worker target timeout in minutes (default: 15)")
    p_sp.add_argument("--min-share-pct", type=float, default=0.0, help="Minimum GPU kernel share percent to include a slice (default: 0.0)")
    p_sp.add_argument("--min-standalone-gain-pct", type=float, default=10.0, help="Standalone bench-kernel win exit criterion percent (default: 10.0)")
    p_sp.add_argument("--out", default=None, help="Write full JSON split-plan to file")
    p_sp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")
    p_sp.set_defaults(func=_cmd_split_plan)

    p_an_ns = sub.add_parser(
        "attribute-nsys",
        help="1-pass attribution across baseline vs merged `nsys` SQLite traces with untouched-kernel spillover / interaction detection",
    )
    p_an_ns.add_argument("--baseline", required=True, help="Baseline Nsight Systems `.sqlite` trace")
    p_an_ns.add_argument("--merged", required=True, help="Merged Nsight Systems `.sqlite` trace")
    p_an_ns.add_argument("--edited-kernels", action="append", default=[], help="Comma-separated or repeatable edited kernel names to separate from untouched neighbors")
    p_an_ns.add_argument("--spillover-threshold-pct", type=float, default=2.0, help="Percent shift threshold on untouched kernels to flag spillover/interaction (default: 2.0)")
    p_an_ns.add_argument("--rounds-baseline", type=int, default=1, help="Number of decode rounds in baseline trace for us/round normalization (default: 1)")
    p_an_ns.add_argument("--rounds-merged", type=int, default=1, help="Number of decode rounds in merged trace for us/round normalization (default: 1)")
    p_an_ns.add_argument("--decode-only", action="store_true", help="Auto-trim initial prefill burst on both traces before attribution")
    p_an_ns.add_argument("--nvtx-range", default=None, help="Scope both traces strictly to NVTX ranges matching this regex")
    p_an_ns.add_argument("--after-kernel", default=None, help="Scope both traces strictly after the last kernel matching this regex")
    p_an_ns.add_argument("--min-ts-ms", type=float, default=None, help="Lower timestamp bound in trace milliseconds")
    p_an_ns.add_argument("--max-ts-ms", type=float, default=None, help="Upper timestamp bound in trace milliseconds")
    p_an_ns.add_argument("--out", default=None, help="Write full JSON attribution report to file")
    p_an_ns.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")
    p_an_ns.set_defaults(func=_cmd_attribute_nsys)

    # Warm-server runtime `--exp` ablation & 2-stage interaction attribution
    p_ab = sub.add_parser(
        "ablate",
        help="Runtime `--exp` warm-server ablation (LOO, Plackett-Burman, Resolution IV foldover, 2^k factorial) & interaction attribution",
    )
    ab_sub = p_ab.add_subparsers(dest="ablate_cmd", required=True)

    decode = ab_sub.add_parser("compare-decode", help="Audit paired c1 decode repeats across disjoint panels")
    decode.add_argument("--receipts", required=True, help="Directory holding ordered repeat receipts")
    formats = decode.add_mutually_exclusive_group()
    formats.add_argument("--capped-abba", metavar="PINS.json", help="Audit capped short ABBA decode panels")
    formats.add_argument("--capped-pairs", metavar="PINS.json", help="Audit capped single-pass M1 and D3 panels")
    formats.add_argument("--spark-pairs", metavar="PINS.json", help="Audit a pinned Spark M1 or D3 ABBA panel")

    concurrency = ab_sub.add_parser("compare-concurrency", help="Audit paired cold and warm wall throughput")
    concurrency.add_argument("--cache-mode", choices=("cold", "warm"),
                             help="Audit one pinned M1 vs D3 mode with strict cache and launch matching")
    concurrency.add_argument("--same-core-m1-vs-d3", metavar="PINS.json",
                             help="Compare M1 and D3 candidate waves using operator-supplied receipt and core hashes")
    concurrency.add_argument("--require-matched-launches", action="store_true",
                             help="Exit 2 if any pair lacks equal, explicit prefill launch counts")
    concurrency.add_argument("--timing-refresh-sensitivity", action="store_true",
                             help="Audit equal-count and zero-refresh subsets of launch-matched waves")
    concurrency.add_argument("--baseline", nargs="+", required=True, help="Ordered control receipts")
    concurrency.add_argument("--candidate", nargs="+", required=True, help="Corresponding candidate receipts")

    mixed = ab_sub.add_parser("compare-mixed-prefill", help="Audit five-domain prefill cohorts and timing leverage")
    mixed.add_argument("--baseline-trace", help="Nsight attribution JSON for the baseline replay")
    mixed.add_argument("--candidate-trace", help="Nsight attribution JSON for the candidate replay")
    mixed.add_argument("--baseline", required=True, help="Baseline five-domain JSON")
    mixed.add_argument("--candidate", required=True, help="Candidate five-domain JSON")

    compare = ab_sub.add_parser("compare-prefill", help="Audit paired cold prefill ladders and emit JSON")
    compare.add_argument("--long-context", action="store_true",
                         help="Also audit split cold, cached replay and long suffix requests")
    compare.add_argument("--baseline", required=True, help="Baseline ladder JSON")
    compare.add_argument("--candidate", required=True, help="Candidate ladder JSON")

    p_ab_plan = ab_sub.add_parser("plan", help="Emit an exact warm-server ablation schedule (`loo`, `pb`, `pb-foldover`, `factorial`)")
    p_ab_plan.add_argument("--toggles", required=True, action="append", help="Comma-separated or repeatable toggle names (e.g. a,b,c)")
    p_ab_plan.add_argument("--design", default="auto", choices=ABLATE_VALID_DESIGNS, help="Experimental design (default: auto)")
    p_ab_plan.add_argument("--direction", default="lower", choices=ABLATE_VALID_DIRECTIONS, help="Optimization direction: lower (latency) or higher (tok/s) (default: lower)")
    p_ab_plan.add_argument("--replicates", type=int, default=1, help="Replicates per design row (default: 1)")
    p_ab_plan.add_argument("--exp-flag-name", default="--exp", help="CLI flag name for experiment toggles (default: --exp)")
    p_ab_plan.add_argument("--out", default=None, help="Write plan JSON to file")
    p_ab_plan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")

    p_ab_run = ab_sub.add_parser("run", help="Execute an ablation plan on a warm server via `--cmd-template` or managed `--server-cmd` + `--probe-cmd`")
    p_ab_run.add_argument("--plan", required=True, help="Path to `ablate plan` JSON file")
    p_ab_run.add_argument("--cmd-template", default=None, help="Command template supporting {exp_flags}, {exp_csv}, {run_id}, {replicate}")
    p_ab_run.add_argument("--probe-cmd", default=None, help="Probe command template supporting {exp_flags}, {exp_csv}, {run_id}, {replicate} (alias for --cmd-template)")
    p_ab_run.add_argument("--server-cmd", default=None, help="Optional persistent warm-server command to start ONCE and reliably tear down in finally:")
    p_ab_run.add_argument("--server-ready-url", default=None, help="HTTP healthcheck URL polled until 2xx before running probes")
    p_ab_run.add_argument("--server-ready-regex", default=None, help="Regex matched against warm-server stdout/stderr to detect readiness")
    p_ab_run.add_argument("--server-startup-timeout", type=float, default=120.0, help="Warm-server startup timeout in seconds (default: 120)")
    p_ab_run.add_argument("--replicates", type=int, default=None, help="Override replicate count per row")
    p_ab_run.add_argument("--metric-key", default=None, help="Optional JSON key to extract from command stdout")
    p_ab_run.add_argument("--timeout-s", type=float, default=120.0, help="Per-invocation timeout in seconds (default: 120)")
    p_ab_run.add_argument("--assert-active", action="append", default=[], help="Repeatable kernel substring that must have >0 captured calls in trace output (fails NOT_ACTIVE otherwise)")
    p_ab_run.add_argument("--nsys-sqlite", default=None, help="Path to captured nsys .sqlite trace for --assert-active verification")
    p_ab_run.add_argument("--nsys-csv", default=None, help="Path to captured nsys .csv trace for --assert-active verification")
    p_ab_run.add_argument("--nsys-summary", default=None, help="Path to captured nsys summary JSON or text stats for --assert-active verification")
    p_ab_run.add_argument("--decode-only", action="store_true", help="Restrict --assert-active sqlite inspection to steady-state decode window")
    p_ab_run.add_argument("--parity-mode", default=DEFAULT_PARITY_MODE, choices=CLI_PARITY_MODES, help="Parity mode for ablation receipts: kl_tol (default) or bit_exact")
    p_ab_run.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL, help=f"Maximum allowed KL divergence in kl_tol mode (default: {DEFAULT_MAX_KL})")
    p_ab_run.add_argument("--out", default=None, help="Write results JSON to file")
    p_ab_run.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")

    p_ab_an = ab_sub.add_parser("analyze", help="Compute main effects, additivity gap, pairwise beta_ij, paired {ms_per_round, tau, tok_s} metrics, and Stage-2 escalation plan")
    p_ab_an.add_argument("--results", required=True, help="Path to ablation results JSON or CSV file")
    p_ab_an.add_argument("--design", default=None, choices=ABLATE_VALID_DESIGNS, help="Optional design override (auto-detected from results)")
    p_ab_an.add_argument("--direction", default=None, choices=ABLATE_VALID_DIRECTIONS, help="Optional direction override: lower or higher")
    p_ab_an.add_argument("--gap-threshold-pct", type=float, default=1.5, help="Relative additivity gap percent threshold for INTERACTION_DETECTED (default: 1.5)")
    p_ab_an.add_argument("--ptx", default=None, help="Optional modified PTX file to check for atom.global.add / red.global.add non-deterministic tau risk")
    p_ab_an.add_argument("--tau-cv-warn-pct", type=float, default=2.5, help="CV(tau) percent threshold for NON_DETERMINISTIC_TAU_WARNING (default: 2.5)")
    p_ab_an.add_argument("--assert-active", action="append", default=[], help="Repeatable kernel substring that must have >0 captured calls in trace output (fails NOT_ACTIVE otherwise)")
    p_ab_an.add_argument("--nsys-sqlite", default=None, help="Path to captured nsys .sqlite trace for --assert-active verification")
    p_ab_an.add_argument("--nsys-csv", default=None, help="Path to captured nsys .csv trace for --assert-active verification")
    p_ab_an.add_argument("--nsys-summary", default=None, help="Path to captured nsys summary JSON or text stats for --assert-active verification")
    p_ab_an.add_argument("--decode-only", action="store_true", help="Restrict --assert-active sqlite inspection to steady-state decode window")
    p_ab_an.add_argument("--donor-map", default=None, help="Optional JSON map of factor names to external library IDs for opt-in write-back")
    p_ab_an.add_argument("--parity-mode", default=DEFAULT_PARITY_MODE, choices=CLI_PARITY_MODES, help="Parity mode for ablation parity/KL checks: kl_tol (default) or bit_exact")
    p_ab_an.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL, help=f"Maximum allowed KL divergence in kl_tol mode (default: {DEFAULT_MAX_KL})")
    p_ab_an.add_argument("--out", default=None, help="Write analysis JSON to file")
    p_ab_an.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")

    p_ab_hdr = ab_sub.add_parser("emit-toggle-header", help="Emit a drop-in zero-overhead runtime `--exp` / env toggle header for C++ or Zig")
    p_ab_hdr.add_argument("--lang", required=True, choices=("cpp", "zig"), help="Target language: cpp or zig")
    p_ab_hdr.add_argument("--toggles", required=True, action="append", help="Comma-separated or repeatable toggle names")
    p_ab_hdr.add_argument("--env-var", default="XRAY_EXP", help="Environment variable fallback name (default: XRAY_EXP)")
    p_ab_hdr.add_argument("--namespace", default="xray_exp", help="C++ namespace name (default: xray_exp)")
    p_ab_hdr.add_argument("--out", default=None, help="Optional output path to write generated header/module")
    p_ab_hdr.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON wrapper to stdout")

    p_ab.set_defaults(func=_cmd_ablate)

    # Fast incremental single-TU rebuild & relink helper
    p_bf = sub.add_parser(
        "build-fast",
        help="Inspect build.ninja / compile_commands.json / CMake / Zig build dirs, detect ccache, plan/run single-TU compile + incremental relink, and log compile vs link time",
    )
    p_bf.add_argument("--build-dir", default=".", help="Path to build directory (default: .)")
    p_bf.add_argument("--tu", default=None, help="Source translation unit file (e.g. src/kernels/foo.cu) to rebuild incrementally")
    p_bf.add_argument("--target", default=None, help="Optional incremental relink target name (e.g. Zig step like 'native')")
    p_bf.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Optional target SM architecture for single-TU nvcc pre-check (e.g. sm_120a)")
    p_bf.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for single-TU nvcc pre-check")
    p_bf.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for single-TU nvcc pre-check")
    p_bf.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for single-TU pre-check")
    p_bf.add_argument("--build-flag", action="append", default=[], help="Extra build-system flag passed to Zig/CMake/Make/Meson (e.g. --build-flag -Dsm=120 --build-flag -Doptimize=fast)")
    p_bf.add_argument("--dry-run", action="store_true", help="Plan only without executing build commands (default)")
    p_bf.add_argument("--plan", action="store_true", help="Alias for --dry-run: emit incremental rebuild plan only")
    p_bf.add_argument("--execute", action="store_true", help="Execute planned single-TU compile + incremental relink and log compile vs link seconds")
    p_bf.add_argument("--ccache", default="auto", choices=("auto", "on", "off"), help="ccache wrapping mode (default: auto)")
    p_bf.add_argument("--log-path", default=None, help="Optional JSONL timing log path (default: <build-dir>/.cuda_xray_build_fast.jsonl)")
    p_bf.add_argument("--out", default=None, help="Write full JSON build-fast report to file")
    p_bf.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")
    p_bf.set_defaults(func=_cmd_build_fast)

    # -----------------------------------------------------------------------
    # v0.6.0 4-Verb Agent Front Door: `inspect`, `check`, `race` (+ `ablate`)
    # -----------------------------------------------------------------------
    p_insp = sub.add_parser(
        "inspect",
        help="[v0.6.0 Verb 1/4] Unified trace profiler & 1-pass attribution front door (`next` + `attribute-nsys`, stateful coach, soft ROI rotation)",
    )
    p_insp.add_argument("target", nargs="?", default=None, help="Path to nsys .sqlite, NCU/nsys .csv[.gz], or cuda-xray profile .json")
    p_insp.add_argument("--compare", default=None, help="Optional baseline trace/profile to diff against")
    p_insp.add_argument("--baseline", default=None, help="Baseline nsys .sqlite for 1-pass attribution (paired with --merged)")
    p_insp.add_argument("--merged", default=None, help="Merged nsys .sqlite for 1-pass attribution (routes to attribute-nsys)")
    p_insp.add_argument("--edited-kernels", action="append", default=[], help="Comma-separated or repeatable edited kernel names (with --merged)")
    p_insp.add_argument("--spillover-threshold-pct", type=float, default=2.0, help="Untouched-kernel spillover threshold percent (with --merged, default: 2.0)")
    p_insp.add_argument("--rounds-baseline", type=int, default=1, help="Decode rounds in baseline trace (with --merged, default: 1)")
    p_insp.add_argument("--rounds-merged", type=int, default=1, help="Decode rounds in merged trace (with --merged, default: 1)")
    p_insp.add_argument("--chip", default=None, help="Optional GPU SKU for L2/SM/BW sizing")
    p_insp.add_argument("--src-dir", default=None, help="Optional source root to map target kernel directly to .cu/.ptx")
    p_insp.add_argument("--top-n", type=int, default=5, help="Number of top kernels to include (default: 5)")
    p_insp.add_argument("--decode-only", action="store_true", help="Exclude initial and interleaved eager prefill bursts to isolate steady-state decode")
    p_insp.add_argument("--prefill", action="store_true", help="Inspect prefill bursts without stripping prefill kernels; enables PREFILL_DEQUANT_ONCE_CUBLAS_CANDIDATE & TC SOL audit")
    p_insp.add_argument("--all-phases", action="store_true", help="Inspect all trace phases (prefill + decode + draft + verify) without stripping prefill bursts")
    p_insp.add_argument("--prefill-tokens", type=int, default=None, help="Optional prefill prompt token count for analytical prefill TC SOL roofline calculation")
    p_insp.add_argument("--active-params-b", type=float, default=None, help="Optional active model parameters in billions for analytical prefill TC SOL calculation")
    p_insp.add_argument("--drafter-regex", default=None, help="Optional regex identifying speculative drafter kernels in trace or packed CUDA graphs")
    p_insp.add_argument("--drafter-bpw", type=float, default=None, help="Optional drafter bits-per-weight (e.g. 6.0) for DRAFTER_AUDIT oversized check")
    p_insp.add_argument("--drafter-launches", type=int, default=None, help="Optional drafter launch count per step override for DRAFTER_AUDIT unfused check")
    p_insp.add_argument("--nvtx-range", default=None, help="Scope strictly to NVTX ranges matching this regex")
    p_insp.add_argument("--after-kernel", default=None, help="Scope strictly after last kernel matching this regex")
    p_insp.add_argument("--min-ts-ms", type=float, default=None, help="Lower timestamp bound in trace milliseconds")
    p_insp.add_argument("--max-ts-ms", type=float, default=None, help="Upper timestamp bound in trace milliseconds")
    p_insp.add_argument("--state-file", default=None, help="Optional stateful coach session JSON (e.g. .cuda-xray/session_state.json)")
    p_insp.add_argument("--active-bytes-gb", type=float, default=None, help="Optional active step memory footprint in GB for analytical BW roofline")
    p_insp.add_argument("--pdl", action="store_true", help="Run metadata-paired PDL producer/consumer GPU timeline overlap audit (OVERLAPPED/SERIALIZED/INCONCLUSIVE)")
    p_insp.add_argument("--pdl-producer", default=None, help="Optional regex filtering PDL producer kernel names (with --pdl)")
    p_insp.add_argument("--pdl-consumer", default=None, help="Optional regex filtering PDL consumer kernel names (with --pdl)")
    p_insp.add_argument("--out", "--json-out", dest="out", default=None, help="Write full JSON report to file")
    p_insp.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of Action Card")
    p_insp.set_defaults(func=_cmd_inspect)

    p_chk = sub.add_parser(
        "check",
        help="[v0.6.0 Verb 2/4] Unified <0.5s CPU pre-gate (`dev-check` + Lachesis `verify-sync` + optional `--target-arch` `arch-check`)",
    )
    p_chk.add_argument("target", help="Path to edited .cu or .ptx file")
    p_chk.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a or derived from --chip)")
    p_chk.add_argument("--chip", default=None, help="Optional source GPU SKU")
    p_chk.add_argument("--target-arch", default=None, choices=TARGET_ARCHS, help="Optional cross-arch portability target SM (runs arch-check)")
    p_chk.add_argument("--target-chip", default=None, help="Optional cross-arch portability target GPU SKU (runs arch-check)")
    p_chk.add_argument("--entry", "--kernel", dest="entry", default=None, help="Kernel entry symbol or filter")
    p_chk.add_argument("--baseline", default=None, help="Optional previous check/dev-check .json, .cu, or .ptx for spill/register diff")
    p_chk.add_argument("--block-threads", type=int, default=256, help="Block size for occupancy model (default: 256)")
    p_chk.add_argument("--dynamic-smem-bytes", type=int, default=0, help="Dynamic shared memory bytes per block (default: 0)")
    p_chk.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for .cu compilation")
    p_chk.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for .cu compilation")
    p_chk.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for .cu compilation")
    p_chk.add_argument("--allow-blackwell-shims", action="store_true", help="Allow dependency-preserving Blackwell shims for unpatched evtchk")
    p_chk.add_argument("--strict-bra-uni", action="store_true", help="Fail closed on guarded bra.uni warnings")
    p_chk.add_argument("--allow-spills", action="store_true", help="Downgrade non-zero spills to warning (baseline spill regression still blocks)")
    p_chk.add_argument("--sass", action="store_true", help="Explicitly run entry-scoped cuobjdump --dump-sass (skipped by default for <0.5s speed)")
    p_chk.add_argument("--evtchk-bin", default=None, help="Explicit path to Lachesis evtchk binary")
    p_chk.add_argument("--cache-dir", default=None, help="Override PTX/cubin cache directory")
    p_chk.add_argument("--no-cache", action="store_true", help="Bypass PTX/cubin cache for this run")
    p_chk.add_argument("--state-file", default=None, help="Optional stateful coach session JSON to record check verdict")
    p_chk.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Timeout in seconds for evtchk (default: 30)")
    p_chk.add_argument("--check-s", type=int, default=DEFAULT_CHECK_S, help="Per-run witness limit for evtchk (default: 5)")
    p_chk.add_argument("--ptxas-13-0", default=None, help="Optional CUDA 13.0 ptxas binary for dual-ptxas spill-clue diff")
    p_chk.add_argument("--ptxas-13-1", default=None, help="Optional CUDA 13.1 ptxas binary for dual-ptxas spill-clue diff")
    p_chk.add_argument("--ptxas-log-13-0", default=None, help="Optional pre-captured CUDA 13.0 ptxas -v verbose log path")
    p_chk.add_argument("--ptxas-log-13-1", default=None, help="Optional pre-captured CUDA 13.1 ptxas -v verbose log path")
    p_chk.add_argument("--out", default=None, help="Write full JSON report to file")
    p_chk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of compact summary")
    p_chk.set_defaults(func=_cmd_check)

    p_rc = sub.add_parser(
        "race",
        help="[v0.6.0 Verb 3/4] Unified standalone kernel benchmarker: 1v1, --tournament, --scaffold, --shapes, and one-command --graduate",
    )
    p_rc.add_argument("--baseline", default=None, help="Baseline standalone .cu source or compiled executable")
    p_rc.add_argument("--candidate", default=None, help="Candidate standalone .cu source or compiled executable")
    p_rc.add_argument("--runner", default=None, help="Optional runner command template")
    p_rc.add_argument("--shapes", "--shape", dest="shapes", action="append", default=[], help="Workload shape spec(s): repeatable or semicolon-separated")
    p_rc.add_argument("--entry", "--kernel", dest="entry", default=None, help="Kernel entry symbol (base or mangled)")
    p_rc.add_argument("--arch", default="sm_120a", choices=TARGET_ARCHS, help="Target SM architecture (default: sm_120a)")
    p_rc.add_argument("--chip", default=None, help="Optional GPU SKU for --graduate telemetry thresholds")
    p_rc.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for .cu compilation")
    p_rc.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for .cu compilation")
    p_rc.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for .cu compilation")
    p_rc.add_argument("--atol", type=float, default=1e-4, help="Absolute parity tolerance (default: 1e-4)")
    p_rc.add_argument("--rtol", type=float, default=1e-4, help="Relative parity tolerance (default: 1e-4)")
    p_rc.add_argument("--parity-mode", default=DEFAULT_PARITY_MODE, choices=CLI_PARITY_MODES, help="Parity mode: kl_tol (default) or bit_exact")
    p_rc.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL, help=f"Maximum allowed KL divergence in kl_tol mode (default: {DEFAULT_MAX_KL})")
    p_rc.add_argument("--min-gain-pct", type=float, default=0.0, help="Minimum speedup percent to KEEP (or GRADUATE with --graduate)")
    p_rc.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5)")
    p_rc.add_argument("--iters", type=int, default=30, help="Measured timing iterations (default: 30)")
    p_rc.add_argument("--rounds", type=int, default=3, help="ABBA pick rounds for --graduate (default: 3)")
    p_rc.add_argument("--output-elements", default=None, help="Explicit output element count or shape expression (e.g. 2048 or 'T*K') for --graduate")
    p_rc.add_argument("--max-clock-drift-pct", type=float, default=None, help="Override SM clock drift threshold percent for --graduate ABBA pick")
    p_rc.add_argument("--fuzz-odd-tails", action="store_true", help="Append odd-block and non-power-of-2 tail shapes (M=1,3,15,17; odd N>>7 incl. 384 and 202112)")
    p_rc.add_argument("--baseline-kind", default="autotuned", choices=("autotuned", "untuned", "eager"), help="Baseline quality class for --graduate (default: autotuned; untuned/eager emit PROVISIONAL_MICRO_ONLY)")
    p_rc.add_argument("--require-clean-eviction", action="store_true", help="Require read-only eviction on every timed graduation slot")
    p_rc.add_argument("--breaks-fusion", action="store_true", help="Flag candidate as breaking an existing fused kernel/epilogue boundary (emits PROVISIONAL_MICRO_ONLY)")
    p_rc.add_argument("--cuobjdump", default=None, help="Optional explicit path to cuobjdump binary for --graduate diff-test")
    p_rc.add_argument("--l2-flush-mib", type=int, default=256, help="Cold-L2 flush size in MiB (default: 256)")
    p_rc.add_argument("--no-gpu", action="store_true", help="CPU-only dry-run mode")
    p_rc.add_argument("--dry-run", action="store_true", help="CPU-only dry-run mode")
    p_rc.add_argument("--dry-run-plan", action="store_true", help="With --graduate: emit resolved graduation plan + ephemeral diff_spec on CPU")
    p_rc.add_argument("--tournament", action="store_true", help="Multi-variant tournament mode against shared FP64 oracle")
    p_rc.add_argument("--variants", action="append", default=[], help="Comma-separated or repeatable candidate variant paths for --tournament")
    p_rc.add_argument("--variants-dir", default=None, help="Directory of candidate variant files for --tournament")
    p_rc.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed for tournament schedule (default: 42)")
    p_rc.add_argument("--harness-out", default=None, help="Optional output path for generated unified tournament .cu harness")
    p_rc.add_argument("--donor-map", default=None, help="Optional JSON map of variant names to external library IDs for opt-in write-back")
    p_rc.add_argument("--donor-id", default=None, help="Optional external library ID for opt-in write-back on --graduate")
    p_rc.add_argument("--allow-spills", action="store_true", help="Downgrade non-zero spills to warning in CPU pre-gate")
    p_rc.add_argument("--skip-dev-check", action="store_true", help="Skip CPU pre-gate (for precompiled binaries)")
    p_rc.add_argument("--scaffold", default=None, help="Emit a standalone .cu benchmark harness supporting --grad-mode")
    p_rc.add_argument("--graduate", action="store_true", help="One-command graduation: diff-test + rotated cold-L2 ABBA pick + verify-sync + signed GRADUATED receipt")
    p_rc.add_argument("--cache-dir", default=None, help="Override PTX/binary cache directory")
    p_rc.add_argument("--out", default=None, help="Write scaffold .cu or full JSON report/receipt to file")
    p_rc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout")
    p_rc.add_argument("--audit-eviction", help="Audit a pick or paired dirty/clean screen JSON offline")
    p_rc.set_defaults(func=_cmd_bench_kernel)

    # doctor (live install parity, 4 skill roots, Lean 4 + Lachesis evtchk health)
    p_doc = sub.add_parser(
        "doctor",
        help="Verify live install parity vs repo HEAD, all 4 skill roots, and Lean 4 + Lachesis evtchk toolchain health",
    )
    p_doc.add_argument("--repo-dir", default=None, help="Path to cuda-xray git repository to compare against live install")
    p_doc.add_argument("--out", default=None, help="Write full JSON doctor report to file")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    p_doc.set_defaults(func=_cmd_doctor)

    # library (optional external kernel library plugin bridge)
    p_lib = sub.add_parser(
        "library",
        help="Optional external kernel library plugin bridge (status, match, show, export, promote, record-trap)",
    )
    lib_sub = p_lib.add_subparsers(dest="library_cmd", required=True)

    p_lib_st = lib_sub.add_parser("status", help="Report whether an external kernel library plugin is configured (always exit 0)")
    p_lib_st.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_lib_m = lib_sub.add_parser("match", help="Search the configured external kernel library for matching donors")
    p_lib_m.add_argument("--backend", default=None, help="Backend filter (e.g. cuda, metal, rocm)")
    p_lib_m.add_argument("--arch", default=None, help="Target SM architecture filter (e.g. sm_120a, sm_121a)")
    p_lib_m.add_argument("--op", default=None, help="Operator family filter (e.g. moe, gemv, attention)")
    p_lib_m.add_argument("--quant", default=None, help="Quantization format filter (e.g. exl3, nvfp4, fp8)")
    p_lib_m.add_argument("--m", type=int, default=None, help="Batch/token M dimension filter")
    p_lib_m.add_argument("--phase", default=None, help="Phase filter (e.g. decode, prefill)")
    p_lib_m.add_argument("--query", default=None, help="Free-text search query")
    p_lib_m.add_argument("--public-safe", action="store_true", help="Restrict results to public-exportable entries")
    p_lib_m.add_argument("--top", type=int, default=None, help="Maximum number of matches to return")
    p_lib_m.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_lib_sh = lib_sub.add_parser("show", help="Show compact metadata card for one kernel ID")
    p_lib_sh.add_argument("kernel_id", help="Donor kernel identifier")
    p_lib_sh.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_lib_ex = lib_sub.add_parser("export", help="Export donor kernel source (and optional benchmark harness) to --out DIR")
    p_lib_ex.add_argument("kernel_id", help="Donor kernel identifier")
    p_lib_ex.add_argument("--out", required=True, help="Destination directory")
    p_lib_ex.add_argument("--with-bench", action="store_true", help="Include benchmark harness file when available")
    p_lib_ex.add_argument("--public-safe", action="store_true", help="Refuse export of non-public-safe entries")
    p_lib_ex.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_lib_pr = lib_sub.add_parser("promote", help="Promote a brand-new graduated kernel winner via plugin promote-winner")
    p_lib_pr.add_argument("new_id", help="New kernel identifier")
    p_lib_pr.add_argument("--source", required=True, help="Path to winning kernel source file")
    p_lib_pr.add_argument("--arch", required=True, help="Target SM architecture (e.g. sm_120a)")
    p_lib_pr.add_argument("--op-family", required=True, help="Operator family (e.g. moe, gemm, attention)")
    p_lib_pr.add_argument("--bench-file", default=None, help="Optional standalone benchmark harness path")
    p_lib_pr.add_argument("--abi", default=None, help="Optional ABI signature text")
    p_lib_pr.add_argument("--regs", type=int, default=None, help="Optional register count per thread")
    p_lib_pr.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_lib_tr = lib_sub.add_parser("record-trap", help="Record a reusable spill, sync, compiler, or parity trap")
    p_lib_tr.add_argument("trap_id", help="Trap identifier")
    p_lib_tr.add_argument("--arch", required=True, help="Affected SM architecture (e.g. sm_121a)")
    p_lib_tr.add_argument("--op", required=True, help="Affected operator family")
    p_lib_tr.add_argument("--symptom", required=True, help="Observed symptom summary")
    p_lib_tr.add_argument("--why", required=True, help="Root cause explanation")
    p_lib_tr.add_argument("--related", default=None, help="Optional related kernel ID")
    p_lib_tr.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")

    p_lib.set_defaults(func=_cmd_library)

    # v0.7.0 Standalone auditors: `pdl-audit` and `ptxas-diff`
    p_pdl = sub.add_parser(
        "pdl-audit",
        help="Metadata-paired PDL producer/consumer GPU timeline overlap auditor (.sqlite or .json; OVERLAPPED/SERIALIZED/INCONCLUSIVE)",
    )
    p_pdl.add_argument("target", help="Path to nsys .sqlite export or structured PDL .json trace")
    p_pdl.add_argument("--producer", default=None, help="Optional regex filtering producer kernel names")
    p_pdl.add_argument("--consumer", default=None, help="Optional regex filtering consumer kernel names")
    p_pdl.add_argument("--min-ts-ms", type=float, default=None, help="Lower timestamp bound in trace milliseconds")
    p_pdl.add_argument("--max-ts-ms", type=float, default=None, help="Upper timestamp bound in trace milliseconds")
    p_pdl.add_argument("--out", "--json-out", dest="out", default=None, help="Write full JSON audit report to file")
    p_pdl.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of human summary")
    p_pdl.set_defaults(func=_cmd_pdl_audit)

    p_pxd = sub.add_parser(
        "ptxas-diff",
        help="Compare dual ptxas 13.0/13.1 toolchains or verbose logs per kernel (regs, cmem/smem, stack, lmem, spill clues, register cliffs)",
    )
    p_pxd.add_argument("target", nargs="?", default=None, help="Path to .ptx or .cu file (omit when using --log-a/--log-b)")
    p_pxd.add_argument("--arch", default="sm_121a", choices=TARGET_ARCHS, help="Target SM architecture (default: sm_121a)")
    p_pxd.add_argument("--ptxas-a", "--ptxas-13-0", dest="ptxas_a", default=None, help="Path to baseline/CUDA 13.0 ptxas binary")
    p_pxd.add_argument("--ptxas-b", "--ptxas-13-1", dest="ptxas_b", default=None, help="Path to candidate/CUDA 13.1 ptxas binary")
    p_pxd.add_argument("--log-a", "--log-13-0", dest="log_a", default=None, help="Path to baseline/CUDA 13.0 ptxas -v verbose log")
    p_pxd.add_argument("--log-b", "--log-13-1", dest="log_b", default=None, help="Path to candidate/CUDA 13.1 ptxas -v verbose log")
    p_pxd.add_argument("--label-a", default=None, help="Display label for toolchain/log A (default: auto or cuda-13.0)")
    p_pxd.add_argument("--label-b", default=None, help="Display label for toolchain/log B (default: auto or cuda-13.1)")
    p_pxd.add_argument("--entry", "--kernel", dest="entry", default=None, help="Optional kernel entry symbol or substring filter")
    p_pxd.add_argument("--block-threads", type=int, default=256, help="Block size for occupancy/register-cliff modeling (default: 256)")
    p_pxd.add_argument("--dynamic-smem-bytes", type=int, default=0, help="Dynamic shared memory bytes per CTA (default: 0)")
    p_pxd.add_argument("-I", "--include-dir", action="append", default=[], help="Include directory for .cu compilation")
    p_pxd.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro for .cu compilation")
    p_pxd.add_argument("--nvcc-flag", action="append", default=[], help="Extra nvcc flag for .cu compilation")
    p_pxd.add_argument("--ptxas-flag", action="append", default=[], help="Extra ptxas flag passed to both toolchains")
    p_pxd.add_argument("--out", "--json-out", dest="out", default=None, help="Write full JSON diff report to file")
    p_pxd.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON to stdout instead of human table")
    p_pxd.set_defaults(func=_cmd_ptxas_diff)

    return ap


def _split_replay_remainder(argv_list: list[str]) -> tuple[list[str], list[str] | None]:
    """Split ``-- <cmd...>`` off ``replay`` invocations before ``argparse``.

    In Python 3.10/3.11, ``argparse`` satisfies a trailing ``nargs="*"`` positional
    immediately after ``capture_json`` before intermixed optional flags, rejecting
    a later ``--`` delimiter as unrecognized arguments. Splitting at the first
    ``--`` keeps flag ordering identical across Python 3.10+.
    """
    if argv_list and argv_list[0] == "replay" and "--" in argv_list[1:]:
        sep_idx = argv_list.index("--", 1)
        return argv_list[:sep_idx], argv_list[sep_idx + 1:]
    return argv_list, None


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] == ["__fleet-worker"]:
        import signal
        from .fleet import _worker
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        _emit_json(_worker(*raw_argv[1:]))
        return 0
    if raw_argv[:1] == ["__fleet-pick"]:
        from .fleet import _decode
        from .fleet_dispatch import worker_pick
        result = worker_pick(_decode(raw_argv[1]))
        _emit_json(result)
        return 0 if result["ok"] else 2
    parser = build_parser()
    parse_argv, replay_tail = _split_replay_remainder(raw_argv)
    args = parser.parse_args(parse_argv)
    if replay_tail is not None:
        args.replay_cmd = list(getattr(args, "replay_cmd", []) or []) + replay_tail
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        _emit_error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
