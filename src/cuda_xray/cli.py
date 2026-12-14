"""Command-line interface (`cuda-xray`) for CUDA X-Ray."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from . import __version__
from .analyzer import analyze_file
from .capture import (
    capture_from_command,
    capture_from_jsonl_file,
    capture_from_nsys_csv,
    compile_capture_hook_so,
    replay_capture,
)
from .chip_profiles import TARGET_ARCHS, build_chip_info
from .diff_tester import run_diff_test
from .dossier import (
    STRICT_MAX_DOSSIER_BYTES,
    _resolve_query_against_sources,
    build_dossier,
    count_failed_structural_attempts,
    load_world_model,
    record_attempt,
)
from .pick import read_pick, run_pick
from .profiler import run_profile
from .toolchain import check_ab_toolchains, detect_toolchain


def _emit_json(obj: Any, *, compact: bool = False) -> None:
    print(json.dumps(obj, indent=None if compact else 2))


def _cmd_chip_info(args: argparse.Namespace) -> int:
    cuda_query_cmd = [args.cuda_query_bin, "--device-info"] if args.cuda_query_bin else None
    res = build_chip_info(
        chip=args.chip,
        arch=args.arch,
        list_all=args.list_all,
        live=args.live,
        cuda_query_cmd=cuda_query_cmd,
    )
    _emit_json(res)
    return 0


def _cmd_toolchain(args: argparse.Namespace) -> int:
    if args.compare_parent and args.compare_candidate:
        p_tc = json.loads(Path(args.compare_parent).read_text(encoding="utf-8"))
        c_tc = json.loads(Path(args.compare_candidate).read_text(encoding="utf-8"))
        res = check_ab_toolchains(p_tc, c_tc, allow_mismatch=args.allow_mismatch)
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
    _emit_json(res)
    return 0 if res.get("ok") else 2


def _cmd_profile(args: argparse.Namespace) -> int:
    cmd = list(args.cmd) if args.cmd else None
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    fallback_cmd = args.fallback_cmd.split() if args.fallback_cmd else None
    res = run_profile(
        ncu_csv_path=args.ncu_csv,
        nsys_csv_path=args.nsys_csv,
        nsys_sqlite_path=args.nsys_sqlite,
        app_wall_ms=args.app_wall_ms,
        app_wall_receipt_path=args.app_wall_receipt,
        cmd=cmd,
        fallback_cmd=fallback_cmd,
        kernel_filter=args.kernel,
        chip=args.chip,
        ideal_bytes=args.ideal_bytes,
        top_n=args.top_n,
        ncu_path=args.ncu,
        nsys_path=args.nsys,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    _emit_json(res)
    return 0 if res.get("ok") else 1


def _cmd_capture(args: argparse.Namespace) -> int:
    if args.build_hook_so:
        res = compile_capture_hook_so(args.build_hook_so)
        _emit_json(res)
        return 0 if res["ok"] else 2
    if args.from_jsonl:
        res = capture_from_jsonl_file(
            args.from_jsonl,
            engine=args.engine,
            kernel_filter=args.kernel,
            out_path=args.out,
        )
        _emit_json(res)
        return 0 if res["ok"] else 1
    if args.from_nsys:
        res = capture_from_nsys_csv(
            args.from_nsys,
            engine=args.engine,
            kernel_filter=args.kernel,
            out_path=args.out,
        )
        _emit_json(res)
        return 0 if res["ok"] else 1
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("capture requires --from-jsonl, --from-nsys, --build-hook-so, or a command after --", file=sys.stderr)
        return 2
    res = capture_from_command(
        cmd,
        engine=args.engine,
        kernel_filter=args.kernel,
        ld_preload=args.ld_preload,
        out_path=args.out,
    )
    _emit_json(res)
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
        max_shapes=args.max_shapes,
        require_json_verification=not args.allow_unverified,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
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
    _emit_json(res)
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
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cuda-xray",
        description="CUDA X-Ray: offline compiler forensics, Nsight profiling, diff-testing, and ABBA picking.",
    )
    ap.add_argument("--version", action="version", version=f"cuda-xray {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # chip-info
    p_ci = sub.add_parser("chip-info", help="Show curated reference GPU specs and optional separate live query")
    p_ci.add_argument(
        "--chip",
        default=None,
        help="Exact curated SKU key or unambiguous display name (e.g. rtx_5090, rtx_pro_5000_blackwell_72gb, rtx_pro_6000_blackwell_workstation, gb10)",
    )
    p_ci.add_argument("--arch", default=None, choices=TARGET_ARCHS, help="Target SM architecture (v0.1.0 supports sm_86, sm_89, sm_120/120a, sm_121/121a only)")
    p_ci.add_argument("--list", action="store_true", dest="list_all", help="List all supported curated architectures and chips")
    p_ci.add_argument("--live", action="store_true", help="Also run separate live nvidia-smi / CUDA device query")
    p_ci.add_argument("--cuda-query-bin", default=None, help="Optional compiled cuda_xray_runner binary for live CUDA query")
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
    p_an.add_argument("--out", default=None, help="Write JSON report to file")
    p_an.set_defaults(func=_cmd_analyze)

    # profile
    p_pr = sub.add_parser("profile", help="Profile via Nsight Compute/Systems or parse logs with explicit ERR_NVGPUCTRPERM fallback")
    p_pr.add_argument("--ncu-csv", default=None)
    p_pr.add_argument("--nsys-csv", default=None)
    p_pr.add_argument("--nsys-sqlite", default=None, help="Ingest Nsight Systems exported .sqlite directly (mangled + demangled + geometry linkage)")
    p_pr.add_argument("--app-wall-ms", type=float, default=None, help="Verified same-run whole-application wall time in ms (including startup/host work) for app E2E share")
    p_pr.add_argument("--app-wall-receipt", default=None, help="Verified external profiled-workload wall receipt JSON (cuda-xray-app-wall-receipt/1) tied to SQLite PID/UUID/window")
    p_pr.add_argument("--kernel", default=None)
    p_pr.add_argument("--chip", default=None)
    p_pr.add_argument("--ideal-bytes", type=float, default=None)
    p_pr.add_argument("--top-n", type=int, default=10)
    p_pr.add_argument("--ncu", default=None)
    p_pr.add_argument("--nsys", default=None)
    p_pr.add_argument("--fallback-cmd", default=None, help="Explicit CUDA-events timing adapter command on ERR_NVGPUCTRPERM")
    p_pr.add_argument("--out", default=None)
    p_pr.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to profile (after --)")
    p_pr.set_defaults(func=_cmd_profile)

    # capture
    p_cap = sub.add_parser("capture", help="Capture launch shapes from arbitrary engines, JSONL, or Nsight Systems CSV")
    p_cap.add_argument("--engine", default="arbitrary")
    p_cap.add_argument("--kernel", default=None)
    p_cap.add_argument("--from-jsonl", default=None)
    p_cap.add_argument("--from-nsys", default=None, help="Ingest nsys stats --report cuda_gpu_trace --format csv export")
    p_cap.add_argument("--ld-preload", default=None)
    p_cap.add_argument("--build-hook-so", default=None, help="Compile LD_PRELOAD capture hook shared object to path")
    p_cap.add_argument("--out", default=None)
    p_cap.add_argument("cmd", nargs=argparse.REMAINDER)
    p_cap.set_defaults(func=_cmd_capture)

    # replay
    p_rep = sub.add_parser("replay", help="Replay validated captured shapes through an arbitrary engine command template")
    p_rep.add_argument("capture_json", help="Path to cuda-xray-capture/1 manifest")
    p_rep.add_argument("--kernel", default=None)
    p_rep.add_argument("--max-shapes", type=int, default=None)
    p_rep.add_argument("--allow-unverified", action="store_true", help="Treat exit-0 without JSON {\"ok\": true} as pass (still marks verified=false)")
    p_rep.add_argument("--out", default=None)
    p_rep.add_argument("replay_cmd", nargs=argparse.REMAINDER, help="Command template after --")
    p_rep.set_defaults(func=_cmd_replay)

    # dossier
    p_dos = sub.add_parser("dossier", help="Build strict <15 KB kernel optimization dossier with hard pre-gate and persistent cap")
    p_dos.add_argument("--kernel", required=True)
    p_dos.add_argument("--arch", default="sm_120a", choices=TARGET_ARCHS)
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
    p_wadd.add_argument("--kind", required=True, choices=("structural", "param"))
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
    p_pk.add_argument("--out", default=None)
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

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
