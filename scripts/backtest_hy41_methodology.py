#!/usr/bin/env python3
"""Historical methodology backtest for cuda-xray v0.6 restoration (5 regression cases).

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Accepts optional `--receipts-dir <path>` to
parse real campaign receipts read-only; falls back to built-in sanitized numeric fixtures
when `--receipts-dir` is omitted so CI and offline verification stay 100% self-contained.

Cases verified through real cuda-xray code paths:
  1. Fast-but-buggy prefill candidate (`+77.2%` / `5,338.74 tok/s`, parity fail)
     -> MUST emit `SALVAGE_CANDIDATE` (preserve branch + debug steps), NOT `REVERT`.
  2. Clean KL-matched prefill win (`+42.8%` / `4,266.82 tok/s`, `kl_delta=6.9e-5`, `bit_exact=False`)
     -> Passes the KL gate. Historical summaries lack the artifacts required to graduate.
  3. Zero-KL candidate with baseline control self-drift (`77-79` verification rounds)
     -> MUST emit `CONTROL_VARIANCE_DETECTED`, NOT blind discard.
  4. Multi-bottleneck prefill trace -> coach MUST prescribe batched multi-change screening
     (`split-plan` + `emit-toggle-header` + `ablate` PB/factorial + 1-pass `attribute-nsys`
     + `lean-proof` for eligible sync/index kernels), NOT serial single-kernel `race`.
  5. Permanent methodology contracts: `SKILL.md` size/keywords, `run_graduate` defaults,
     `diff_tester` `kl_tol` vs `bit_exact`, coach multi-tier routing, FP circuit breaker
     (`LEAN_AUTO_SKIPPED_UNPROVABLE_FP`), and loud missing-toolchain warnings
     (`EVTCHK_NOT_FOUND` / `LEAN_TOOLCHAIN_MISSING`).
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cuda_xray import ablate, agent_workflow, diff_tester, doctor, lachesis, lean_proof, methodology


# Built-in sanitized numeric fixtures (used when --receipts-dir is omitted)
SANITIZED_FIXTURES: dict[str, Any] = {
    "case1_fast_buggy": {
        "baseline_tok_s": 3013.15,
        "candidate_tok_s": 5338.74,
        "speedup_ratio": 1.772,
        "kl_delta": -0.000538,
        "greedy_parity_ratio": "2/3",
        "bug_category": "CROSS_BUCKET_CACHE_MISMATCH",
    },
    "case2_clean_kl_win": {
        "baseline_tok_s": 2988.23,
        "candidate_tok_s": 4266.82,
        "speedup_ratio": 1.428,
        "kl_delta": 6.9e-05,
        "bit_exact": False,
    },
    "case3_b12_control_drift": {
        "mean_kl_delta": 0.0,
        "top1_delta": 0,
        "control_rounds": [77, 79],
        "candidate_rounds": 81,
        "control_tau": [2.4545, 2.3924],
        "candidate_tau": 2.3333,
    },
    "case4_multibottleneck_trace": {
        "chip": "rtx_pro_6000_blackwell_workstation",
        "wall_span_us": 781860.0,
        "gpu_busy_us": 776180.0,
        "kernels": [
            {
                "kernel": "moe_tc_stage1_m64_k4_fused",
                "short_name": "moe_tc_stage1_m64_k4_fused",
                "calls": 164,
                "total_us": 182200.0,
                "exclusive_us": 182190.0,
                "grid_ctas": 7680,
                "registers_per_thread": 64,
                "shared_mem_bytes": 16640,
                "local_mem_per_thread": 0,
            },
            {
                "kernel": "moe_tc_stage2_m64_k4",
                "short_name": "moe_tc_stage2_m64_k4",
                "calls": 164,
                "total_us": 135400.0,
                "exclusive_us": 135400.0,
                "grid_ctas": 5120,
                "registers_per_thread": 64,
                "shared_mem_bytes": 16384,
                "local_mem_per_thread": 0,
            },
            {
                "kernel": "mla_splitkv_indexed_attn_bf16",
                "short_name": "mla_splitkv_indexed_attn_bf16",
                "calls": 84,
                "total_us": 110900.0,
                "exclusive_us": 110900.0,
                "grid_ctas": 128,
                "registers_per_thread": 80,
                "shared_mem_bytes": 32768,
                "local_mem_per_thread": 0,
            },
            {
                "kernel": "reduce_topk_sorted_bf16",
                "short_name": "reduce_topk_sorted_bf16",
                "calls": 164,
                "total_us": 62000.0,
                "exclusive_us": 62000.0,
                "grid_ctas": 512,
                "registers_per_thread": 40,
                "shared_mem_bytes": 8192,
                "local_mem_per_thread": 0,
            },
        ],
    },
}

_PURE_ALU_PTX = (
    ".version 8.7\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    ".visible .entry prefill_fast_kernel() {\n"
    "  .reg .f32 %f<4>;\n"
    "  mov.f32 %f1, 0f3F800000;\n"
    "  add.f32 %f2, %f1, %f1;\n"
    "  ret;\n"
    "}\n"
)

_SYNC_SPLITKV_PTX = (
    ".version 8.7\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    ".visible .entry splitkv_sync_kernel(.param .u64 p_addr) {\n"
    "  .reg .u64 %rd<2>;\n"
    "  .reg .u32 %r<4>;\n"
    "  ld.param.u64 %rd1, [p_addr];\n"
    "  atom.global.add.u32 %r1, [%rd1], 1;\n"
    "  membar.gl;\n"
    "  bar.sync 0;\n"
    "  ret;\n"
    "}\n"
)

_FP_APPROX_PTX = (
    ".version 8.7\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    ".visible .entry softmax_approx_kernel() {\n"
    "  .reg .f32 %f<4>;\n"
    "  mov.f32 %f1, 0f3F800000;\n"
    "  ex2.approx.f32 %f2, %f1;\n"
    "  rsqrt.approx.f32 %f3, %f2;\n"
    "  ret;\n"
    "}\n"
)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _load_inputs(receipts_dir: Path | None) -> tuple[dict[str, Any], list[str], str]:
    """Load real campaign receipts when `--receipts-dir` is given; else use sanitized fixtures."""
    data = json.loads(json.dumps(SANITIZED_FIXTURES))
    matched_files: list[str] = []
    if receipts_dir is None:
        return data, matched_files, "sanitized_fixtures"

    root = receipts_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"--receipts-dir does not exist: {root}")

    # Case 1 real receipts
    p_int = root / "deep-T1" / "rtx-prefill-t1" / "receipts" / "warm_eval_t1_t3_summary.json"
    p_int_kl = root / "deep-T1" / "rtx-prefill-t1" / "receipts" / "gpu_kl3_int_long.json"
    obj_int = _load_json_if_exists(p_int)
    if obj_int is not None:
        m1 = obj_int.get("m1_ladder") or {}
        base_2048 = float(((m1.get("ctrl_t3") or {}).get("2048") or {}).get("prefill_tok_s") or 3013.15)
        cand_2048 = float(((m1.get("int_t1t3") or {}).get("2048") or {}).get("prefill_tok_s") or 5338.74)
        ratio = float((m1.get("speedup_ratio") or {}).get("2048") or (cand_2048 / base_2048))
        g3 = (obj_int.get("greedy3_parity") or {}).get("int_m1_vs_ctrl_m1", "2/3")
        data["case1_fast_buggy"].update({
            "baseline_tok_s": base_2048,
            "candidate_tok_s": cand_2048,
            "speedup_ratio": ratio,
            "greedy_parity_ratio": str(g3),
        })
        matched_files.append(str(p_int.relative_to(root)))
    obj_int_kl = _load_json_if_exists(p_int_kl)
    if obj_int_kl is not None:
        auto_m = ((obj_int_kl.get("modes") or {}).get("auto")) or {}
        if auto_m.get("c2048_signed_delta_vs_c512_ref") is not None:
            data["case1_fast_buggy"]["kl_delta"] = float(auto_m["c2048_signed_delta_vs_c512_ref"])
        matched_files.append(str(p_int_kl.relative_to(root)))

    # Case 2 real receipts
    p_ex = root / "deep-T1" / "rtx-prefill-t1" / "receipts" / "warm_eval_exact_summary.json"
    p_ex_kl = root / "deep-T1" / "rtx-prefill-t1" / "receipts" / "gpu_kl3_exact_long.json"
    obj_ex = _load_json_if_exists(p_ex)
    if obj_ex is not None:
        m1 = obj_ex.get("m1_ladder") or {}
        base_2048 = float(((m1.get("ctrl_t3") or {}).get("2048") or {}).get("prefill_tok_s") or 2988.23)
        cand_2048 = float(((m1.get("exact_t1t3") or {}).get("2048") or {}).get("prefill_tok_s") or 4266.82)
        ratio = float((m1.get("speedup_ratio") or {}).get("2048") or (cand_2048 / base_2048))
        data["case2_clean_kl_win"].update({
            "baseline_tok_s": base_2048,
            "candidate_tok_s": cand_2048,
            "speedup_ratio": ratio,
        })
        matched_files.append(str(p_ex.relative_to(root)))
    obj_ex_kl = _load_json_if_exists(p_ex_kl)
    if obj_ex_kl is not None:
        off_m = ((obj_ex_kl.get("modes") or {}).get("off")) or {}
        if off_m.get("c2048_signed_delta_vs_c512_ref") is not None:
            data["case2_clean_kl_win"]["kl_delta"] = float(off_m["c2048_signed_delta_vs_c512_ref"])
        matched_files.append(str(p_ex_kl.relative_to(root)))

    # Case 3 real receipt (B12 0.0 KL delta + frozen control self-drift 77-79 rounds)
    p_b12 = root / "big-swing" / "B" / "receipts" / "s3_b12_5c4d0a9_gpu_report.json"
    obj_b12 = _load_json_if_exists(p_b12)
    if obj_b12 is not None:
        s1 = obj_b12.get("stage1_kl_raw_f64_3prompt") or {}
        s2 = obj_b12.get("stage2_smoke3_three_arm") or {}
        sv = s2.get("ctrl_self_variance_observed_on_frozen_8ec4810e") or {}
        v3_ctrl = sv.get("s3_v3_ctrl_d3") or {}
        b12_ctrl = sv.get("s3_b12_ctrl_d3") or {}
        cand_d3 = s2.get("cand_b12_d3_agg") or {}
        ctrl_rounds = [
            int(v3_ctrl.get("verif_rounds") or 77),
            int(b12_ctrl.get("verif_rounds") or 79),
        ]
        ctrl_tau = [
            float(v3_ctrl.get("tau_incl_bonus") or 2.4545),
            float(b12_ctrl.get("tau_incl_bonus") or 2.3924),
        ]
        data["case3_b12_control_drift"].update({
            "mean_kl_delta": float(s1.get("mean_kl_delta_f64", 0.0)),
            "top1_delta": int(s1.get("top1_sum_delta", 0)),
            "control_rounds": ctrl_rounds,
            "candidate_rounds": int(cand_d3.get("verif_rounds") or 81),
            "control_tau": ctrl_tau,
            "candidate_tau": float(cand_d3.get("tau_incl_bonus") or 2.3333),
        })
        matched_files.append(str(p_b12.relative_to(root)))

    # Case 4 real multi-bottleneck prefill trace receipt
    p_trace_sqlite = root / "deep-T1" / "rtx-prefill-t1" / "traces" / "exact_t1t3_prefill_m2048_node.sqlite"
    p_trace_json = root / "deep-T1" / "rtx-prefill-t1" / "receipts" / "xray_ba4d361b_prefill_m2048.json"
    if p_trace_sqlite.is_file():
        data["case4_sqlite_path"] = str(p_trace_sqlite)
        matched_files.append(str(p_trace_sqlite.relative_to(root)))
    elif p_trace_json.is_file():
        obj_tr = _load_json_if_exists(p_trace_json)
        if obj_tr is not None and obj_tr.get("top_kernels"):
            data["case4_multibottleneck_trace"] = {
                "chip": obj_tr.get("chip") or "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": float((obj_tr.get("summary") or {}).get("wall_span_ms", 781.86)) * 1000.0,
                "gpu_busy_us": float((obj_tr.get("summary") or {}).get("gpu_busy_ms", 776.18)) * 1000.0,
                "kernels": [
                    {
                        "kernel": k.get("kernel") or k.get("short_name"),
                        "short_name": k.get("short_name"),
                        "calls": int(k.get("calls") or 1),
                        "total_us": float(k.get("raw_ms") or k.get("critical_path_ms") or 1.0) * 1000.0,
                        "exclusive_us": float(k.get("critical_path_ms") or k.get("raw_ms") or 1.0) * 1000.0,
                        "grid_ctas": k.get("grid_ctas"),
                        "registers_per_thread": k.get("registers_per_thread"),
                        "shared_mem_bytes": k.get("shared_mem_bytes"),
                        "local_mem_per_thread": k.get("local_mem_per_thread", 0),
                    }
                    for k in obj_tr["top_kernels"]
                ],
            }
            matched_files.append(str(p_trace_json.relative_to(root)))

    mode = "live_receipts" if matched_files else "sanitized_fixtures"
    return data, matched_files, mode


def run_backtest(receipts_dir: Path | None = None) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    inputs, matched_files, source_mode = _load_inputs(receipts_dir)
    cases: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="cuda_xray_backtest_") as td:
        tmp = Path(td)
        ptx_alu = tmp / "prefill_fast_kernel.ptx"
        ptx_alu.write_text(_PURE_ALU_PTX, encoding="utf-8")

        # ------------------------------------------------------------------
        # Case 1: Fast-but-buggy 5,339 tok/s prefill -> MUST be SALVAGE_CANDIDATE
        # ------------------------------------------------------------------
        c1 = inputs["case1_fast_buggy"]
        c1_gain_pct = round(((c1["candidate_tok_s"] / c1["baseline_tok_s"]) - 1.0) * 100.0, 2)
        c1_pick = tmp / "c1_pick.json"
        c1_diff = tmp / "c1_diff.json"
        c1_state = tmp / "c1_state.json"
        c1_pick.write_text(json.dumps({
            "ok": True,
            "status": "PICKED",
            "winner_selected": True,
            "winner_label": "prefill_bf16_optin",
            "speedup_pct": c1_gain_pct,
            "e2e_speedup_pct": c1_gain_pct,
            "rounds": 3,
            "drift": {"ok": True},
        }), encoding="utf-8")
        c1_diff.write_text(json.dumps({
            "ok": False,
            "parity_passed": False,
            "all_bitwise_equal": False,
            "kl_delta": c1["kl_delta"],
            "bug_category": c1["bug_category"],
            "greedy_parity_ratio": c1["greedy_parity_ratio"],
        }), encoding="utf-8")
        res1 = agent_workflow.run_graduate(
            ptx_path=ptx_alu,
            arch="sm_120a",
            entry="prefill_fast_kernel",
            pick_json=c1_pick,
            diff_receipt=c1_diff,
            state_file=c1_state,
        )
        c1_ok = bool(
            res1.get("verdict") == "SALVAGE_CANDIDATE"
            and res1.get("preserve_branch") is True
            and isinstance(res1.get("salvage_guidance"), dict)
            and len(res1["salvage_guidance"].get("ordered_debug_steps") or []) >= 4
        )
        cases["case1_salvage_fast_buggy_prefill"] = {
            "ok": c1_ok,
            "verdict": res1.get("verdict"),
            "observed_tok_s": c1["candidate_tok_s"],
            "speedup_pct": c1_gain_pct,
            "preserve_branch": res1.get("preserve_branch"),
            "has_salvage_guidance": isinstance(res1.get("salvage_guidance"), dict),
        }

        # ------------------------------------------------------------------
        # Case 2: Clean +42.8% (4,267 tok/s) KL-matched win -> parity pass, no unbound graduation
        # ------------------------------------------------------------------
        c2 = inputs["case2_clean_kl_win"]
        c2_gain_pct = round(((c2["candidate_tok_s"] / c2["baseline_tok_s"]) - 1.0) * 100.0, 2)
        c2_pick = tmp / "c2_pick.json"
        c2_diff = tmp / "c2_diff.json"
        c2_pick.write_text(json.dumps({
            "ok": True,
            "status": "PICKED",
            "winner_selected": True,
            "winner_label": "prefill_exact_subset",
            "speedup_pct": c2_gain_pct,
            "rounds": 3,
            "drift": {"ok": True},
        }), encoding="utf-8")
        c2_diff.write_text(json.dumps({
            "ok": True,
            "parity_passed": True,
            "parity_mode": "kl_tol",
            "all_bitwise_equal": False,
            "bitwise_match": False,
            "kl_delta": c2["kl_delta"],
            "bug_category": "NONE",
        }), encoding="utf-8")
        res2 = agent_workflow.run_graduate(
            ptx_path=ptx_alu,
            arch="sm_120a",
            entry="prefill_fast_kernel",
            pick_json=c2_pick,
            diff_receipt=c2_diff,
        )
        c2_ok = bool(
            res2.get("verdict") == "BLOCKED_FROM_GRADUATION"
            and res2["gates"]["parity_kl"]["ok"] is True
            and res2["gates"]["abba_timing"]["ok"] is True
            and {g["gate"] for g in res2["failed_gates"]} == {"receipt_binding"}
            and res2.get("parity_mode") == "kl_tol"
            and res2.get("gates", {}).get("parity_kl", {}).get("bitwise_match") is False
        )
        cases["case2_clean_kl_matched_graduation"] = {
            "ok": c2_ok,
            "verdict": res2.get("verdict"),
            "parity_mode": res2.get("parity_mode"),
            "max_kl": res2.get("max_kl"),
            "observed_tok_s": c2["candidate_tok_s"],
            "speedup_pct": c2_gain_pct,
            "kl_delta": c2["kl_delta"],
            "bitwise_match_telemetry": res2.get("gates", {}).get("parity_kl", {}).get("bitwise_match"),
        }

        # ------------------------------------------------------------------
        # Case 3: B12 (0.0 KL delta, control self-drift 77-79 rounds) -> CONTROL_VARIANCE_DETECTED
        # ------------------------------------------------------------------
        c3 = inputs["case3_b12_control_drift"]
        c3_pick = tmp / "c3_pick.json"
        c3_diff = tmp / "c3_diff.json"
        c3_pick.write_text(json.dumps({
            "ok": False,
            "status": "NO_WINNER",
            "winner_selected": False,
            "control_rounds": c3["control_rounds"],
            "candidate_rounds": c3["candidate_rounds"],
            "rounds": 2,
            "drift": {"ok": True},
        }), encoding="utf-8")
        c3_diff.write_text(json.dumps({
            "ok": True,
            "parity_passed": True,
            "all_bitwise_equal": True,
            "kl_delta": c3["mean_kl_delta"],
            "bug_category": "NONE",
        }), encoding="utf-8")
        res3_grad = agent_workflow.run_graduate(
            ptx_path=ptx_alu,
            arch="sm_120a",
            entry="prefill_fast_kernel",
            pick_json=c3_pick,
            diff_receipt=c3_diff,
        )
        res3_ablate = ablate.analyze_ablation({
            "toggles": ["b12_fusion"],
            "design": "loo",
            "direction": "lower",
            "metric_name": "verif_rounds",
            "runs": [
                {"run_id": "anchor_off", "role": "anchor_off", "x": [-1], "metric": 78.0, "samples": c3["control_rounds"]},
                {"run_id": "anchor_on", "role": "anchor_on", "x": [1], "metric": float(c3["candidate_rounds"]), "samples": [float(c3["candidate_rounds"])]},
            ],
        })
        cv_g = res3_grad.get("control_variance") or {}
        cv_a = res3_ablate.get("control_variance") or {}
        c3_ok = bool(
            res3_grad.get("verdict") == "CONTROL_VARIANCE_DETECTED"
            and cv_g.get("detected") is True
            and cv_g.get("code") == "CONTROL_VARIANCE_DETECTED"
            and res3_ablate.get("verdict") == "CONTROL_VARIANCE_DETECTED"
            and cv_a.get("detected") is True
        )
        cases["case3_b12_control_variance_detected"] = {
            "ok": c3_ok,
            "graduate_verdict": res3_grad.get("verdict"),
            "ablate_verdict": res3_ablate.get("verdict"),
            "kl_delta": c3["mean_kl_delta"],
            "control_stats": cv_g.get("control_stats"),
            "recommendations_count": len(cv_g.get("recommendations") or []),
        }

        # ------------------------------------------------------------------
        # Case 4: Multi-bottleneck trace -> batched multi-change screening + lean-proof
        # ------------------------------------------------------------------
        if inputs.get("case4_sqlite_path"):
            res4 = agent_workflow.run_next(
                Path(inputs["case4_sqlite_path"]),
                prefill=True,
                chip="rtx_pro_6000_blackwell_workstation",
            )
        else:
            c4_trace = tmp / "c4_trace.json"
            c4_trace.write_text(json.dumps(inputs["case4_multibottleneck_trace"]), encoding="utf-8")
            res4 = agent_workflow.run_next(c4_trace, prefill=True)

        coach4 = res4.get("coach") or {}
        bw4 = coach4.get("batch_workflow") or {}
        step_cmds = " ".join(
            cmd
            for st in (bw4.get("steps") or [])
            for cmd in (st.get("commands") or [])
        )
        c4_ok = bool(
            coach4.get("batched_screening") is True
            and coach4.get("recommended_verb") == "ablate"
            and coach4.get("recommended_verb") not in ("race", "check")
            and coach4.get("screening_design") in ("factorial", "pb", "pb-foldover")
            and "split-plan" in step_cmds
            and "emit-toggle-header" in step_cmds
            and "ablate plan" in step_cmds
            and "--next-json" in step_cmds
            and (("--prefill" in step_cmds and "--baseline" in step_cmds and "--merged" in step_cmds)
                 if inputs.get("case4_sqlite_path")
                 else "--merged" not in step_cmds)
            and bool(coach4.get("lean_proof_targets"))
            and "lean-proof" in step_cmds
        )
        cases["case4_multibottleneck_batched_coach"] = {
            "ok": c4_ok,
            "tier": res4.get("tier"),
            "recommended_verb": coach4.get("recommended_verb"),
            "batched_screening": coach4.get("batched_screening"),
            "screening_design": coach4.get("screening_design"),
            "lean_proof_targets": coach4.get("lean_proof_targets"),
            "recommended_next_command": coach4.get("recommended_next_command"),
        }

        # ------------------------------------------------------------------
        # Case 5: Permanent methodology contracts (SKILL.md + VERDICTS_AND_GATES.md, defaults, diff_tester, tool warnings)
        # ------------------------------------------------------------------
        skill_path = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
        verdicts_path = REPO_ROOT / "skills" / "cuda-xray" / "references" / "VERDICTS_AND_GATES.md"
        skill_raw = skill_path.read_bytes()
        skill_text = skill_raw.decode("utf-8")
        verdicts_text = verdicts_path.read_text(encoding="utf-8")
        combined_text = skill_text + "\n" + verdicts_text
        skill_ok = bool(
            len(skill_raw) <= 12288
            and "\u2014" not in skill_text
            and "\u2013" not in skill_text
            and "\u2014" not in verdicts_text
            and "\u2013" not in verdicts_text
            and all(
                tok in skill_text
                for tok in (
                    "kl_tol",
                    "bit_exact",
                    "split-plan",
                    "emit-toggle-header",
                    "ablate",
                    "lean-proof",
                    "doctor",
                )
            )
            and all(
                tok in combined_text
                for tok in (
                    "SALVAGE_CANDIDATE",
                    "CONTROL_VARIANCE_DETECTED",
                    "LEAN_AUTO_SKIPPED_UNPROVABLE_FP",
                )
            )
        )

        grad_sig = inspect.signature(agent_workflow.run_graduate)
        grad_defaults_ok = bool(
            grad_sig.parameters["parity_mode"].default == "kl_tol"
            and float(grad_sig.parameters["max_kl"].default) > 0.0
        )

        # diff_tester kl_tol vs bit_exact
        base_buf = diff_tester.pack_elements([1.0, 2.0, -0.5, 0.25], "f16")
        cand_buf = diff_tester.pack_elements([1.001, 1.999, -0.5, 0.25], "f16")
        cmp_kl = diff_tester.compare_outputs(base_buf, cand_buf, dtype="f16")
        cmp_bit = diff_tester.compare_outputs(base_buf, cand_buf, dtype="f16", parity_mode="bit_exact")
        diff_modes_ok = bool(
            cmp_kl["ok"] is True
            and cmp_kl["parity_mode"] == "kl_tol"
            and cmp_kl["bitwise_match"] is False
            and cmp_bit["ok"] is False
            and cmp_bit["error_code"] == "BITWISE_MISMATCH"
        )

        # Loud missing-toolchain warnings + FP circuit-breaker auto-skip
        empty_home = tmp / "empty_home"
        empty_home.mkdir()
        isolated_env = {"PATH": "", "HOME": str(empty_home)}
        ptx_sync = tmp / "splitkv_sync_kernel.ptx"
        ptx_sync.write_text(_SYNC_SPLITKV_PTX, encoding="utf-8")
        ptx_fp = tmp / "softmax_approx_kernel.ptx"
        ptx_fp.write_text(_FP_APPROX_PTX, encoding="utf-8")

        from unittest.mock import patch
        from cuda_xray import analyzer
        with patch.object(analyzer, "discover_cuda_tool", return_value=None):
            dc_missing = agent_workflow.run_dev_check(ptx_sync, env=isolated_env)
            dc_fp = agent_workflow.run_dev_check(ptx_fp, env=isolated_env)

        warn_codes = {w.get("code") for w in (dc_missing.get("warnings") or []) if isinstance(w, dict)}
        loud_missing_ok = bool(
            "EVTCHK_NOT_FOUND" in warn_codes
            and "LEAN_TOOLCHAIN_MISSING" in warn_codes
            and (dc_fp.get("lean_proof") or {}).get("status") == "LEAN_AUTO_SKIPPED_UNPROVABLE_FP"
        )

        c5_ok = bool(skill_ok and grad_defaults_ok and diff_modes_ok and loud_missing_ok)
        cases["case5_permanent_contracts"] = {
            "ok": c5_ok,
            "skill_bytes": len(skill_raw),
            "skill_ok": skill_ok,
            "grad_defaults_ok": grad_defaults_ok,
            "diff_modes_ok": diff_modes_ok,
            "loud_missing_toolchain_ok": loud_missing_ok,
            "missing_warning_codes": sorted(str(x) for x in warn_codes),
            "fp_circuit_breaker_status": (dc_fp.get("lean_proof") or {}).get("status"),
        }

    all_ok = all(bool(v.get("ok")) for v in cases.values())
    return {
        "schema": "cuda-xray-hy41-backtest/1",
        "ok": all_ok,
        "source_mode": source_mode,
        "matched_receipt_files": matched_files,
        "cases_passed": sum(1 for v in cases.values() if v.get("ok")),
        "cases_total": len(cases),
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backtest cuda-xray v0.6 methodology fixes across 5 historical regression cases.")
    ap.add_argument("--receipts-dir", default=None, help="Optional read-only directory containing real campaign receipts")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    args = ap.parse_args(argv)

    rdir = Path(args.receipts_dir) if args.receipts_dir else None
    report = run_backtest(rdir)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== CUDA X-Ray Hy4.1 Methodology Backtest ({report['source_mode']}) ===")
        for name, item in report["cases"].items():
            status = "PASS" if item.get("ok") else "FAIL"
            print(f"  [{status}] {name}")
        print(f"Result: {report['cases_passed']}/{report['cases_total']} passed")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
