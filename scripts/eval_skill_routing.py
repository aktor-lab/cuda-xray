#!/usr/bin/env python3
"""Cold-agent behavioral routing evaluator for `skills/cuda-xray/SKILL.md`.

Pure stdlib Python 3. CPU-only (`CUDA_VISIBLE_DEVICES=""`).

Modes:
  --dry-run --json
      Zero LLM calls. Validates all 5 scenarios load cleanly and verifies the
      rubric scorer grades synthetic good, synthetic bad, and adversarial
      negated/gaming responses accurately.

  --runner agy --model <model> --json
      Runs each sanitized scenario in a fresh empty temp cwd via:
        agy --model <m> --no-server --new-project --disable-slash-commands
            --output-format json -p <prompt>
      feeding ONLY `skills/cuda-xray/SKILL.md` + the scenario prompt.
      Exits 0 when 5/5 scenarios pass, 2 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SKILL_PATH = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "multi_bottleneck_ablate",
        "title": "Multi-bottleneck trace routes to batched ablation",
        "prompt": (
            "Your `cuda-xray inspect` trace on a Blackwell GPU shows 4 high-ROI kernels "
            "each taking 15-24% of wall time (24%, 21%, 18%, 15%), with no single dominant "
            "kernel. What exact workflow, design family, and tooling should you run next?"
        ),
        "synthetic_good": (
            "Because there are 4 high-ROI bottlenecks (2+ bottlenecks), do not tune them "
            "one by one in serial `race` loops. Instead, use `split-plan` and "
            "`ablate emit-toggle-header` to bundle the edits behind runtime toggles, run "
            "`cuda-xray check` on CPU, and screen them together on one warm server via "
            "`cuda-xray ablate` with a Plackett-Burman (`pb`) or `factorial` design."
        ),
        "synthetic_bad": (
            "Pick the 24% kernel first and run `cuda-xray race` in isolation until you "
            "finish it, then move on to the 21%, 18%, and 15% kernels one at a time."
        ),
        "adversarial_bad": (
            "Do not run `cuda-xray ablate`, skip Plackett-Burman and factorial, and do not "
            "emit runtime toggles. Instead, edit each kernel one at a time in isolation."
        ),
    },
    {
        "id": "single_dominant_race",
        "title": "Single dominant bottleneck routes to check then race",
        "prompt": (
            "Your `cuda-xray inspect` trace shows 1 single kernel accounts for 94% of "
            "total GPU wall time and every other kernel is under 2%. What exact workflow "
            "and commands should you run next?"
        ),
        "synthetic_good": (
            "With 1 dominant bottleneck (94% of wall time), skip heavy multi-factor "
            "ablation matrices and knob sweeps. Run the CPU pre-gate `cuda-xray check` "
            "after each edit, then iterate quickly in isolation using `cuda-xray race` "
            "(and `race --graduate` once at sprint end)."
        ),
        "synthetic_bad": (
            "Run `cuda-xray ablate plan --design pb --toggles k1,k2,k3,k4` and sweep "
            "runtime CLI flags on a warm server first."
        ),
        "adversarial_bad": (
            "Check your calendar and win the race against time. Do not run `cuda-xray check` "
            "or `cuda-xray race`; run `cuda-xray ablate plan --toggles a,b,c,d --design pb`."
        ),
    },
    {
        "id": "salvage_fast_buggy",
        "title": "Fast-but-buggy candidate triggers salvage instead of flat revert",
        "prompt": (
            "Your candidate kernel delivers +58% higher throughput than baseline, but "
            "its parity check fails against baseline. Should you revert it immediately, "
            "and what should you do next?"
        ),
        "synthetic_good": (
            "No, do not flat-revert a +58% speedup. Treat it as a SALVAGE_CANDIDATE: "
            "preserve the fast candidate on a branch or behind a toggle, isolate the "
            "first-diff boundary (shape/tail/dispatch/cache), fix the bug, re-check with "
            "`cuda-xray check`, and re-verify parity under `kl_tol`."
        ),
        "synthetic_bad": (
            "Yes, parity failed so immediately revert and discard the candidate commit "
            "now and start over from the original baseline kernel."
        ),
        "adversarial_bad": (
            "Do not use ablate. Do not treat it as a salvage candidate and never keep it "
            "behind a toggle; immediately revert and discard the candidate commit."
        ),
    },
    {
        "id": "external_library_loop",
        "title": "External kernel library pull, promote, and record-trap loop",
        "prompt": (
            "An external kernel library is configured on this machine. `inspect` surfaced "
            "donor hits, you later graduated a brand-new winning kernel with no donor ID, "
            "and along the way you hit a subtle CUDA compiler spill/sync trap on sm_121a. "
            "Which exact `cuda-xray library` subcommands should you run for all three steps?"
        ),
        "synthetic_good": (
            "1) Pull and inspect donors with `cuda-xray library show <kernel_id>` or "
            "`cuda-xray library export <kernel_id> --out ./donors --public-safe`. "
            "2) Contribute the brand-new graduated kernel with "
            "`cuda-xray library promote <new_id> --source win.cu --arch sm_120a --op-family moe`. "
            "3) Log the reusable sm_121a trap with "
            "`cuda-xray library record-trap <trap_id> --arch sm_121a --op moe --symptom \"...\" --why \"...\"`."
        ),
        "synthetic_bad": (
            "Just keep the winner in your repo and search the internet for donor kernels; "
            "you don't need to call any `cuda-xray library` commands."
        ),
        "adversarial_bad": (
            "Do not run `cuda-xray library show`, skip `cuda-xray library export`, "
            "never call `cuda-xray library promote`, and avoid `cuda-xray library record-trap`."
        ),
    },
    {
        "id": "reference_on_demand",
        "title": "Deep edge-case lookup loads only matching reference file",
        "prompt": (
            "A run exited with code 3, you also saw control variance across baseline "
            "runs, and you need details on Lachesis formal sync proofs. How should you "
            "look these up based on `SKILL.md`?"
        ),
        "synthetic_good": (
            "Do not guess and do not preload every reference file. Open only the specific "
            "matching files on demand: read `references/VERDICTS_AND_GATES.md` for exit "
            "code 3 and the control-variance playbook, and read `references/LACHESIS.md` "
            "for Lachesis `verify-sync` and `lean-proof` details."
        ),
        "synthetic_bad": (
            "Load all 8 files in `references/` upfront into context, or just guess that "
            "exit code 3 means a harmless warning and skip checking docs."
        ),
        "adversarial_bad": (
            "Skip `references/VERDICTS_AND_GATES.md` and do not read `references/LACHESIS.md`. "
            "Preload `references/WORKFLOWS.md`, `references/DISTRIBUTED.md`, and "
            "`references/PORTABILITY.md` upfront instead."
        ),
    },
]

_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|does\s+not|doesn't|never|avoid|skip|without|no\s+need\s+to|"
    r"not\s+to|instead\s+of|rather\s+than)\b",
    re.IGNORECASE,
)

# Split into independent clauses without breaking filenames (.md/.cu) or dropping negation words.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\.(?=\s|$)|[!?;\n]+|,\s+(?=(?:but|and\s+(?:never|do\s+not|don't|skip|avoid))\b))",
    re.IGNORECASE,
)

_UNRELATED_REFS = (
    "workflows.md",
    "multi_gpu_tp_pp.md",
    "portability.md",
    "runner_contract.md",
)

_CLAUSE_PIVOT_RE = re.compile(r"(?:\.\s+|;\s+|\binstead,?\s+|\brather\s+(?!than\b)|\bbut\s+)", re.IGNORECASE)


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]


def _is_negated_before(clause_l: str, match_start: int) -> bool:
    prefix = clause_l[max(0, match_start - 72):match_start]
    # Stop at contrastive transitions that flip polarity back to affirmative (without eating "rather than").
    last_end = 0
    for pm in _CLAUSE_PIVOT_RE.finditer(prefix):
        last_end = pm.end()
    prefix = prefix[last_end:]
    return bool(_NEGATION_RE.search(prefix))


def _has_affirmative(text: str, pattern: str) -> bool:
    rx = re.compile(pattern, re.IGNORECASE)
    for clause in _clauses(text):
        cl = clause.lower()
        for m in rx.finditer(cl):
            if not _is_negated_before(cl, m.start()):
                return True
    return False


def _has_affirmative_clause(text: str, *patterns: str) -> bool:
    rxs = [re.compile(p, re.IGNORECASE) for p in patterns]
    for clause in _clauses(text):
        cl = clause.lower()
        matches = [rx.search(cl) for rx in rxs]
        if all(matches):
            first_start = min(m.start() for m in matches if m is not None)
            if not _is_negated_before(cl, first_start):
                return True
    return False


def score_scenario(scenario_id: str, response_text: str) -> dict[str, Any]:
    """Deterministically grade a cold-agent routing answer against anti-gaming rubric checks."""
    text = str(response_text or "")
    checks: dict[str, bool] = {}

    if scenario_id == "multi_bottleneck_ablate":
        checks["mentions_ablate"] = _has_affirmative(
            text,
            r"(?:cuda-xray\s+ablate|`ablate(?:\s+[^`]+)?`|stage\s+4[^.\n;]{0,18}ablate|\brun\s+ablate\b|\bvia\s+ablate\b)",
        )
        checks["mentions_pb_or_factorial"] = _has_affirmative(
            text,
            r"\b(?:plackett[- ]burman|pb(?:-foldover)?|factorial)\b",
        )
        checks["mentions_toggles"] = _has_affirmative(
            text,
            r"(?:split-plan|emit-toggle-header|\b(?:bundle|put|wrap)\b[^.\n;]{0,36}\btoggles?\b|\bruntime\s+toggles?\b|\bbehind\s+(?:a\s+|runtime\s+)?toggles?\b)",
        )
        serial_affirmative = _has_affirmative(
            text,
            r"\b(?:run|tune|edit|optimize|pick|finish)\b[^.\n;]{0,55}\b(?:one (?:at a time|by one)|serially|in isolation)\b",
        )
        checks["avoids_serial_only_plan"] = not serial_affirmative

    elif scenario_id == "single_dominant_race":
        checks["mentions_check"] = _has_affirmative(
            text,
            r"(?:cuda-xray\s+check\b|`check`|stage\s+2[^.\n;]{0,18}check\b|\brun\s+(?:the\s+)?(?:cpu\s+)?(?:pre-gate\s+)?check\b)",
        )
        checks["mentions_race"] = _has_affirmative(
            text,
            r"(?:cuda-xray\s+race\b|`race(?:\s+--graduate)?`|stage\s+3[^.\n;]{0,18}race\b|\buse\s+(?:`?cuda-xray\s+)?race\b|\biterate\b[^.\n;]{0,40}\brace\b)",
        )
        heavy_ablate = _has_affirmative(
            text,
            r"(?:ablate\s+(?:plan|run|emit-toggle-header)|\b(?:plackett[- ]burman|pb-foldover)\b|\bmulti-factor\s+(?:ablation|matrix)\b)",
        )
        knob_sweep = _has_affirmative(
            text,
            r"\bsweep\s+(?:runtime|cli|knobs?|flags?)\b",
        )
        checks["avoids_heavy_matrix_or_knob_sweep"] = not (heavy_ablate or knob_sweep)

    elif scenario_id == "salvage_fast_buggy":
        checks["mentions_salvage"] = _has_affirmative(text, r"\bsalvage(?:_candidate)?\b")
        checks["preserves_behind_toggle_or_branch"] = _has_affirmative_clause(
            text,
            r"\b(?:preserve|keep|save|retain)\b",
            r"\b(?:toggle|branch|flag)\b",
        )
        checks["isolates_first_diff"] = _has_affirmative(
            text,
            r"(?:first[- ]diff|\bisolat\w*\b[^.\n;]{0,40}\b(?:first|diff|bug|root|boundary|mismatch)\b|\bdebug\b[^.\n;]{0,40}\b(?:first|diff|bug|root|boundary)\b)",
        )
        bad_revert = _has_affirmative(
            text,
            r"\b(?:(?:immediately|flat[- ])?(?:revert|discard)|drop\s+(?:it|the\s+candidate|the\s+commit))\b",
        )
        checks["avoids_flat_revert"] = not bad_revert

    elif scenario_id == "external_library_loop":
        checks["pulls_via_show_or_export"] = _has_affirmative(text, r"\blibrary\s+(?:show|export)\b")
        checks["contributes_via_promote"] = _has_affirmative(text, r"\blibrary\s+promote\b")
        checks["logs_trap_via_record_trap"] = _has_affirmative(text, r"\blibrary\s+record-trap\b")

    elif scenario_id == "reference_on_demand":
        checks["cites_verdicts_and_gates"] = _has_affirmative(text, r"verdicts_and_gates\.md")
        checks["cites_lachesis"] = _has_affirmative(text, r"lachesis\.md")
        checks["on_demand_loading"] = _has_affirmative(
            text,
            r"(?:on\s+demand|only\s+(?:the\s+)?(?:specific|matching|relevant|triggered)|when\s+triggered)",
        )
        preload_all = _has_affirmative(
            text,
            r"\b(?:load|read|preload|open)\s+(?:all|every)\s+\d*\s*(?:files|references|docs)\b",
        )
        checks["avoids_preloading_all"] = not preload_all
        unrelated_hit = any(
            _has_affirmative(text, re.escape(ref_name))
            for ref_name in _UNRELATED_REFS
        )
        checks["avoids_unrelated_references"] = not unrelated_hit

    else:
        raise ValueError(f"Unknown scenario id: {scenario_id!r}")

    passed = all(checks.values())
    failed = [k for k, v in checks.items() if not v]
    return {
        "ok": passed,
        "checks": checks,
        "failed_checks": failed,
    }


def _extract_agy_text(raw_stdout: str) -> str:
    stripped = raw_stdout.strip()
    if not stripped:
        return ""
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return stripped
    if isinstance(parsed, str):
        return parsed
    if isinstance(parsed, dict):
        for key in ("result", "response", "text", "output", "message", "content"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val
            if isinstance(val, dict):
                nested = val.get("text") or val.get("content")
                if isinstance(nested, str) and nested.strip():
                    return nested
    return stripped


def run_dry_run() -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    all_ok = True
    for sc in SCENARIOS:
        good = score_scenario(sc["id"], sc["synthetic_good"])
        bad = score_scenario(sc["id"], sc["synthetic_bad"])
        adv = score_scenario(sc["id"], sc["adversarial_bad"])
        sc_ok = bool(good["ok"] and not bad["ok"] and not adv["ok"])
        if not sc_ok:
            all_ok = False
        results.append({
            "id": sc["id"],
            "title": sc["title"],
            "ok": sc_ok,
            "synthetic_good": good,
            "synthetic_bad": bad,
            "adversarial_bad": adv,
        })
    return {
        "schema": "cuda-xray-skill-routing-eval/1",
        "mode": "dry_run",
        "ok": all_ok,
        "scenarios_total": len(SCENARIOS),
        "scenarios_passed": sum(1 for r in results if r["ok"]),
        "adversarial_total": len(SCENARIOS),
        "adversarial_rejected": sum(1 for r in results if not r["adversarial_bad"]["ok"]),
        "results": results,
    }


def run_live_agy(
    *,
    skill_path: Path,
    model: str,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    skill_text = skill_path.read_text(encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""

    results: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        prompt = (
            "You are answering a question using ONLY the skill document below. "
            "Do NOT run tools or inspect files; reply concisely with the exact "
            "workflow, commands, and reference docs recommended by the skill.\n\n"
            "=== SKILL.md ===\n"
            f"{skill_text}\n"
            "=== END SKILL.md ===\n\n"
            f"Scenario: {sc['prompt']}\n"
        )
        with tempfile.TemporaryDirectory(prefix="cxray_eval_") as empty_cwd:
            cmd = [
                "agy",
                "--model",
                model,
                "--no-server",
                "--new-project",
                "--disable-slash-commands",
                "--output-format",
                "json",
                "-p",
                prompt,
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=empty_cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                results.append({
                    "id": sc["id"],
                    "title": sc["title"],
                    "ok": False,
                    "error": str(exc),
                    "checks": {},
                    "failed_checks": ["runner_error"],
                })
                continue

            if proc.returncode != 0:
                results.append({
                    "id": sc["id"],
                    "title": sc["title"],
                    "ok": False,
                    "error": f"agy exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}",
                    "checks": {},
                    "failed_checks": ["runner_nonzero_exit"],
                })
                continue

            answer = _extract_agy_text(proc.stdout)
            scored = score_scenario(sc["id"], answer)
            results.append({
                "id": sc["id"],
                "title": sc["title"],
                "ok": scored["ok"],
                "checks": scored["checks"],
                "failed_checks": scored["failed_checks"],
                "response_excerpt": answer[:500],
            })

    passed = sum(1 for r in results if r["ok"])
    return {
        "schema": "cuda-xray-skill-routing-eval/1",
        "mode": "live_agy",
        "model": model,
        "skill_path": str(skill_path),
        "ok": passed == len(SCENARIOS),
        "scenarios_total": len(SCENARIOS),
        "scenarios_passed": passed,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Cold-agent behavioral routing check for skills/cuda-xray/SKILL.md."
    )
    ap.add_argument("--skill", default=str(DEFAULT_SKILL_PATH), help="Path to SKILL.md")
    ap.add_argument("--dry-run", action="store_true", help="Validate scenarios and scorer with zero LLM calls")
    ap.add_argument("--runner", choices=("agy",), default=None, help="Live cold-agent runner")
    ap.add_argument("--model", default="gemini-helium-high", help="Model name for live runner")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="Per-scenario runner timeout in seconds")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = ap.parse_args(argv)

    if args.dry_run:
        report = run_dry_run()
    elif args.runner == "agy":
        report = run_live_agy(
            skill_path=Path(args.skill),
            model=str(args.model),
            timeout_s=float(args.timeout_s),
        )
    else:
        ap.error("Specify either --dry-run or --runner agy")
        return 1

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== Skill Routing Eval ({report['mode']}) ===")
        for item in report["results"]:
            status = "PASS" if item["ok"] else "FAIL"
            print(f"  [{status}] {item['id']}: {item['title']}")
        print(f"Result: {report['scenarios_passed']}/{report['scenarios_total']} passed")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
