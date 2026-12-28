# SKILL.md Design Contract

Maintainer rules that keep `skills/cuda-xray/SKILL.md` readable as a clean progressive-disclosure introduction and 4-stage router while allowing `cuda-xray` to evolve cleanly.

## Purpose of `SKILL.md`

`SKILL.md` is the entry point loaded into an agent's context window on activation. Its job is to orient the agent quickly in under 200 lines:

1. Scope (supported GPU architectures, SKU count, `doctor` pre-flight, anti-checklist norm).
2. At most 4-5 short core principles before Stage 1.
3. The 4-stage loop (`inspect` -> `check` -> `race` -> `ablate`) with an explicit single-bottleneck vs multi-change branch rule.
4. The optional external kernel library workflow (pull -> contribute winner -> record trap), strictly generic and public-safe.
5. An incremental relink line and a complete reference map pointing to every file under `skills/cuda-xray/references/`.
6. A concise exit-code summary pointing to `references/VERDICTS_AND_GATES.md`.

## Where New Features & Details Go

- **New CLI flags, verdict codes, exit codes, parity edge cases, salvage/variance playbooks, and plugin settings** go in `skills/cuda-xray/references/VERDICTS_AND_GATES.md` (and relevant topic reference files + CLI coach output), NOT stacked into `SKILL.md`'s intro bullets.
- **Genuine workflow or stage upgrades** refine or replace the matching stage section in place. Never append sprawling chronological patch notes or ALL-CAPS flag dumps.
- **Internal constants and jargon** belong in `references/VERDICTS_AND_GATES.md` so `SKILL.md` stays scannable for both frontier and smaller models.

## Required Style & Hygiene

- **Plain ASCII punctuation only** across `SKILL.md`, `references/VERDICTS_AND_GATES.md`, and this contract (zero em/en dashes U+2013/U+2014, zero smart quotes, zero Unicode arrows).
- **Public-safe hygiene:** zero private repo names, zero local absolute user home paths, zero internal hostnames, and zero internal job IDs in tracked files.
- **Complete reference linking:** every `*.md` file under `skills/cuda-xray/references/` must have a verified relative link in `SKILL.md`.

## Mandatory Gates for Every `SKILL.md` Change

1. **Structural clarity & hygiene guard:**
   ```bash
   CUDA_VISIBLE_DEVICES="" python3 -m unittest tests/test_skill_clarity_guard.py
   ```
   Enforces plain ASCII, byte cap (`<= 12,288` B), line cap (`<= 195` lines), pre-Stage-1 bullet cap (`<= 5`), distinct `ALL_CAPS_UNDERSCORE` cap (`<= 10`, excluding `CUDA_VISIBLE_DEVICES`), ordered 4-stage headings, branch rule, external library section, verified reference links, CLI example argparse validity, public hygiene, and `eval_skill_routing.py --dry-run` (positives, bads, and adversarial negatives).

2. **Methodology backtest:**
   ```bash
   CUDA_VISIBLE_DEVICES="" python3 scripts/backtest_hy41_methodology.py
   ```
   Verifies all 10 methodology tokens across the progressive-disclosure pair `SKILL.md` + `references/VERDICTS_AND_GATES.md`.

3. **Cold-agent behavioral routing check:**
   ```bash
   CUDA_VISIBLE_DEVICES="" python3 scripts/eval_skill_routing.py --runner agy --model gemini-helium-high --json
   ```
   Confirms a zero-context agent reading only `SKILL.md` still picks the right path across all 5 scenarios (`5/5` pass required).
