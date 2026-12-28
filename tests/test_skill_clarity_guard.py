"""Anti-muddle structural, readability, hygiene, CLI example, and routing dry-run guards for `SKILL.md`.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), pure Python stdlib.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import unittest

from cuda_xray import cli

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_MD = REPO_ROOT / "skills" / "cuda-xray" / "SKILL.md"
VERDICTS_MD = REPO_ROOT / "skills" / "cuda-xray" / "references" / "VERDICTS_AND_GATES.md"
CONTRACT_MD = REPO_ROOT / "docs" / "SKILL_DESIGN_CONTRACT.md"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "eval_skill_routing.py"
KLIB_HOOK = REPO_ROOT / "src" / "cuda_xray" / "klib_hook.py"
REFS_DIR = REPO_ROOT / "skills" / "cuda-xray" / "references"

_FORBIDDEN_NON_ASCII_RE = re.compile(r"[\u2013\u2014\u2018\u2019\u201c\u201d\u2190-\u21ff]")
_ALL_CAPS_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")
_EXCLUDED_ALL_CAPS = frozenset({"CUDA_VISIBLE_DEVICES"})


def _extract_skill_cli_commands(text: str) -> list[list[str]]:
    """Extract runnable `cuda-xray ...` command argvs from fenced code blocks and full inline examples."""
    raw_lines: list[str] = []

    # 1. Fenced code blocks (join trailing `\` line continuations)
    for m in re.finditer(r"```(?:bash|sh)?\n(.*?)```", text, flags=re.DOTALL):
        buf = ""
        for line in m.group(1).splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.endswith("\\"):
                buf += stripped[:-1].strip() + " "
                continue
            full = (buf + stripped).strip()
            buf = ""
            if "cuda-xray " in full:
                raw_lines.append(full)
        if buf.strip() and "cuda-xray " in buf:
            raw_lines.append(buf.strip())

    # 2. Full inline backtick examples starting with (optional env +) `cuda-xray <verb> ...`
    for m in re.finditer(r"`((?:CUDA_VISIBLE_DEVICES=\"\"\s+)?cuda-xray\s+[^`\n]+)`", text):
        cand = m.group(1).strip()
        if cand in raw_lines:
            continue
        # Skip bare prose references like `cuda-xray library match` lacking required args
        tokens = cand.split()
        idx = tokens.index("cuda-xray")
        if idx + 1 < len(tokens) and tokens[idx + 1] in ("doctor", "build-fast"):
            raw_lines.append(cand)

    argvs: list[list[str]] = []
    for cmd_line in raw_lines:
        # Handle optional `[a | b | c]` groups by expanding the base form + each alternative.
        opt_m = re.search(r"\s*\[([^\]]+)\]", cmd_line)
        variants = [cmd_line]
        if opt_m:
            base = (cmd_line[: opt_m.start()] + cmd_line[opt_m.end() :]).strip()
            variants = [base]
            for alt in opt_m.group(1).split("|"):
                alt_s = alt.strip()
                if alt_s:
                    variants.append(f"{cmd_line[: opt_m.start()].strip()} {alt_s}{cmd_line[opt_m.end() :]}".strip())
        for var in variants:
            toks = shlex.split(var)
            if "cuda-xray" not in toks:
                continue
            cx_idx = toks.index("cuda-xray")
            argv = toks[cx_idx + 1 :]
            if argv:
                argvs.append(argv)
    return argvs


class TestSkillClarityGuard(unittest.TestCase):
    def test_plain_ascii_across_skill_verdicts_and_contract(self) -> None:
        for path in (SKILL_MD, VERDICTS_MD, CONTRACT_MD):
            text = path.read_text(encoding="utf-8")
            bad = _FORBIDDEN_NON_ASCII_RE.findall(text)
            self.assertEqual(bad, [], f"Non-ASCII punctuation {bad!r} found in {path.relative_to(REPO_ROOT)}")
            non_ascii = [ch for ch in text if ord(ch) >= 128]
            self.assertEqual(non_ascii, [], f"Non-ASCII chars {non_ascii[:5]!r} found in {path.relative_to(REPO_ROOT)}")

    def test_skill_md_size_line_header_and_jargon_caps(self) -> None:
        raw = SKILL_MD.read_bytes()
        text = raw.decode("utf-8")
        lines = text.splitlines()

        self.assertLessEqual(len(raw), 12288, f"SKILL.md is {len(raw)} bytes (> 12,288 B cap)")
        self.assertLessEqual(len(lines), 195, f"SKILL.md has {len(lines)} lines (> 195 line cap)")

        # Require the 4-stage loop heading to exist before counting intro bullets.
        found_stage_loop = False
        pre_stage_bullets = []
        for line in lines:
            if line.startswith("## The 4-Stage Loop"):
                found_stage_loop = True
                break
            if re.match(r"^\s*[-*]\s+", line):
                pre_stage_bullets.append(line)
        self.assertTrue(found_stage_loop, "SKILL.md missing required '## The 4-Stage Loop' heading")
        self.assertLessEqual(
            len(pre_stage_bullets),
            5,
            f"Found {len(pre_stage_bullets)} intro bullets before 4-stage loop (> 5 cap): {pre_stage_bullets}",
        )

        tokens = {
            tok for tok in _ALL_CAPS_TOKEN_RE.findall(text)
            if tok not in _EXCLUDED_ALL_CAPS
        }
        self.assertLessEqual(
            len(tokens),
            10,
            f"SKILL.md contains {len(tokens)} distinct ALL_CAPS_UNDERSCORE tokens (> 10 cap): {sorted(tokens)}",
        )

    def test_ordered_4stage_router_branch_library_and_ref_links(self) -> None:
        text = SKILL_MD.read_text(encoding="utf-8")

        stage_patterns = [
            r"^###\s+Stage\s+1:\s+`inspect`",
            r"^###\s+Stage\s+2:\s+`check`",
            r"^###\s+Stage\s+3:\s+`race`",
            r"^###\s+Stage\s+4:\s+`ablate`",
        ]
        positions = []
        for pat in stage_patterns:
            m = re.search(pat, text, flags=re.MULTILINE)
            self.assertIsNotNone(m, f"Missing ordered heading matching {pat!r}")
            positions.append(m.start())
        self.assertEqual(positions, sorted(positions), "4-stage headings are out of order")

        # Explicit single-vs-batched branch rule
        self.assertIn("Branch Rule", text)
        self.assertIn("ablate", text)
        self.assertIn("Plackett-Burman", text)
        self.assertIn("factorial", text)

        # Optional External Kernel Library pull/promote/record-trap section
        self.assertIn("Optional External Kernel Library", text)
        for cmd in ("library show", "library export", "library promote", "library record-trap"):
            self.assertIn(cmd, text, f"Missing external library workflow command {cmd!r}")

        # Verify relative links cover EVERY *.md file under skills/cuda-xray/references/
        all_refs = sorted(p.name for p in REFS_DIR.glob("*.md"))
        self.assertIn("VERDICTS_AND_GATES.md", all_refs)
        link_targets = {
            m.group(1).split("#", 1)[0].lstrip("./")
            for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text)
            if not m.group(1).startswith(("http://", "https://", "mailto:", "#"))
        }
        for ref_name in all_refs:
            rel = f"references/{ref_name}"
            self.assertIn(rel, link_targets, f"SKILL.md missing relative link to {rel}")
            self.assertTrue((SKILL_MD.parent / rel).is_file(), f"Broken relative link target: {rel}")

    def test_every_skill_md_cli_example_parses_cleanly(self) -> None:
        text = SKILL_MD.read_text(encoding="utf-8")
        argvs = _extract_skill_cli_commands(text)
        self.assertGreaterEqual(len(argvs), 20, f"Expected >= 20 CLI examples in SKILL.md, got {len(argvs)}")
        parser = cli.build_parser()
        for argv in argvs:
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                try:
                    parser.parse_args(argv)
                except SystemExit as exc:
                    self.fail(
                        f"SKILL.md example failed argparse ({exc.code}): cuda-xray {' '.join(argv)}\n"
                        f"stderr: {err_buf.getvalue()}"
                    )

    def test_public_hygiene_across_guarded_files(self) -> None:
        host_re = re.compile(r"(think" + r"station|sp" + r"ark1|sp" + r"ark2|site-" + r"[ab])", re.IGNORECASE)
        home_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+/")
        private_re = re.compile(r"aktor-" + r"kernel-library", re.IGNORECASE)
        job_re = re.compile(r"\bjob-[0-9a-f]{6,}\b", re.IGNORECASE)

        for path in (SKILL_MD, VERDICTS_MD, CONTRACT_MD, EVAL_SCRIPT, KLIB_HOOK):
            txt = path.read_text(encoding="utf-8")
            self.assertIsNone(host_re.search(txt), f"Internal hostname leaked in {path.relative_to(REPO_ROOT)}")
            self.assertIsNone(home_re.search(txt), f"Local /home path leaked in {path.relative_to(REPO_ROOT)}")
            self.assertIsNone(private_re.search(txt), f"Private repo name leaked in {path.relative_to(REPO_ROOT)}")
            self.assertIsNone(job_re.search(txt), f"Internal job ID leaked in {path.relative_to(REPO_ROOT)}")

    def test_eval_skill_routing_dry_run(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(EVAL_SCRIPT), "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=False,
            env={"CUDA_VISIBLE_DEVICES": "", "PATH": ""},
        )
        self.assertEqual(proc.returncode, 0, f"dry-run failed: {proc.stderr or proc.stdout}")
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "dry_run")
        self.assertEqual(data["scenarios_total"], 5)
        self.assertEqual(data["scenarios_passed"], 5)
        self.assertEqual(data["adversarial_total"], 5)
        self.assertEqual(data["adversarial_rejected"], 5)
        for item in data["results"]:
            self.assertTrue(item["synthetic_good"]["ok"], f"Good sample failed for {item['id']}")
            self.assertFalse(item["synthetic_bad"]["ok"], f"Bad sample unexpectedly passed for {item['id']}")
            self.assertFalse(item["adversarial_bad"]["ok"], f"Adversarial sample unexpectedly passed for {item['id']}")


if __name__ == "__main__":
    unittest.main()
