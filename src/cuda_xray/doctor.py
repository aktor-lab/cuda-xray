"""Live installation, skill-root alignment, and formal toolchain health check (`cuda-xray doctor`).

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly read-only. Uses portable `Path.home()`
resolution (or `env["HOME"]` when supplied) with zero hardcoded host paths.

Verifies:
  1. Live install parity against `--repo-dir` HEAD (catches stale installed snapshots).
  2. Symlink and `SKILL.md` content alignment across all 4 skill roots
     (`~/.agents/skills/cuda-xray`, `~/.gemini/config/skills/cuda-xray`,
     `~/.codex/skills/cuda-xray`, `~/.local/share/cuda-xray`) and `~/.local/bin/cuda-xray`.
  3. Live Lean 4 (`elan`, `lean`, `lake`) + Lachesis `evtchk` + `.olean` cache reachability
     and versions (emitting loud `LEAN_TOOLCHAIN_MISSING` / `EVTCHK_NOT_FOUND` findings when absent).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping, Sequence

from .lachesis import discover_evtchk
from .lean_proof import discover_lachesis_toolchain

DOCTOR_SCHEMA = "cuda-xray-doctor/1"
_RE_INSTALL_SLUG_SHA = re.compile(r"cuda-xray-([0-9a-f]{7,40})\b", re.IGNORECASE)


def _resolve_home(env: Mapping[str, str] | None = None) -> Path:
    if env is not None and "HOME" in env:
        raw = str(env.get("HOME") or "").strip()
        if raw:
            return Path(raw)
    return Path.home()


def _sha256_file(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _run_version_cmd(cmd: Sequence[str], *, env: Mapping[str, str] | None = None, timeout_s: float = 5.0) -> str | None:
    merged = dict(os.environ if env is None else env)
    merged["CUDA_VISIBLE_DEVICES"] = ""
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=merged,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    if proc.returncode != 0 and not out:
        return None
    return out.splitlines()[0].strip() if out else None


def _git_head_sha(repo_dir: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            sha = (proc.stdout or "").strip()
            return sha if sha else None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _discover_elan_bin(home: Path, env: Mapping[str, str] | None = None) -> tuple[str | None, str | None]:
    e = os.environ if env is None else env
    on_path = shutil.which("elan", path=e.get("PATH"))
    if on_path and Path(on_path).is_file() and os.access(on_path, os.X_OK):
        return str(Path(on_path).absolute()), "PATH"
    cands: list[tuple[Path, str]] = []
    if e.get("ELAN_HOME"):
        cands.append((Path(e["ELAN_HOME"]) / "bin" / "elan", "env_ELAN_HOME"))
    cands.extend([
        (home / ".local" / "bin" / "elan", "home_local_bin"),
        (home / ".local" / "opt" / "elan" / "bin" / "elan", "home_local_opt_elan"),
        (home / ".elan" / "bin" / "elan", "home_elan"),
    ])
    for cand, src in cands:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand.absolute()), src
    return None, None


def _extract_install_root_and_sha(bin_path: Path) -> tuple[str | None, str | None]:
    if not bin_path.exists() and not bin_path.is_symlink():
        return None, None
    try:
        resolved = bin_path.resolve()
    except OSError:
        resolved = bin_path

    # Detect git repo root or installed snapshot dir (e.g. ~/.local/opt/cuda-xray-<sha>)
    install_root: Path | None = None
    inferred_sha: str | None = None
    for parent in [resolved.parent] + list(resolved.parents)[:5]:
        if (parent / "skills" / "cuda-xray" / "SKILL.md").is_file() or (parent / "pyproject.toml").is_file():
            install_root = parent
            break
    if install_root is not None:
        inferred_sha = _git_head_sha(install_root)
        if inferred_sha is None:
            m = _RE_INSTALL_SLUG_SHA.search(install_root.name)
            if m:
                inferred_sha = m.group(1).lower()
    else:
        m = _RE_INSTALL_SLUG_SHA.search(str(resolved))
        if m:
            inferred_sha = m.group(1).lower()
    return (str(install_root) if install_root is not None else str(resolved.parent)), inferred_sha


def _sha_prefix_match(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    la, lb = a.strip().lower(), b.strip().lower()
    n = min(len(la), len(lb))
    return n >= 7 and la[:n] == lb[:n]


def run_doctor(
    *,
    repo_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit live install parity, skill-root alignment, and Lean 4 / Lachesis evtchk health."""
    e = os.environ if env is None else env
    home = _resolve_home(env)

    resolved_repo: Path | None = None
    if repo_dir is not None:
        resolved_repo = Path(repo_dir).resolve()
    else:
        cand_repo = Path(__file__).resolve().parents[2]
        if (cand_repo / "skills" / "cuda-xray" / "SKILL.md").is_file():
            resolved_repo = cand_repo

    repo_head_sha = _git_head_sha(resolved_repo) if resolved_repo is not None else None
    repo_skill_path = (resolved_repo / "skills" / "cuda-xray" / "SKILL.md") if resolved_repo is not None else None
    repo_skill_sha = _sha256_file(repo_skill_path) if repo_skill_path is not None else None

    findings: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # 1. Live CLI binary & install parity check (~/.local/bin/cuda-xray)
    local_bin_cli = home / ".local" / "bin" / "cuda-xray"
    local_bin_exists = local_bin_cli.exists()
    local_bin_is_symlink = local_bin_cli.is_symlink()
    local_bin_target = str(local_bin_cli.resolve()) if local_bin_exists else (
        str(os.readlink(local_bin_cli)) if local_bin_is_symlink else None
    )
    install_root, live_sha = _extract_install_root_and_sha(local_bin_cli)

    install_parity_ok = True
    if not local_bin_exists:
        install_parity_ok = False
        findings.append({
            "code": "LIVE_INSTALL_MISSING",
            "severity": "ERROR",
            "message": f"Live CLI symlink/binary not found at {local_bin_cli}.",
        })
    elif repo_head_sha and live_sha and not _sha_prefix_match(live_sha, repo_head_sha):
        install_parity_ok = False
        findings.append({
            "code": "LIVE_INSTALL_DRIFT",
            "severity": "ERROR",
            "message": (
                f"Live install drift detected: {local_bin_cli} points to {install_root} "
                f"(commit {live_sha[:12]}) != repo HEAD {repo_head_sha[:12]}."
            ),
            "live_commit": live_sha,
            "repo_head": repo_head_sha,
        })
    elif repo_head_sha and not live_sha:
        warnings.append({
            "code": "LIVE_INSTALL_SHA_UNKNOWN",
            "severity": "WARNING",
            "message": f"Could not determine commit SHA for live install at {install_root}.",
        })

    # 2. All 4 skill roots alignment check
    skill_root_specs: tuple[tuple[str, Path], ...] = (
        ("agents", home / ".agents" / "skills" / "cuda-xray"),
        ("gemini", home / ".gemini" / "config" / "skills" / "cuda-xray"),
        ("codex", home / ".codex" / "skills" / "cuda-xray"),
        ("local_share", home / ".local" / "share" / "cuda-xray"),
    )
    skill_roots_report: list[dict[str, Any]] = []
    skill_roots_all_ok = True
    for label, sroot in skill_root_specs:
        exists = sroot.exists()
        is_symlink = sroot.is_symlink()
        resolved_sroot = str(sroot.resolve()) if exists else None
        # Skill file may live at <root>/SKILL.md or <root>/skills/cuda-xray/SKILL.md
        skill_md: Path | None = None
        if exists:
            for cand_md in (sroot / "SKILL.md", sroot / "skills" / "cuda-xray" / "SKILL.md"):
                if cand_md.is_file():
                    skill_md = cand_md
                    break
        md_sha = _sha256_file(skill_md) if skill_md is not None else None
        matches_repo = bool(repo_skill_sha and md_sha and md_sha == repo_skill_sha)
        matches_live_install = bool(
            install_root and resolved_sroot and (
                resolved_sroot == install_root
                or resolved_sroot.startswith(install_root.rstrip("/") + "/")
            )
        )
        root_ok = bool(exists and skill_md is not None and (matches_repo if repo_skill_sha else True))
        if not exists:
            skill_roots_all_ok = False
            findings.append({
                "code": "SKILL_ROOT_MISSING",
                "severity": "ERROR",
                "root": label,
                "path": str(sroot),
                "message": f"Skill root `{label}` missing at {sroot}.",
            })
        elif skill_md is None:
            skill_roots_all_ok = False
            findings.append({
                "code": "SKILL_ROOT_INCOMPLETE",
                "severity": "ERROR",
                "root": label,
                "path": str(sroot),
                "message": f"Skill root `{label}` at {sroot} has no SKILL.md.",
            })
        elif repo_skill_sha and not matches_repo:
            skill_roots_all_ok = False
            findings.append({
                "code": "SKILL_ROOT_DRIFT",
                "severity": "ERROR",
                "root": label,
                "path": str(sroot),
                "message": (
                    f"Skill root `{label}` SKILL.md ({str(md_sha)[:12]}) differs from repo HEAD "
                    f"SKILL.md ({repo_skill_sha[:12]})."
                ),
            })
        skill_roots_report.append({
            "name": label,
            "path": str(sroot),
            "exists": exists,
            "is_symlink": is_symlink,
            "resolved_path": resolved_sroot,
            "skill_md_path": str(skill_md) if skill_md is not None else None,
            "skill_md_sha256": md_sha,
            "matches_repo_head": matches_repo,
            "matches_live_install": matches_live_install,
            "ok": root_ok,
        })

    # 3. Lean 4 (`elan`, `lean`, `lake`) + Lachesis `evtchk` + `.olean` cache health
    elan_bin, elan_source = _discover_elan_bin(home, env=env)
    tc = discover_lachesis_toolchain(env=env)
    evtchk_bin, evtchk_source = discover_evtchk(env=env)

    tool_env = dict(e)
    tool_env["CUDA_VISIBLE_DEVICES"] = ""
    if tc.get("elan_home"):
        tool_env["ELAN_HOME"] = str(tc["elan_home"])

    elan_version = _run_version_cmd([elan_bin, "--version"], env=tool_env) if elan_bin else None
    lean_version = _run_version_cmd([tc["lean_bin"], "--version"], env=tool_env) if tc.get("lean_bin") else None
    lake_version = _run_version_cmd([tc["lake_bin"], "--version"], env=tool_env) if tc.get("lake_bin") else None

    lean_ok = bool(tc.get("ok") and lean_version and lake_version)
    evtchk_ok = bool(evtchk_bin and Path(evtchk_bin).is_file() and os.access(evtchk_bin, os.X_OK))

    if not lean_ok:
        findings.append({
            "code": "LEAN_TOOLCHAIN_MISSING",
            "severity": "ERROR",
            "message": tc.get("error") or "Lean 4 (`elan`/`lean`/`lake`) or Lachesis .olean cache not reachable.",
            "install_remediation": tc.get("install_remediation"),
        })
    if not evtchk_ok:
        findings.append({
            "code": "EVTCHK_NOT_FOUND",
            "severity": "ERROR",
            "message": "Lachesis `evtchk` binary not found on PATH or portable ~/.local/opt/lachesis fallbacks.",
            "install_remediation": (
                'CUDA_VISIBLE_DEVICES="" ./scripts/install_lachesis_arm64.sh ~/.local/opt/lachesis'
            ),
        })

    toolchain_ok = bool(lean_ok and evtchk_ok)
    overall_ok = bool(install_parity_ok and skill_roots_all_ok and toolchain_ok)
    verdict = "HEALTHY" if overall_ok else "DRIFT_OR_MISSING_TOOLCHAIN"

    result: dict[str, Any] = {
        "schema": DOCTOR_SCHEMA,
        "ok": overall_ok,
        "verdict": verdict,
        "repo": {
            "repo_dir": str(resolved_repo) if resolved_repo is not None else None,
            "head_commit": repo_head_sha,
            "skill_md_sha256": repo_skill_sha,
        },
        "live_install": {
            "ok": install_parity_ok,
            "bin_path": str(local_bin_cli),
            "exists": local_bin_exists,
            "is_symlink": local_bin_is_symlink,
            "target": local_bin_target,
            "install_root": install_root,
            "live_commit": live_sha,
            "matches_repo_head": _sha_prefix_match(live_sha, repo_head_sha) if (live_sha and repo_head_sha) else None,
        },
        "skill_roots": {
            "ok": skill_roots_all_ok,
            "roots": skill_roots_report,
        },
        "toolchain": {
            "ok": toolchain_ok,
            "lean_ok": lean_ok,
            "evtchk_ok": evtchk_ok,
            "elan": {"path": elan_bin, "source": elan_source, "version": elan_version},
            "lean": {"path": tc.get("lean_bin"), "source": tc.get("toolchain_source"), "version": lean_version},
            "lake": {"path": tc.get("lake_bin"), "source": tc.get("toolchain_source"), "version": lake_version},
            "elan_home": tc.get("elan_home"),
            "lachesis_root": tc.get("lachesis_root"),
            "olean_cache_ready": bool(tc.get("olean_cache_ready")),
            "cached_module_count": int(tc.get("cached_module_count") or 0),
            "evtchk": {"path": evtchk_bin, "source": evtchk_source},
        },
        "findings": findings,
        "warnings": warnings,
        "exit_code": 0 if overall_ok else 2,
    }
    result["summary_text"] = format_doctor_summary(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def format_doctor_summary(res: Mapping[str, Any]) -> str:
    live = res.get("live_install") or {}
    sr = res.get("skill_roots") or {}
    tc = res.get("toolchain") or {}
    repo = res.get("repo") or {}
    lines = [
        f"=== CUDA X-Ray DOCTOR: {res.get('verdict')} ===",
        (
            f"Repo HEAD: {(repo.get('head_commit') or 'none')[:12]} | "
            f"Live Install: {(live.get('live_commit') or 'missing')[:12]} "
            f"(ok={live.get('ok')}, bin={live.get('bin_path')})"
        ),
        f"Skill Roots (4): ok={sr.get('ok')}",
    ]
    for r in sr.get("roots") or []:
        lines.append(
            f"  - {r['name']:11s}: exists={r['exists']} matches_repo={r['matches_repo_head']} path={r['path']}"
        )
    lines.append(
        f"Toolchain: ok={tc.get('ok')} | lean={((tc.get('lean') or {}).get('version') or 'MISSING')} | "
        f"evtchk={(tc.get('evtchk') or {}).get('path') or 'MISSING'} | "
        f"oleans={tc.get('cached_module_count', 0)}"
    )
    for f in res.get("findings") or []:
        lines.append(f"[FINDING] {f.get('code')}: {f.get('message')}")
    for w in res.get("warnings") or []:
        lines.append(f"[WARN]    {w.get('code')}: {w.get('message')}")
    return "\n".join(lines)
