"""Auto-gated agent-authored Lean 4 graduation proof workflow (`cuda-xray lean-proof`).

100% CPU-only (`CUDA_VISIBLE_DEVICES=""` in every subprocess) and read-only with respect
to any Lachesis `.olean` cache directory.

Subcommands:
  - `gate`: 4-check automatic eligibility gate (lifecycle stage, high-payoff kernel class,
    model tier + Lachesis/Lean toolchain reachability, and circuit-breaker policy).
  - `scaffold`: inspects pre-built Lachesis `.olean` modules and writes a focused,
    ready-to-compile Lean 4 proof skeleton (`sorry` only in the tactic body) plus a
    budget-tracking `state.json`.
  - `check`: enforces the hard 3-attempt / 5-minute circuit breaker, statically rejects
    escape hatches (`sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, `sorryAx`),
    runs fast single-file `lake env lean <proof.lean>` against the pre-built `.olean`
    cache (never `lake build`), and emits a structured receipt.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .lachesis import (
    _compile_cu_to_ptx,
    _cpu_only_env,
    _strip_comments_for_scan,
    slice_ptx_entry,
)

LEAN_PROOF_GATE_SCHEMA = "cuda-xray-lean-proof-gate/1"
LEAN_PROOF_SCAFFOLD_SCHEMA = "cuda-xray-lean-proof-scaffold/1"
LEAN_PROOF_STATE_SCHEMA = "cuda-xray-lean-proof-state/1"
LEAN_PROOF_RECEIPT_SCHEMA = "cuda-xray-lean-proof-receipt/1"

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_WALL_SECONDS = 300.0
DEFAULT_LEAN_TIMEOUT_S = 120.0
FALLBACK_RECOMMENDATION = "verify-sync + diff-test"

ALLOWED_AGENT_TIERS = ("auto", "frontier", "standard", "unknown")
ALLOWED_PROOF_KINDS = ("auto", "oob_safety", "sync_safety", "discrete_exact", "fp_bound")

DEFAULT_LACHESIS_ROOT_CANDIDATES: tuple[Path, ...] = (
    Path("/scratch/lachesis-sm120-patch/Lachesis"),
    Path("/scratch/lachesis-eval/Lachesis/Lachesis"),
    Path("/scratch/lachesis-eval/Lachesis"),
)

DEFAULT_ELAN_BIN_CANDIDATES: tuple[Path, ...] = (
    Path("/scratch/lachesis-eval/.elan/bin"),
)

_MODEL_ENV_VARS: tuple[str, ...] = (
    "CUDA_XRAY_AGENT_MODEL",
    "ORCA_AGENT_MODEL",
    "ORCA_MODEL",
    "AGENT_MODEL",
    "LLM_MODEL",
    "OPENAI_MODEL",
    "GEMINI_MODEL",
)

# Small/fast model tiers that must never auto-enter Lean 4 theorem proving.
_RE_SMALL_MODEL = re.compile(
    r"(?:^|[^a-z0-9])(?:flash|lite|mini|nano|haiku|small|tiny|fast|instant|turbo|"
    r"[1-9]b|1[0-4]b|7b|8b|3b|1b)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)

# Frontier reasoning / theorem-proving capable model identifiers.
_RE_FRONTIER_MODEL = re.compile(
    r"(?:frontier|"
    r"gemini[-_ .]*(?:2\.5|3|4)[^\n]*(?:pro|ultra|neon)|"
    r"gemini[-_ .]*(?:pro|ultra|neon)|"
    r"(?:^|[^a-z0-9])neon(?:[^a-z0-9]|$)|"
    r"(?:^|[^a-z0-9])o[13](?:[-_ .](?:pro|high|preview))?(?:[^a-z0-9]|$)|"
    r"gpt[-_ .]*(?:5|4\.5)|"
    r"(?:^|[^a-z0-9])codex(?:[^a-z0-9]|$)|"
    r"(?:^|[^a-z0-9])opus(?:[^a-z0-9]|$)|"
    r"sonnet[-_ .]*4|"
    r"deepseek[-_ .]*(?:r1|v3)|"
    r"qwen[-_ .]*(?:max|3[-_ .]*235b))",
    re.IGNORECASE,
)

# PTX instruction patterns for classifying high-payoff formal proof kernel classes.
_RE_PTX_ATOM_GLOBAL = re.compile(r"\b(?:atom|red)\.(?:global|sys|gpu)\b")
_RE_PTX_MEMBAR_GL = re.compile(r"\b(?:membar\.(?:gl|sys)|fence\.(?:acq_rel|sc)\.(?:gpu|sys))\b")
_RE_PTX_ATOM_ORDERED_GL = re.compile(
    r"\b(?:atom|red)\.(?:release|acquire|acq_rel)\.(?:gpu|sys)\b"
)
_RE_PTX_TMA = re.compile(r"\bcp\.async\.bulk\b")
_RE_PTX_MBARRIER = re.compile(r"\bmbarrier\.[A-Za-z0-9_.]+\b")
_RE_PTX_CP_ASYNC = re.compile(r"\bcp\.async\.(?:ca|cg)\b")
_RE_PTX_CP_ASYNC_CTRL = re.compile(r"\bcp\.async\.(?:commit_group|wait_group|wait_all)\b")

_RE_PTX_EX2_LG2 = re.compile(r"\b(?:ex2|lg2)\.approx\b")
_RE_PTX_RSQRT = re.compile(r"\b(?:rsqrt|sqrt)\.approx\b")
_RE_PTX_SIN_COS = re.compile(r"\b(?:sin|cos)\.approx\b")
_RE_PTX_WARP_CTA_RED = re.compile(
    r"\b(?:shfl\.sync|redux\.sync|(?:bar|barrier)(?:\.cta)?\.(?:sync|red))\b"
)
_RE_PTX_MAX_F32 = re.compile(r"\bmax\.(?:ftz\.)?(?:NaN\.)?f(?:32|16|16x2)\b")

_RE_PTX_VOTE_BALLOT = re.compile(r"\bvote\.(?:sync\.)?ballot\b")
_RE_PTX_REDUX_EXTREMA = re.compile(r"\bredux\.sync\.(?:max|min)\b")
_RE_PTX_SHFL_SYNC = re.compile(r"\bshfl\.sync\b")
_RE_PTX_SELP = re.compile(r"\bselp\.[A-Za-z0-9_]+\b")
_RE_PTX_SETP_ORD = re.compile(r"\bsetp\.(?:gt|ge|lt|le|gtu|geu|ltu|leu)\b")
_RE_PTX_SETP_ORD_DST = re.compile(
    r"\bsetp\.(?:gt|ge|lt|le|gtu|geu|ltu|leu)\.[A-Za-z0-9_.]+\s+(%p[A-Za-z0-9_$]+)\s*,"
)
_RE_PTX_SELP_PRED = re.compile(
    r"\bselp\.[A-Za-z0-9_.]+\s+[^,]+,[^,]+,[^,]+,\s*(%p[A-Za-z0-9_$]+)\s*;"
)
_RE_PTX_MMA_ANY = re.compile(r"\b(?:mma\.sync|wgmma\.mma_async|tcgen05\.mma)\b")
_RE_PTX_BIT_SCAN = re.compile(r"\b(?:popc|clz|brev|fns)\.[A-Za-z0-9_]+\b")
_RE_PTX_BFE = re.compile(r"\bbfe\.[A-Za-z0-9_]+\b")
_RE_PTX_BFI = re.compile(r"\bbfi\.[A-Za-z0-9_]+\b")
_RE_PTX_BIT_UNPACK = re.compile(r"\b(?:bfe|bfi|popc|clz|brev|fns)\.[A-Za-z0-9_]+\b")
_RE_PTX_SHIFT_MASK = re.compile(r"\b(?:shr|shl|and)\.[bu](?:16|32|64)\b")
_RE_PTX_LINKAGE_MARKERS = re.compile(
    r"\b(?:decodeKernelText|KLaunch\.Admits|KLaunch\.locate|Instr\.step|Exec\.Clean|Tools\.Check|Tools\.Exact)\b"
)

PROOF_LINKAGE_ABSTRACT = "abstract_model_only"
PROOF_LINKAGE_PTX = "ptx_linked"
ABSTRACT_LINKAGE_NOTE = (
    "proof_linkage=abstract_model_only: PROVED applies to the Lean mathematical model statements only. "
    "No theorem links this model to PTX execution, score computation, NaNs, sentinels, or synchronization."
)
PTX_LINKAGE_NOTE = (
    "proof_linkage=ptx_linked: Lean file references Lachesis PTX/execution semantics directly."
)

# Source fallback patterns when PTX is unavailable (e.g., `cuda-xray analyze` without nvcc).
_RE_SRC_SPLITKV = re.compile(r"\b(?:atomicAdd|atomicExch|atomicCAS)\b")
_RE_SRC_THREADFENCE = re.compile(r"\b(?:__threadfence(?:_system)?|membar\.(?:gl|sys))\b")
_RE_SRC_TMA = re.compile(r"\b(?:cp\.async\.bulk|mbarrier|cuda::barrier|tma_load)\b")
_RE_SRC_CP_ASYNC = re.compile(r"\b(?:cp\.async|__pipeline_memcpy_async|__pipeline_commit)\b")
_RE_SRC_EX2 = re.compile(r"\b(?:exp2f|__expf|expf|ex2\.approx)\b")
_RE_SRC_RSQRT = re.compile(r"\b(?:rsqrtf|__frsqrt_rn|rsqrt\.approx)\b")
_RE_SRC_RED = re.compile(r"\b(?:__shfl_(?:xor|down|up)_sync|__syncthreads|__reduce_max_sync)\b")
_RE_SRC_BALLOT = re.compile(r"\b(?:__ballot_sync|__popc|__clz|__brev|__fns|__byte_perm|__reduce_(?:max|min)_sync)\b")

# Forbidden Lean 4 escape hatches (checked on comment- and string-stripped code).
_ESCAPE_HATCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"\bimplemented_by\b")),
)
_RE_LEAN_SORRY = re.compile(r"\bsorry\b")
_RE_LEAN_OUTPUT_SORRY = re.compile(r"declaration\s+uses\s+'sorry'|sorryAx", re.IGNORECASE)

# Standard Lachesis modules by proof kind (all verified against pre-built `.olean` cache).
_KIND_PREFERRED_IMPORTS: dict[str, tuple[str, ...]] = {
    "oob_safety": ("Lachesis", "Model.Syntax", "Front.Prog", "Front.Kernel"),
    "sync_safety": ("Lachesis", "Model.Syntax", "Model.Model", "Front.Prog", "Tools.Check"),
    "discrete_exact": ("Lachesis", "Model.Syntax", "Front.Prog", "Tools.Exact"),
    "fp_bound": ("Lachesis", "Model.Syntax", "Model.Approx", "Model.Numerics", "Front.Prog"),
}

_CLASS_TO_KIND: dict[str, str] = {
    "complex_sync_oob": "sync_safety",
    "fused_fp_bound": "fp_bound",
    "discrete_exact": "discrete_exact",
}


def _is_exec(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _normalize_lachesis_root_candidate(cand: Path) -> Path | None:
    """Resolve `<cand>` or `<cand>/Lachesis` to a Lachesis Lake project root."""
    for p in (cand, cand / "Lachesis"):
        if (p / "lakefile.toml").is_file() or (p / "lakefile.lean").is_file():
            return p
    return None


def _list_cached_olean_modules(lachesis_root: Path) -> tuple[Path, list[str]]:
    """Inspect pre-built `.olean` files under `<lachesis_root>/.lake/build/lib/lean`."""
    lean_lib = lachesis_root / ".lake" / "build" / "lib" / "lean"
    modules: list[str] = []
    if not lean_lib.is_dir():
        return lean_lib, modules
    for olean in sorted(lean_lib.rglob("*.olean")):
        rel = olean.relative_to(lean_lib).with_suffix("")
        mod_name = ".".join(rel.parts)
        modules.append(mod_name)
    return lean_lib, modules


def _resolve_home_dir(env: Mapping[str, str] | None = None) -> Path | None:
    if env is not None and "HOME" in env:
        raw = str(env.get("HOME") or "").strip()
        return Path(raw) if raw else None
    try:
        return Path.home()
    except RuntimeError:
        return None


def _detect_elan_home_from_bin(
    bin_dir: Path,
    existing: str | None,
    *,
    bin_path: Path | None = None,
) -> str | None:
    if existing and (Path(existing) / "toolchains").is_dir():
        return existing
    cands = [bin_dir.parent, bin_dir.resolve().parent]
    if bin_path is not None:
        try:
            cands.append(bin_path.resolve().parent.parent)
        except OSError:
            pass
    for cand in cands:
        if (cand / "toolchains").is_dir():
            return str(cand)
    return existing


def _discover_lake_and_lean(
    lachesis_root: Path | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Find `lake` and `lean` binaries + matching `ELAN_HOME` without mutating external dirs."""
    e = os.environ if env is None else env
    home_dir = _resolve_home_dir(env)

    # 1. PATH
    path_lake = shutil.which("lake", path=e.get("PATH"))
    path_lean = shutil.which("lean", path=e.get("PATH"))
    if path_lake and path_lean and _is_exec(Path(path_lake)) and _is_exec(Path(path_lean)):
        elan_home = _detect_elan_home_from_bin(
            Path(path_lake).parent, e.get("ELAN_HOME"), bin_path=Path(path_lake)
        )
        if not elan_home and home_dir is not None:
            for cand_eh in (home_dir / ".local" / "opt" / "elan", home_dir / ".elan"):
                if (cand_eh / "toolchains").is_dir():
                    elan_home = str(cand_eh)
                    break
        return path_lake, path_lean, elan_home, "PATH"

    # 2. Portable user-local elan/bin directories (ELAN_HOME, ~/.local/bin, ~/.local/opt/elan/bin, ~/.elan/bin)
    bin_dirs: list[tuple[Path, str]] = []
    if e.get("ELAN_HOME"):
        bin_dirs.append((Path(e["ELAN_HOME"]) / "bin", "env_ELAN_HOME"))
    if home_dir is not None:
        bin_dirs.append((home_dir / ".local" / "bin", "home_local_bin"))
        bin_dirs.append((home_dir / ".local" / "opt" / "elan" / "bin", "home_local_opt_elan"))
        bin_dirs.append((home_dir / ".elan" / "bin", "home_elan"))
    if lachesis_root is not None:
        for ancestor in list(lachesis_root.parents)[:3]:
            bin_dirs.append((ancestor / ".elan" / "bin", "lachesis_sibling_elan"))
    if not (env is not None and "HOME" in env and not str(env.get("PATH") or "").strip()):
        for cand in DEFAULT_ELAN_BIN_CANDIDATES:
            bin_dirs.append((cand, "default_elan"))

    seen: set[str] = set()
    for bdir, src in bin_dirs:
        key = str(bdir)
        if key in seen:
            continue
        seen.add(key)
        lk = bdir / "lake"
        ln = bdir / "lean"
        if _is_exec(lk) and _is_exec(ln):
            elan_home = _detect_elan_home_from_bin(bdir, e.get("ELAN_HOME"), bin_path=lk)
            if not elan_home and home_dir is not None:
                for cand_eh in (home_dir / ".local" / "opt" / "elan", home_dir / ".elan"):
                    if (cand_eh / "toolchains").is_dir():
                        elan_home = str(cand_eh)
                        break
            return str(lk), str(ln), elan_home, src

    return None, None, None, None


def discover_lachesis_toolchain(
    *,
    lachesis_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    extra_root_candidates: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Discover a pre-built Lachesis Lean 4 root (`.olean` cache) and `lake`/`lean` toolchain.

    Read-only: never modifies any Lachesis or elan directory.
    """
    e = os.environ if env is None else env
    home_dir = _resolve_home_dir(env)
    resolved_root: Path | None = None
    root_source: str | None = None

    if lachesis_root is not None:
        resolved_root = _normalize_lachesis_root_candidate(Path(lachesis_root))
        root_source = "cli_flag" if resolved_root else None
    elif e.get("CUDA_XRAY_LACHESIS_ROOT"):
        resolved_root = _normalize_lachesis_root_candidate(Path(e["CUDA_XRAY_LACHESIS_ROOT"]))
        root_source = "env_CUDA_XRAY_LACHESIS_ROOT" if resolved_root else None
    else:
        portable_roots: list[Path] = []
        if home_dir is not None:
            portable_roots.extend([
                home_dir / ".local" / "opt" / "lachesis",
                home_dir / ".local" / "share" / "cuda-xray" / "lachesis-sm120",
            ])
        legacy_roots = (
            []
            if (env is not None and "HOME" in env and not str(env.get("PATH") or "").strip())
            else list(DEFAULT_LACHESIS_ROOT_CANDIDATES)
        )
        for cand in list(extra_root_candidates) + portable_roots + legacy_roots:
            found = _normalize_lachesis_root_candidate(Path(cand))
            if found is not None:
                resolved_root = found
                root_source = "default_search"
                break

    olean_dir: Path | None = None
    cached_modules: list[str] = []
    olean_ready = False
    if resolved_root is not None:
        olean_dir, cached_modules = _list_cached_olean_modules(resolved_root)
        mod_set = set(cached_modules)
        olean_ready = bool(
            "Lachesis" in mod_set
            or ("Model.Syntax" in mod_set and "Front.Prog" in mod_set)
        )

    lake_bin, lean_bin, elan_home, tool_source = _discover_lake_and_lean(resolved_root, env=e)

    reasons: list[str] = []
    if resolved_root is None:
        reasons.append("Lachesis Lean project root (lakefile.toml) not found")
    elif not olean_ready:
        reasons.append(f"Pre-built Lachesis .olean cache missing under {olean_dir}")
    if not lake_bin or not lean_bin:
        reasons.append("Lean 4 toolchain (`lake` / `lean`) not found on PATH or portable elan directories")

    ok = bool(resolved_root is not None and olean_ready and lake_bin and lean_bin)
    install_remediation = (
        "Install Lean 4 (`elan`) into ~/.local/opt/elan and build Lachesis into ~/.local/opt/lachesis "
        "via `CUDA_VISIBLE_DEVICES=\"\" ./scripts/install_lachesis_arm64.sh ~/.local/opt/lachesis` "
        "(or `cuda-xray verify-sync --install-hint`)."
    )
    return {
        "ok": ok,
        "code": "OK" if ok else "LEAN_TOOLCHAIN_NOT_FOUND",
        "warning_code": None if ok else "LEAN_TOOLCHAIN_MISSING",
        "lachesis_root": str(resolved_root) if resolved_root is not None else None,
        "lachesis_root_source": root_source,
        "olean_cache_dir": str(olean_dir) if olean_dir is not None else None,
        "olean_cache_ready": olean_ready,
        "cached_module_count": len(cached_modules),
        "cached_modules": cached_modules,
        "lake_bin": lake_bin,
        "lean_bin": lean_bin,
        "elan_home": elan_home,
        "toolchain_source": tool_source,
        "install_remediation": None if ok else install_remediation,
        "error": "; ".join(reasons) if reasons else None,
    }


def _lean_cpu_env(
    toolchain: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build CPU-only subprocess environment with `CUDA_VISIBLE_DEVICES=""` and elan PATH."""
    merged = _cpu_only_env(env)
    elan_home = toolchain.get("elan_home")
    if elan_home:
        merged["ELAN_HOME"] = str(elan_home)
    lake_bin = toolchain.get("lake_bin")
    if lake_bin:
        bdir = str(Path(str(lake_bin)).parent)
        cur_path = merged.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        if bdir not in parts:
            merged["PATH"] = f"{bdir}{os.pathsep}{cur_path}" if cur_path else bdir
    return merged


def resolve_agent_tier(
    *,
    agent_tier: str = "auto",
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve whether the invoking agent is frontier-tier capable for Lean 4 proofs.

    Unknown, small, or flash models default conservatively to `standard` (`ok: False`)
    so weak agents never auto-enter Lean 4 theorem proving.
    """
    tier_arg = (agent_tier or "auto").strip().lower()
    if tier_arg not in ALLOWED_AGENT_TIERS:
        raise ValueError(f"Unsupported --agent-tier {agent_tier!r}; expected one of {ALLOWED_AGENT_TIERS}.")

    if tier_arg != "auto":
        ok = tier_arg == "frontier"
        return {
            "ok": ok,
            "tier": tier_arg,
            "source": "cli_flag",
            "model": None,
            "reason": (
                "Explicit --agent-tier frontier granted."
                if ok
                else f"Explicit --agent-tier {tier_arg} does not qualify for auto Lean 4 proving."
            ),
        }

    e = os.environ if env is None else env
    env_tier = (e.get("CUDA_XRAY_AGENT_TIER") or "").strip().lower()
    if env_tier in ("frontier", "standard", "unknown"):
        ok = env_tier == "frontier"
        return {
            "ok": ok,
            "tier": env_tier,
            "source": "env_CUDA_XRAY_AGENT_TIER",
            "model": None,
            "reason": (
                "CUDA_XRAY_AGENT_TIER=frontier."
                if ok
                else f"CUDA_XRAY_AGENT_TIER={env_tier} skipped to avoid weak-agent Lean stalls."
            ),
        }

    for var in _MODEL_ENV_VARS:
        raw_model = (e.get(var) or "").strip()
        if not raw_model:
            continue
        if _RE_SMALL_MODEL.search(raw_model):
            return {
                "ok": False,
                "tier": "standard",
                "source": f"env_{var}",
                "model": raw_model,
                "reason": (
                    f"Model {raw_model!r} from {var} classified as standard/fast tier; "
                    "skipping Lean 4 graduation proof."
                ),
            }
        if _RE_FRONTIER_MODEL.search(raw_model):
            return {
                "ok": True,
                "tier": "frontier",
                "source": f"env_{var}",
                "model": raw_model,
                "reason": f"Model {raw_model!r} from {var} recognized as frontier tier.",
            }
        return {
            "ok": False,
            "tier": "standard",
            "source": f"env_{var}",
            "model": raw_model,
            "reason": (
                f"Unrecognized model {raw_model!r} from {var} defaults conservatively to standard tier."
            ),
        }

    return {
        "ok": False,
        "tier": "standard",
        "source": "default_unidentified",
        "model": None,
        "reason": (
            "No frontier agent tier or model detected (set --agent-tier frontier, "
            "CUDA_XRAY_AGENT_TIER=frontier, or ORCA_AGENT_MODEL); defaulting to standard."
        ),
    }


def _strip_ptx_comments(ptx_text: str) -> str:
    """Strip PTX `//` and `/* ... */` comments so regexes never match comment prose."""
    out: list[str] = []
    in_block = False
    for line in ptx_text.splitlines():
        code, in_block = _strip_comments_for_scan(line, in_block)
        out.append(code)
    return "\n".join(out)


def classify_kernel_for_lean_proof(
    sliced_ptx: str | None = None,
    *,
    source_text: str | None = None,
    sass_inst: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify whether a kernel belongs to one of the 3 high-payoff Lean 4 proof classes.

    Classes:
      1. `complex_sync_oob`: multi-CTA split-KV (`atom.global` + `membar.gl`/GPU fence),
         Blackwell TMA + `mbarrier` persistent rings (`cp.async.bulk` + `mbarrier`),
         or multi-stage `cp.async` pipelines.
      2. `fused_fp_bound`: online softmax / FlashAttention (`ex2.approx` + reduction),
         split-KV LSE merge, or fused RMSNorm/RoPE (`rsqrt.approx` + reduction).
      3. `discrete_exact`: top-k routing / argmax / ballot / bit-unpacking / discrete index
         mapping (`vote.ballot`, `redux.sync.max/min`, butterfly argmax `shfl`+`selp`+`setp`,
         or structured bitfield unpacking `bfe`/`bfi`/`prmt`/`lop3`/`popc`/`clz`/`brev`/`fns`).

    Pure elementwise ALU / register-tiling edits return `high_payoff: False`.
    """
    if sliced_ptx and sliced_ptx.strip():
        code = _strip_ptx_comments(sliced_ptx)
        matched_classes: list[str] = []
        evidence: dict[str, list[str]] = {}

        # 1. complex_sync_oob
        sync_ev: list[str] = []
        n_atom_gl = len(_RE_PTX_ATOM_GLOBAL.findall(code))
        n_membar_gl = len(_RE_PTX_MEMBAR_GL.findall(code))
        n_atom_ord = len(_RE_PTX_ATOM_ORDERED_GL.findall(code))
        if n_atom_gl > 0 and (n_membar_gl > 0 or n_atom_ord > 0):
            sync_ev.append(
                f"multi-CTA split-KV sync ({n_atom_gl} atom/red.global, {n_membar_gl} membar.gl/fence.gpu)"
            )
        n_tma = len(_RE_PTX_TMA.findall(code))
        n_mbar = len(_RE_PTX_MBARRIER.findall(code))
        if n_tma > 0 and n_mbar > 0:
            sync_ev.append(f"TMA + mbarrier ring ({n_tma} cp.async.bulk, {n_mbar} mbarrier.*)")
        elif n_mbar >= 2 and "mbarrier.init" in code and "mbarrier.try_wait" in code:
            sync_ev.append(f"mbarrier phase ring ({n_mbar} mbarrier.*)")
        n_cp = len(_RE_PTX_CP_ASYNC.findall(code))
        n_cp_ctrl = len(_RE_PTX_CP_ASYNC_CTRL.findall(code))
        if n_cp > 0 and (n_cp_ctrl > 0 or n_cp >= 2):
            sync_ev.append(f"multi-stage cp.async pipeline ({n_cp} cp.async, {n_cp_ctrl} commit/wait)")
        if sync_ev:
            matched_classes.append("complex_sync_oob")
            evidence["complex_sync_oob"] = sync_ev

        # 2. fused_fp_bound
        fp_ev: list[str] = []
        n_ex2 = len(_RE_PTX_EX2_LG2.findall(code))
        n_rsqrt = len(_RE_PTX_RSQRT.findall(code))
        n_sincos = len(_RE_PTX_SIN_COS.findall(code))
        n_red = len(_RE_PTX_WARP_CTA_RED.findall(code))
        n_maxf = len(_RE_PTX_MAX_F32.findall(code))
        if n_ex2 > 0 and (n_red > 0 or n_maxf > 0):
            fp_ev.append(
                f"online softmax / LSE merge ({n_ex2} ex2/lg2.approx, {n_red} warp/CTA sync, {n_maxf} max.f32)"
            )
        if n_rsqrt > 0 and (n_red > 0 or n_sincos > 0):
            fp_ev.append(
                f"fused RMSNorm/RoPE ({n_rsqrt} rsqrt/sqrt.approx, {n_red} warp/CTA sync, {n_sincos} sin/cos.approx)"
            )
        if fp_ev:
            matched_classes.append("fused_fp_bound")
            evidence["fused_fp_bound"] = fp_ev

        # 3. discrete_exact
        # Require real discrete winner/routing or pack/unpack invariants — never flag pure
        # shuffle/permutation/rotation kernels (e.g. Hadamard/t6 rotation) or MMA/dequant loops.
        disc_ev: list[str] = []
        discrete_subtype: str | None = None
        has_mma = bool(_RE_PTX_MMA_ANY.search(code))
        n_ballot = len(_RE_PTX_VOTE_BALLOT.findall(code))
        n_redux_ext = len(_RE_PTX_REDUX_EXTREMA.findall(code))
        n_shfl = len(_RE_PTX_SHFL_SYNC.findall(code))
        n_selp = len(_RE_PTX_SELP.findall(code))
        n_setp_ord = len(_RE_PTX_SETP_ORD.findall(code))
        ord_preds = set(_RE_PTX_SETP_ORD_DST.findall(code))
        selp_preds = set(_RE_PTX_SELP_PRED.findall(code))
        linked_ord_selp = len(ord_preds & selp_preds)
        n_bfe = len(_RE_PTX_BFE.findall(code))
        n_bfi = len(_RE_PTX_BFI.findall(code))
        bit_scan_ops = _RE_PTX_BIT_SCAN.findall(code)
        bit_ops = _RE_PTX_BIT_UNPACK.findall(code)
        n_shift_mask = len(_RE_PTX_SHIFT_MASK.findall(code))
        if n_ballot > 0:
            disc_ev.append(f"warp ballot / predicate compaction ({n_ballot} vote.ballot)")
            discrete_subtype = discrete_subtype or "argmax_screen"
        if n_redux_ext > 0:
            disc_ev.append(f"top-k / warp extrema routing ({n_redux_ext} redux.sync.max/min)")
            discrete_subtype = "argmax_screen"
        elif (
            not has_mma
            and n_shfl >= 2
            and n_selp >= 2
            and n_setp_ord >= 2
            and linked_ord_selp >= 2
            and n_ex2 == 0
            and n_rsqrt == 0
        ):
            disc_ev.append(
                f"warp argmax / top-k winner selection ({n_shfl} shfl.sync, {n_selp} selp, "
                f"{n_setp_ord} ordered setp, {linked_ord_selp} linked setp->selp preds)"
            )
            discrete_subtype = "argmax_screen"
        distinct_bit_families = {op.split(".", 1)[0] for op in bit_ops}
        has_pack_pair = n_bfe > 0 and n_bfi > 0
        has_discrete_scan = len(bit_scan_ops) >= 2 or (len(bit_scan_ops) >= 1 and (n_bfe > 0 or n_bfi > 0 or n_shift_mask >= 2))
        if not has_mma and (has_pack_pair or has_discrete_scan):
            disc_ev.append(
                f"bit-pack / discrete index mapping ({len(bit_ops)} ops: {', '.join(sorted(distinct_bit_families))})"
            )
            if discrete_subtype is None:
                discrete_subtype = "bit_pack"
        if disc_ev:
            matched_classes.append("discrete_exact")
            evidence["discrete_exact"] = disc_ev

        primary = matched_classes[0] if matched_classes else None
        return {
            "high_payoff": bool(matched_classes),
            "inspection_source": "ptx",
            "primary_class": primary,
            "matched_classes": matched_classes,
            "recommended_kind": _CLASS_TO_KIND.get(primary) if primary else None,
            "discrete_subtype": discrete_subtype,
            "evidence": evidence,
            "reason": (
                f"High-payoff kernel class detected: {', '.join(matched_classes)}."
                if matched_classes
                else "Pure elementwise ALU / shuffle-permutation / tensor-dequant kernel; low payoff for Lean 4 theorem proving."
            ),
        }

    # Source fallback when PTX is unavailable
    if source_text and source_text.strip():
        matched_classes = []
        evidence = {}
        if _RE_SRC_TMA.search(source_text):
            matched_classes.append("complex_sync_oob")
            evidence.setdefault("complex_sync_oob", []).append("TMA / mbarrier source pattern")
        elif _RE_SRC_CP_ASYNC.search(source_text):
            matched_classes.append("complex_sync_oob")
            evidence.setdefault("complex_sync_oob", []).append("multi-stage cp.async source pattern")
        elif _RE_SRC_SPLITKV.search(source_text) and _RE_SRC_THREADFENCE.search(source_text):
            matched_classes.append("complex_sync_oob")
            evidence.setdefault("complex_sync_oob", []).append("cross-CTA atomic + threadfence source pattern")

        if (_RE_SRC_EX2.search(source_text) or _RE_SRC_RSQRT.search(source_text)) and _RE_SRC_RED.search(source_text):
            matched_classes.append("fused_fp_bound")
            evidence["fused_fp_bound"] = ["fused approximate exp2/rsqrt + warp/CTA reduction in source"]

        if _RE_SRC_BALLOT.search(source_text):
            matched_classes.append("discrete_exact")
            evidence["discrete_exact"] = ["ballot / bit-unpacking / warp extrema intrinsic in source"]

        primary = matched_classes[0] if matched_classes else None
        return {
            "high_payoff": bool(matched_classes),
            "inspection_source": "source",
            "primary_class": primary,
            "matched_classes": matched_classes,
            "recommended_kind": _CLASS_TO_KIND.get(primary) if primary else None,
            "evidence": evidence,
            "reason": (
                f"High-payoff kernel class detected from source: {', '.join(matched_classes)}."
                if matched_classes
                else "Pure elementwise ALU / register-tiling source; low payoff for Lean 4 theorem proving."
            ),
        }

    # Minimal SASS fallback when neither PTX nor source exists
    if sass_inst and sass_inst.get("source") not in (None, "none"):
        matched_classes = []
        evidence = {}
        tma_cnt = int(sass_inst.get("tma_count") or 0) + int(sass_inst.get("tma_control_count") or 0)
        cp_cnt = int(sass_inst.get("async_copy_count") or 0)
        atom_cnt = int(sass_inst.get("atomic_count") or 0)
        membar_cnt = int(sass_inst.get("membar_count") or 0)
        if tma_cnt > 0:
            matched_classes.append("complex_sync_oob")
            evidence.setdefault("complex_sync_oob", []).append(f"SASS TMA ops ({tma_cnt})")
        elif cp_cnt >= 2:
            matched_classes.append("complex_sync_oob")
            evidence.setdefault("complex_sync_oob", []).append(f"SASS async copies ({cp_cnt})")
        elif atom_cnt > 0 and membar_cnt > 0:
            matched_classes.append("complex_sync_oob")
            evidence.setdefault("complex_sync_oob", []).append(
                f"SASS atomics ({atom_cnt}) + membar ({membar_cnt})"
            )
        primary = matched_classes[0] if matched_classes else None
        return {
            "high_payoff": bool(matched_classes),
            "inspection_source": "sass",
            "primary_class": primary,
            "matched_classes": matched_classes,
            "recommended_kind": _CLASS_TO_KIND.get(primary) if primary else None,
            "evidence": evidence,
            "reason": (
                f"High-payoff kernel class detected from SASS: {', '.join(matched_classes)}."
                if matched_classes
                else "No high-payoff sync/FP/discrete pattern detected in SASS."
            ),
        }

    return {
        "high_payoff": False,
        "inspection_source": "none",
        "primary_class": None,
        "matched_classes": [],
        "recommended_kind": None,
        "evidence": {},
        "reason": "PTX/source/SASS unavailable; cannot classify kernel for Lean 4 graduation proof.",
    }


def assess_lean_proof_pre_gpu_gate(
    sliced_ptx: str | None,
    *,
    kernel_name: str,
    arch: str,
    input_path: str,
    input_kind: str = "cu",
    source_text: str | None = None,
    lachesis_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assess pre-GPU Lean 4 proof eligibility for `check` and stateful coach.

    - Triggers pre-GPU `lean-proof` scaffolding/checking on provable sync/OOB/indexing/exactness
      kernels (`complex_sync_oob`, `discrete_exact`).
    - Auto-skips cleanly with circuit-breaker code `LEAN_AUTO_SKIPPED_UNPROVABLE_FP` on
      unprovable floating-point approximation kernels (`fused_fp_bound`, MMA/approx FP ops)
      so the optimization loop never stalls.
    - Emits loud `LEAN_TOOLCHAIN_MISSING` metadata whenever `lean`/`lake`/Lachesis cache is absent.
    """
    cls = classify_kernel_for_lean_proof(sliced_ptx, source_text=source_text)
    matched = list(cls.get("matched_classes") or [])
    provable = [c for c in matched if c in ("complex_sync_oob", "discrete_exact")]

    # Detect unprovable floating-point approximation kernels (circuit breaker)
    code_scan = _strip_ptx_comments(sliced_ptx) if sliced_ptx else ""
    has_unprovable_fp_ops = bool(
        "fused_fp_bound" in matched
        or (
            code_scan
            and (
                _RE_PTX_EX2_LG2.search(code_scan)
                or _RE_PTX_RSQRT.search(code_scan)
                or _RE_PTX_SIN_COS.search(code_scan)
                or _RE_PTX_MMA_ANY.search(code_scan)
            )
        )
    )

    tc = discover_lachesis_toolchain(lachesis_root=lachesis_root, env=env)
    flag_in = f"--ptx {input_path}" if input_kind == "ptx" else f"--cu {input_path} --arch {arch}"

    if provable:
        primary = provable[0]
        kind = _CLASS_TO_KIND.get(primary, "sync_safety")
        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", kernel_name or "kernel").strip("_") or "kernel"
        out_lean = f"proofs/{safe_name}_{kind}.lean"
        rec_cmds = [
            f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate {flag_in} --entry {kernel_name} --graduation --json',
            f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof scaffold {flag_in} --entry {kernel_name} --kind {kind} --out {out_lean}',
            f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof check --lean {out_lean} --state {out_lean}.state.json --json',
        ]
        return {
            "eligible": True,
            "status": "ELIGIBLE_PRE_GPU",
            "auto_skipped": False,
            "kernel_class": primary,
            "matched_classes": provable,
            "recommended_kind": kind,
            "toolchain_ready": bool(tc.get("ok")),
            "toolchain_code": tc.get("code"),
            "warning_code": None if tc.get("ok") else "LEAN_TOOLCHAIN_MISSING",
            "install_remediation": tc.get("install_remediation"),
            "recommended_commands": rec_cmds,
            "reason": (
                f"Provable {primary} kernel detected ({'; '.join((cls.get('evidence') or {}).get(primary) or [])}); "
                "run `cuda-xray lean-proof` pre-GPU gate before batched GPU runs."
            ),
        }

    if has_unprovable_fp_ops:
        return {
            "eligible": False,
            "status": "LEAN_AUTO_SKIPPED_UNPROVABLE_FP",
            "auto_skipped": True,
            "kernel_class": "fused_fp_bound" if "fused_fp_bound" in matched else "fp_approx",
            "matched_classes": matched,
            "recommended_kind": None,
            "toolchain_ready": bool(tc.get("ok")),
            "toolchain_code": tc.get("code"),
            "warning_code": None,
            "install_remediation": None,
            "recommended_commands": [],
            "reason": (
                "LEAN_AUTO_SKIPPED_UNPROVABLE_FP: floating-point approximation / MMA kernel "
                "auto-skipped by circuit breaker; verify with `diff-test --parity-mode kl_tol` instead."
            ),
        }

    return {
        "eligible": False,
        "status": "SKIP_LOW_PAYOFF_KERNEL",
        "auto_skipped": False,
        "kernel_class": None,
        "matched_classes": [],
        "recommended_kind": None,
        "toolchain_ready": bool(tc.get("ok")),
        "toolchain_code": tc.get("code"),
        "warning_code": None,
        "install_remediation": None,
        "recommended_commands": [],
        "reason": str(cls.get("reason") or "Pure elementwise ALU kernel; Lean 4 pre-GPU proof not required."),
    }


def assess_lean_proof_analyze_hint(
    sliced_ptx: str | None,
    *,
    kernel_name: str,
    arch: str,
    input_path: str,
    input_kind: str,
    ptx_file: str | None = None,
    source_text: str | None = None,
    sass_inst: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the lightweight additive `lean_proof_eligible` hint emitted by `cuda-xray analyze`."""
    cls = classify_kernel_for_lean_proof(
        sliced_ptx,
        source_text=source_text,
        sass_inst=sass_inst,
    )
    high_payoff = bool(cls["high_payoff"])
    if input_kind == "ptx" or ptx_file:
        target = ptx_file if ptx_file else input_path
        gate_cmd = (
            f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate '
            f"--ptx {target} --entry {kernel_name} --graduation"
        )
    elif input_kind == "cu":
        gate_cmd = (
            f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate '
            f"--cu {input_path} --arch {arch} --entry {kernel_name} --graduation"
        )
    else:
        gate_cmd = (
            f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof gate '
            f"--ptx <kernel.ptx> --entry {kernel_name} --graduation"
        )

    return {
        "high_payoff_kernel": high_payoff,
        "graduation_only": True,
        "inspection_source": cls["inspection_source"],
        "primary_class": cls["primary_class"],
        "matched_classes": list(cls["matched_classes"]),
        "recommended_kind": cls["recommended_kind"],
        "evidence": cls["evidence"],
        "reason": cls["reason"],
        "gate_command": gate_cmd if high_payoff else None,
    }


def _load_sliced_ptx(
    *,
    ptx_path: str | Path | None,
    cu_path: str | Path | None,
    arch: str | None,
    entry: str | None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load and slice a single `.entry` from `--ptx` or CPU-compiled `--cu`."""
    if bool(ptx_path) == bool(cu_path):
        return {
            "ok": False,
            "code": "INVALID_INPUT",
            "error": "Provide exactly one of --ptx <file.ptx> or --cu <file.cu>.",
            "exit_code": 1,
        }

    compile_meta: dict[str, Any] | None = None
    if cu_path is not None:
        src_cu = Path(cu_path)
        if not src_cu.is_file():
            return {
                "ok": False,
                "code": "FILE_NOT_FOUND",
                "error": f"CUDA source file not found: {src_cu}",
                "exit_code": 1,
            }
        target_arch = arch or "sm_120a"
        with tempfile.TemporaryDirectory(prefix="cuda_xray_lean_cu_") as tmpdir:
            out_ptx = Path(tmpdir) / f"{src_cu.stem}.{target_arch}.ptx"
            comp = _compile_cu_to_ptx(
                src_cu,
                target_arch,
                out_ptx,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                timeout_s=60.0,
                env=env,
            )
            if not comp["ok"]:
                return {
                    "ok": False,
                    "code": comp["code"],
                    "error": comp["error"],
                    "exit_code": 1,
                }
            raw_ptx = out_ptx.read_text(encoding="utf-8", errors="replace")
            compile_meta = comp
        input_label = str(src_cu)
        input_kind = "cu"
    else:
        src_ptx = Path(ptx_path)  # type: ignore[arg-type]
        if not src_ptx.is_file():
            return {
                "ok": False,
                "code": "FILE_NOT_FOUND",
                "error": f"PTX file not found: {src_ptx}",
                "exit_code": 1,
            }
        raw_ptx = src_ptx.read_text(encoding="utf-8", errors="replace")
        input_label = str(src_ptx)
        input_kind = "ptx"

    sliced = slice_ptx_entry(raw_ptx, entry=entry)
    if not sliced["ok"]:
        return {
            "ok": False,
            "code": sliced["code"],
            "error": sliced["error"],
            "available_entries": sliced.get("available_entries") or sliced.get("matches") or [],
            "exit_code": 1,
        }

    ptx_text = str(sliced["ptx"])
    return {
        "ok": True,
        "input": input_label,
        "input_kind": input_kind,
        "arch": arch,
        "entry": str(sliced["entry"]),
        "total_entries": int(sliced["total_entries"]),
        "included_funcs": list(sliced["included_funcs"]),
        "ptx": ptx_text,
        "ptx_sha256": hashlib.sha256(ptx_text.encode("utf-8")).hexdigest(),
        "compile": compile_meta,
    }


def _evaluate_stage_gate(
    *,
    graduation: bool,
    pick_json_path: str | Path | None,
    diff_receipt_path: str | Path | None,
) -> dict[str, Any]:
    """Check 1: Pass only on explicit `--graduation` or verified winning pick + passing diff receipt."""
    if graduation:
        return {
            "ok": True,
            "input_error": False,
            "stage": "graduation",
            "source": "cli_graduation_flag",
            "reason": "Explicit --graduation stage flag supplied.",
        }

    pick_obj: dict[str, Any] | None = None
    diff_obj: dict[str, Any] | None = None

    if pick_json_path is not None:
        pp = Path(pick_json_path)
        if not pp.is_file():
            return {
                "ok": False,
                "input_error": True,
                "code": "FILE_NOT_FOUND",
                "error": f"--pick-json file not found: {pp}",
            }
        try:
            loaded = json.loads(pp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {
                "ok": False,
                "input_error": True,
                "code": "INVALID_JSON",
                "error": f"Invalid JSON in --pick-json {pp}: {exc}",
            }
        if not isinstance(loaded, dict):
            return {
                "ok": False,
                "input_error": True,
                "code": "INVALID_JSON",
                "error": f"--pick-json must be a JSON object: {pp}",
            }
        pick_obj = loaded

    if diff_receipt_path is not None:
        dp = Path(diff_receipt_path)
        if not dp.is_file():
            return {
                "ok": False,
                "input_error": True,
                "code": "FILE_NOT_FOUND",
                "error": f"--diff-receipt file not found: {dp}",
            }
        try:
            loaded = json.loads(dp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {
                "ok": False,
                "input_error": True,
                "code": "INVALID_JSON",
                "error": f"Invalid JSON in --diff-receipt {dp}: {exc}",
            }
        if not isinstance(loaded, dict):
            return {
                "ok": False,
                "input_error": True,
                "code": "INVALID_JSON",
                "error": f"--diff-receipt must be a JSON object: {dp}",
            }
        diff_obj = loaded

    if pick_obj is None and diff_obj is None:
        return {
            "ok": False,
            "input_error": False,
            "stage": "inner_loop",
            "source": "none",
            "reason": (
                "Inner-loop edit (neither --graduation nor verified --pick-json + --diff-receipt supplied); "
                "use verify-sync + diff-test instead of Lean 4."
            ),
        }

    issues: list[str] = []
    if pick_obj is None:
        issues.append("--pick-json missing (graduation via receipts requires both --pick-json and --diff-receipt)")
    else:
        pick_ok = pick_obj.get("ok") is True
        winner_ok = bool(
            pick_obj.get("winner_selected") is True
            or str(pick_obj.get("status") or "").upper() == "PICKED"
            or (pick_ok and bool(pick_obj.get("winner_label")))
        )
        if not (pick_ok and winner_ok):
            issues.append(
                f"--pick-json does not show a verified winning pick (ok={pick_obj.get('ok')!r}, "
                f"status={pick_obj.get('status')!r}, winner_selected={pick_obj.get('winner_selected')!r})"
            )

    if diff_obj is None:
        issues.append("--diff-receipt missing (graduation via receipts requires both --pick-json and --diff-receipt)")
    else:
        diff_ok = diff_obj.get("ok") is True
        parity_not_false = diff_obj.get("parity_passed") is not False
        bug_cat = diff_obj.get("bug_category")
        bug_clean = bug_cat in (None, "NONE")
        if not (diff_ok and parity_not_false and bug_clean):
            issues.append(
                f"--diff-receipt is not clean/ok (ok={diff_obj.get('ok')!r}, "
                f"parity_passed={diff_obj.get('parity_passed')!r}, bug_category={bug_cat!r})"
            )

    if issues:
        return {
            "ok": False,
            "input_error": False,
            "stage": "inner_loop",
            "source": "receipts_incomplete_or_failed",
            "reason": "; ".join(issues),
        }

    return {
        "ok": True,
        "input_error": False,
        "stage": "graduation",
        "source": "pick_json_and_diff_receipt",
        "winner_label": pick_obj.get("winner_label") if pick_obj else None,
        "reason": "Verified winning pick (--pick-json) and passing diff receipt (--diff-receipt).",
    }


def evaluate_lean_proof_gate(
    *,
    ptx_path: str | Path | None = None,
    cu_path: str | Path | None = None,
    arch: str | None = None,
    entry: str | None = None,
    pick_json: str | Path | None = None,
    diff_receipt: str | Path | None = None,
    graduation: bool = False,
    agent_tier: str = "auto",
    lachesis_root: str | Path | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_wall_seconds: float = DEFAULT_MAX_WALL_SECONDS,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run the 4-check automatic eligibility gate for Lean 4 graduation proofs.

    Exit code convention:
      - `0`: gate ran cleanly (reports `eligible: true` or clean skip `eligible: false` with `reason_code`)
      - `1`: usage error, missing/invalid file, ambiguous/missing `--entry`, or compile error
    """
    if max_attempts < 1 or max_wall_seconds <= 0:
        return {
            "schema": LEAN_PROOF_GATE_SCHEMA,
            "ok": False,
            "eligible": False,
            "code": "INVALID_INPUT",
            "reason_code": "INVALID_INPUT",
            "error": "--max-attempts must be >= 1 and --max-wall-seconds must be > 0.",
            "exit_code": 1,
        }

    try:
        tier_info = resolve_agent_tier(agent_tier=agent_tier, env=env)
    except ValueError as exc:
        return {
            "schema": LEAN_PROOF_GATE_SCHEMA,
            "ok": False,
            "eligible": False,
            "code": "INVALID_INPUT",
            "reason_code": "INVALID_INPUT",
            "error": str(exc),
            "exit_code": 1,
        }

    stage_info = _evaluate_stage_gate(
        graduation=graduation,
        pick_json_path=pick_json,
        diff_receipt_path=diff_receipt,
    )
    if stage_info.get("input_error"):
        return {
            "schema": LEAN_PROOF_GATE_SCHEMA,
            "ok": False,
            "eligible": False,
            "code": stage_info["code"],
            "reason_code": stage_info["code"],
            "error": stage_info["error"],
            "exit_code": 1,
        }

    ptx_loaded = _load_sliced_ptx(
        ptx_path=ptx_path,
        cu_path=cu_path,
        arch=arch,
        entry=entry,
        include_dirs=include_dirs,
        defines=defines,
        nvcc_flags=nvcc_flags,
        env=env,
    )
    if not ptx_loaded["ok"]:
        err_res: dict[str, Any] = {
            "schema": LEAN_PROOF_GATE_SCHEMA,
            "ok": False,
            "eligible": False,
            "code": ptx_loaded["code"],
            "reason_code": ptx_loaded["code"],
            "error": ptx_loaded["error"],
            "exit_code": 1,
        }
        if ptx_loaded.get("available_entries"):
            err_res["available_entries"] = ptx_loaded["available_entries"]
        return err_res

    kernel_cls = classify_kernel_for_lean_proof(ptx_loaded["ptx"])
    toolchain = discover_lachesis_toolchain(lachesis_root=lachesis_root, env=env)

    stage_ok = bool(stage_info["ok"])
    kernel_class_ok = bool(kernel_cls["high_payoff"])
    agent_tier_ok = bool(tier_info["ok"])
    toolchain_ok = bool(toolchain["ok"])

    failed_checks: list[str] = []
    if not stage_ok:
        failed_checks.append("SKIP_INNER_LOOP")
    if not kernel_class_ok:
        failed_checks.append("SKIP_LOW_PAYOFF_KERNEL")
    if not agent_tier_ok:
        failed_checks.append("SKIP_MODEL_TIER")
    if not toolchain_ok:
        failed_checks.append("LEAN_TOOLCHAIN_NOT_FOUND")

    eligible = not failed_checks
    reason_code = "ELIGIBLE" if eligible else failed_checks[0]

    budget = {
        "max_attempts": int(max_attempts),
        "max_wall_seconds": int(max_wall_seconds) if float(max_wall_seconds).is_integer() else float(max_wall_seconds),
        "require_zero_sorry": True,
        "forbid_escape_hatches": ["sorry", "admit", "axiom", "unsafe", "implemented_by"],
        "fallback": FALLBACK_RECOMMENDATION,
    }

    recommended_commands: list[str] = []
    if eligible:
        kind = kernel_cls["recommended_kind"] or "auto"
        in_flag = (
            f"--ptx {ptx_loaded['input']}"
            if ptx_loaded["input_kind"] == "ptx"
            else f"--cu {ptx_loaded['input']} --arch {ptx_loaded['arch'] or 'sm_120a'}"
        )
        root_flag = f" --lachesis-root {toolchain['lachesis_root']}" if toolchain.get("lachesis_root") else ""
        recommended_commands = [
            (
                f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof scaffold {in_flag} '
                f"--entry {ptx_loaded['entry']} --kind {kind} --out {ptx_loaded['entry']}_proof.lean{root_flag}"
            ),
            (
                f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof check '
                f"--lean {ptx_loaded['entry']}_proof.lean --state {ptx_loaded['entry']}_proof.lean.state.json"
                f"{root_flag} --out lean_proof_receipt.json"
            ),
        ]

    return {
        "schema": LEAN_PROOF_GATE_SCHEMA,
        "ok": True,
        "eligible": eligible,
        "reason_code": reason_code,
        "failed_checks": failed_checks,
        "input": ptx_loaded["input"],
        "entry": ptx_loaded["entry"],
        "ptx_sha256": ptx_loaded["ptx_sha256"],
        "stage_ok": stage_ok,
        "kernel_class_ok": kernel_class_ok,
        "agent_tier_ok": agent_tier_ok,
        "toolchain_ok": toolchain_ok,
        "checks": {
            "stage": {
                "ok": stage_ok,
                "stage": stage_info.get("stage"),
                "source": stage_info.get("source"),
                "reason": stage_info.get("reason"),
            },
            "kernel_class": {
                "ok": kernel_class_ok,
                "primary_class": kernel_cls["primary_class"],
                "matched_classes": kernel_cls["matched_classes"],
                "recommended_kind": kernel_cls["recommended_kind"],
                "evidence": kernel_cls["evidence"],
                "reason": kernel_cls["reason"],
            },
            "agent_tier": {
                "ok": agent_tier_ok,
                "tier": tier_info["tier"],
                "source": tier_info["source"],
                "model": tier_info["model"],
                "reason": tier_info["reason"],
            },
            "toolchain": {
                "ok": toolchain_ok,
                "code": toolchain["code"],
                "lachesis_root": toolchain["lachesis_root"],
                "olean_cache_ready": toolchain["olean_cache_ready"],
                "cached_module_count": toolchain["cached_module_count"],
                "lake_bin": toolchain["lake_bin"],
                "lean_bin": toolchain["lean_bin"],
                "error": toolchain["error"],
            },
        },
        "budget": budget,
        "proof_linkage": PROOF_LINKAGE_ABSTRACT,
        "proof_linkage_note": ABSTRACT_LINKAGE_NOTE,
        "recommended_commands": recommended_commands,
        "fallback_recommendation": None if eligible else FALLBACK_RECOMMENDATION,
        "runtime_verified": False,
        "exit_code": 0,
    }


def _sanitize_lean_ident(name: str) -> str:
    """Convert an arbitrary PTX symbol (possibly C++-mangled) into a valid Lean 4 identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"k_{cleaned}"
    return cleaned[:64]


def _escape_lean_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _select_verified_imports(kind: str, cached_modules: Sequence[str]) -> list[str]:
    preferred = list(_KIND_PREFERRED_IMPORTS.get(kind, _KIND_PREFERRED_IMPORTS["oob_safety"]))
    if not cached_modules:
        return preferred
    avail = set(cached_modules)
    selected = [m for m in preferred if m in avail]
    if not selected:
        for fallback in ("Lachesis", "Model.Syntax", "Front.Prog"):
            if fallback in avail:
                selected.append(fallback)
    return selected or preferred


def _render_lean_skeleton(
    *,
    entry: str,
    input_path: str,
    ptx_sha256: str,
    kind: str,
    primary_class: str | None,
    discrete_subtype: str | None = None,
    imports: Sequence[str],
    max_attempts: int,
    max_wall_seconds: float,
) -> str:
    ident = _sanitize_lean_ident(entry)
    ns = f"CudaXray.Graduation.{ident}"
    import_lines = "\n".join(f"import {mod}" for mod in imports)
    open_clause = (
        "open Lachesis Lachesis.Front Lachesis.Float"
        if kind == "fp_bound"
        else "open Lachesis Lachesis.Front"
    )

    if kind == "oob_safety":
        theorem_block = (
            "/-- Tiled/strided memory address-bounds safety obligation for the graduating kernel.\n"
            "Establishes that any in-tile access `(row, col)` stays within the backing allocation\n"
            "without wraparound. Replace `sorry` with a complete zero-escape-hatch proof. -/\n"
            f"theorem {ident}_oob_safety\n"
            "    (row rows col stride elemBytes allocBytes : Nat)\n"
            "    (h_row : row < rows)\n"
            "    (h_col : col + elemBytes ≤ stride)\n"
            "    (h_alloc : rows * stride ≤ allocBytes) :\n"
            "    row * stride + col + elemBytes ≤ allocBytes := by\n"
            "  sorry\n"
        )
    elif kind == "sync_safety":
        theorem_block = (
            "/-- Multi-stage ring-buffer / producer-consumer synchronization safety obligation.\n"
            "Models a `stages`-deep async ring (`cp.async` / TMA + `mbarrier`): waiting until at most\n"
            "`waitGroup < stages` stages remain in flight guarantees the oldest slot is complete before\n"
            "reuse and has strictly positive drained-stage headroom. -/\n"
            "def stageSlot (step stages : Nat) : Nat := step % stages\n\n"
            f"theorem {ident}_sync_safety\n"
            "    (stages waitGroup issued : Nat)\n"
            "    (h_wait : waitGroup < stages)\n"
            "    (h_issued : stages ≤ issued) :\n"
            "    issued - stages < issued - waitGroup := by\n"
            "  sorry\n"
        )
    elif kind == "discrete_exact" and discrete_subtype == "bit_pack":
        theorem_block = (
            "/-- Bit-pack / unpack roundtrip bijection obligation for discrete index/quant packing.\n"
            "Establishes lossless packing and unpacking of bounded `bits`-wide lanes into one word.\n"
            "Replace `sorry` with a complete zero-escape-hatch proof. -/\n"
            "def pack2 (bits lo hi : Nat) : Nat := lo + hi * (2 ^ bits)\n"
            "def unpackLo (bits word : Nat) : Nat := word % (2 ^ bits)\n"
            "def unpackHi (bits word : Nat) : Nat := word / (2 ^ bits)\n\n"
            f"theorem {ident}_pack_roundtrip\n"
            "    (bits lo hi : Nat)\n"
            "    (h_lo : lo < 2 ^ bits) :\n"
            "    unpackLo bits (pack2 bits lo hi) = lo ∧ unpackHi bits (pack2 bits lo hi) = hi := by\n"
            "  sorry\n"
        )
    elif kind == "discrete_exact":
        theorem_block = (
            "/-- Argmax / shortlist screening winner invariants (membership, dominance, deterministic tie-breaking).\n"
            "Models ranked finalists `(id, score)` where strictly higher score wins and smaller `id` breaks ties.\n"
            "Note: `proof_linkage = abstract_model_only` unless linked to decoded PTX semantics. -/\n"
            "structure Candidate where\n"
            "  id : Nat\n"
            "  score : Int\n"
            "  deriving DecidableEq, Repr\n\n"
            "def dominates (a b : Candidate) : Prop :=\n"
            "  b.score < a.score ∨ (a.score = b.score ∧ a.id ≤ b.id)\n\n"
            "def pickBetter (a b : Candidate) : Candidate :=\n"
            "  if b.score < a.score ∨ (a.score = b.score ∧ a.id ≤ b.id) then a else b\n\n"
            "def selectWinner (head : Candidate) (tail : List Candidate) : Candidate :=\n"
            "  tail.foldl pickBetter head\n\n"
            f"theorem {ident}_winner_member\n"
            "    (head : Candidate) (tail : List Candidate) :\n"
            "    selectWinner head tail ∈ head :: tail := by\n"
            "  sorry\n\n"
            f"theorem {ident}_winner_dominates\n"
            "    (head : Candidate) (tail : List Candidate)\n"
            "    (c : Candidate) (hc : c ∈ head :: tail) :\n"
            "    dominates (selectWinner head tail) c := by\n"
            "  sorry\n\n"
            f"theorem {ident}_tiebreak_smaller_id\n"
            "    (a b : Candidate)\n"
            "    (h_eq : a.score = b.score)\n"
            "    (h_id : a.id ≤ b.id) :\n"
            "    pickBetter a b = a := by\n"
            "  sorry\n"
        )
    else:  # fp_bound
        theorem_block = (
            "/-- Fused floating-point error-accumulation bound obligation (online softmax / RMSNorm / RoPE).\n"
            "Establishes linear error accumulation over `n` fused reduction steps when each step\n"
            "introduces at most `eps` rounding/approximation error. -/\n"
            f"theorem {ident}_fp_bound\n"
            "    (n eps errAcc : Nat)\n"
            "    (h_step : errAcc ≤ n * eps) :\n"
            "    errAcc + eps ≤ (n + 1) * eps := by\n"
            "  sorry\n"
        )

    return (
        f"{import_lines}\n\n"
        "/-!\n"
        f"# CUDA X-Ray Lean 4 Graduation Proof Skeleton (`{kind}`)\n\n"
        f"- Kernel entry: `{entry}`\n"
        f"- Source artifact: `{input_path}`\n"
        f"- Sliced PTX SHA-256: `{ptx_sha256}`\n"
        f"- Detected kernel class: `{primary_class or 'unspecified'}`\n"
        f"- Proof linkage: `{PROOF_LINKAGE_ABSTRACT}` (PROVED applies to Lean statements only unless PTX-linked)\n"
        f"- Circuit breaker policy: max {int(max_attempts)} attempts, {int(max_wall_seconds)}s wall budget\n"
        "- Rules: zero placeholders, no axioms, no unsafe/implemented_by overrides.\n"
        "-/\n\n"
        f"namespace {ns}\n\n"
        f"{open_clause}\n\n"
        f'def kernelEntry : String := "{_escape_lean_string(entry)}"\n'
        f'def kernelSourcePath : String := "{_escape_lean_string(input_path)}"\n'
        f'def kernelPtxSha256 : String := "{ptx_sha256}"\n\n'
        f"{theorem_block}\n"
        f"end {ns}\n"
    )


def scaffold_lean_proof(
    *,
    out_path: str | Path,
    ptx_path: str | Path | None = None,
    cu_path: str | Path | None = None,
    arch: str | None = None,
    entry: str | None = None,
    kind: str = "auto",
    state_out: str | Path | None = None,
    lachesis_root: str | Path | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    max_wall_seconds: float = DEFAULT_MAX_WALL_SECONDS,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a compiling Lean 4 graduation proof skeleton and budget state file."""
    kind_norm = (kind or "auto").strip().lower()
    if kind_norm not in ALLOWED_PROOF_KINDS:
        return {
            "schema": LEAN_PROOF_SCAFFOLD_SCHEMA,
            "ok": False,
            "code": "INVALID_INPUT",
            "error": f"Unsupported --kind {kind!r}; expected one of {ALLOWED_PROOF_KINDS}.",
            "exit_code": 1,
        }
    if max_attempts < 1 or max_wall_seconds <= 0:
        return {
            "schema": LEAN_PROOF_SCAFFOLD_SCHEMA,
            "ok": False,
            "code": "INVALID_INPUT",
            "error": "--max-attempts must be >= 1 and --max-wall-seconds must be > 0.",
            "exit_code": 1,
        }

    ptx_loaded = _load_sliced_ptx(
        ptx_path=ptx_path,
        cu_path=cu_path,
        arch=arch,
        entry=entry,
        include_dirs=include_dirs,
        defines=defines,
        nvcc_flags=nvcc_flags,
        env=env,
    )
    if not ptx_loaded["ok"]:
        err_res: dict[str, Any] = {
            "schema": LEAN_PROOF_SCAFFOLD_SCHEMA,
            "ok": False,
            "code": ptx_loaded["code"],
            "error": ptx_loaded["error"],
            "exit_code": 1,
        }
        if ptx_loaded.get("available_entries"):
            err_res["available_entries"] = ptx_loaded["available_entries"]
        return err_res

    kernel_cls = classify_kernel_for_lean_proof(ptx_loaded["ptx"])
    resolved_kind = (
        (kernel_cls["recommended_kind"] or "oob_safety")
        if kind_norm == "auto"
        else kind_norm
    )

    toolchain = discover_lachesis_toolchain(lachesis_root=lachesis_root, env=env)
    imports = _select_verified_imports(resolved_kind, toolchain.get("cached_modules") or ())

    lean_file = Path(out_path).resolve()
    lean_file.parent.mkdir(parents=True, exist_ok=True)
    lean_text = _render_lean_skeleton(
        entry=ptx_loaded["entry"],
        input_path=ptx_loaded["input"],
        ptx_sha256=ptx_loaded["ptx_sha256"],
        kind=resolved_kind,
        primary_class=kernel_cls["primary_class"],
        discrete_subtype=kernel_cls.get("discrete_subtype"),
        imports=imports,
        max_attempts=max_attempts,
        max_wall_seconds=max_wall_seconds,
    )
    lean_file.write_text(lean_text, encoding="utf-8")

    state_file = (
        Path(state_out).resolve()
        if state_out is not None
        else Path(f"{lean_file}.state.json")
    )
    state_file.parent.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    state_payload: dict[str, Any] = {
        "schema": LEAN_PROOF_STATE_SCHEMA,
        "lean_file": str(lean_file),
        "entry": ptx_loaded["entry"],
        "kind": resolved_kind,
        "ptx_sha256": ptx_loaded["ptx_sha256"],
        "attempts": 0,
        "max_attempts": int(max_attempts),
        "started_at": now_ts,
        "started_at_iso": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(timespec="seconds"),
        "max_wall_seconds": float(max_wall_seconds),
        "history": [],
    }
    state_file.write_text(json.dumps(state_payload, indent=2) + "\n", encoding="utf-8")

    root_flag = f" --lachesis-root {toolchain['lachesis_root']}" if toolchain.get("lachesis_root") else ""
    next_cmd = (
        f'CUDA_VISIBLE_DEVICES="" cuda-xray lean-proof check '
        f"--lean {lean_file} --state {state_file}{root_flag} --out lean_proof_receipt.json"
    )

    return {
        "schema": LEAN_PROOF_SCAFFOLD_SCHEMA,
        "ok": True,
        "lean_file": str(lean_file),
        "state_file": str(state_file),
        "entry": ptx_loaded["entry"],
        "input": ptx_loaded["input"],
        "ptx_sha256": ptx_loaded["ptx_sha256"],
        "kind": resolved_kind,
        "primary_class": kernel_cls["primary_class"],
        "matched_classes": kernel_cls["matched_classes"],
        "discrete_subtype": kernel_cls.get("discrete_subtype"),
        "proof_linkage": PROOF_LINKAGE_ABSTRACT,
        "proof_linkage_note": ABSTRACT_LINKAGE_NOTE,
        "imports": imports,
        "toolchain_ok": toolchain["ok"],
        "lachesis_root": toolchain["lachesis_root"],
        "budget": {
            "attempts": 0,
            "max_attempts": int(max_attempts),
            "max_wall_seconds": float(max_wall_seconds),
            "require_zero_sorry": True,
            "fallback": FALLBACK_RECOMMENDATION,
        },
        "next_command": next_cmd,
        "exit_code": 0,
    }


def _strip_lean_comments_and_strings(text: str) -> str:
    """Replace Lean 4 comments (`--`, nested `/- ... -/`) and double-quoted strings with spaces.

    Preserves all newlines so line numbers remain exact for static escape-hatch diagnostics.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(" " if text[i + 1] != "\n" else " \n")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
                i += 1
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
        elif ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == '"':
            in_string = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def detect_proof_linkage(lean_text: str) -> tuple[str, str]:
    """Classify whether a Lean 4 proof links to PTX/Lachesis execution semantics or is abstract-model-only."""
    stripped = _strip_lean_comments_and_strings(lean_text)
    body_lines = [
        ln for ln in stripped.splitlines()
        if not re.match(r"^\s*(?:import|open)\b", ln)
    ]
    if _RE_PTX_LINKAGE_MARKERS.search("\n".join(body_lines)):
        return PROOF_LINKAGE_PTX, PTX_LINKAGE_NOTE
    return PROOF_LINKAGE_ABSTRACT, ABSTRACT_LINKAGE_NOTE


def scan_lean_escape_hatches(lean_text: str) -> dict[str, Any]:
    """Statically scan Lean 4 source for `sorry` and forbidden escape hatches."""
    stripped = _strip_lean_comments_and_strings(lean_text)
    raw_lines = lean_text.splitlines()
    stripped_lines = stripped.splitlines()

    escape_hatches: list[dict[str, Any]] = []
    sorry_locations: list[dict[str, Any]] = []

    for lineno, (clean_ln, orig_ln) in enumerate(zip(stripped_lines, raw_lines), start=1):
        for kind, rx in _ESCAPE_HATCH_PATTERNS:
            for _ in rx.finditer(clean_ln):
                escape_hatches.append({
                    "kind": kind,
                    "line": lineno,
                    "snippet": orig_ln.strip()[:160],
                })
        for _ in _RE_LEAN_SORRY.finditer(clean_ln):
            sorry_locations.append({
                "kind": "sorry",
                "line": lineno,
                "snippet": orig_ln.strip()[:160],
            })

    return {
        "escape_hatches": escape_hatches,
        "sorry_locations": sorry_locations,
        "sorry_count": len(sorry_locations),
        "has_forbidden_escape_hatch": bool(escape_hatches),
        "has_sorry": bool(sorry_locations),
    }


def _extract_concise_diagnostics(stdout: str, stderr: str, *, max_lines: int = 20) -> list[str]:
    combined = "\n".join(part for part in (stdout, stderr) if part)
    lines = [ln.rstrip() for ln in combined.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return lines
    return lines[:max_lines] + [f"... ({len(lines) - max_lines} more diagnostic line(s) truncated)"]


def _load_or_init_state(
    state_path: Path,
    *,
    lean_file: Path,
    max_attempts: int,
    max_wall_seconds: float,
    now_ts: float,
) -> dict[str, Any]:
    if state_path.is_file():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"State file must contain a JSON object: {state_path}")
        state = dict(data)
        state.setdefault("schema", LEAN_PROOF_STATE_SCHEMA)
        state.setdefault("lean_file", str(lean_file))
        state["attempts"] = int(state.get("attempts", 0))
        state.setdefault("max_attempts", int(max_attempts))
        state.setdefault("started_at", now_ts)
        state.setdefault("max_wall_seconds", float(max_wall_seconds))
        if not isinstance(state.get("history"), list):
            state["history"] = []
        return state
    return {
        "schema": LEAN_PROOF_STATE_SCHEMA,
        "lean_file": str(lean_file),
        "attempts": 0,
        "max_attempts": int(max_attempts),
        "started_at": now_ts,
        "started_at_iso": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(timespec="seconds"),
        "max_wall_seconds": float(max_wall_seconds),
        "history": [],
    }


def _persist_state(state_path: Path, state: Mapping[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(dict(state), indent=2) + "\n", encoding="utf-8")


def check_lean_proof(
    *,
    lean_path: str | Path,
    state_path: str | Path | None = None,
    lachesis_root: str | Path | None = None,
    max_attempts: int | None = None,
    timeout_s: float = DEFAULT_LEAN_TIMEOUT_S,
    max_wall_seconds: float | None = None,
    env: Mapping[str, str] | None = None,
    now_fn: Callable[[], float] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Verify a Lean 4 graduation proof with hard circuit breaker and escape-hatch checks.

    Exit codes:
      - `0`: `PROVED` (zero `sorry`, zero forbidden escape hatches, `lake env lean` succeeded)
      - `2`: `SORRY_REMAINING`, `FORBIDDEN_ESCAPE_HATCH`, `COMPILE_ERROR`, `TIMEOUT`,
             or `LEAN_BUDGET_EXCEEDED`
      - `1`: usage/input error, missing `.lean` file, invalid state JSON, or
             `LEAN_TOOLCHAIN_NOT_FOUND`
    """
    t0 = time.perf_counter()
    clock = time.time if now_fn is None else now_fn
    now_ts = float(clock())

    if timeout_s <= 0:
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": "--timeout-s must be > 0.",
            "exit_code": 1,
        }
    if max_attempts is not None and max_attempts < 1:
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": "--max-attempts must be >= 1.",
            "exit_code": 1,
        }
    if max_wall_seconds is not None and max_wall_seconds <= 0:
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "INVALID_INPUT",
            "error": "--max-wall-seconds must be > 0.",
            "exit_code": 1,
        }

    lp = Path(lean_path)
    if not lp.is_file():
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "FILE_NOT_FOUND",
            "lean_file": str(lp),
            "error": f"Lean proof file not found: {lp}",
            "exit_code": 1,
        }
    lp_abs = lp.resolve()

    eff_max_attempts = DEFAULT_MAX_ATTEMPTS if max_attempts is None else int(max_attempts)
    eff_max_wall = DEFAULT_MAX_WALL_SECONDS if max_wall_seconds is None else float(max_wall_seconds)

    state: dict[str, Any] | None = None
    sp: Path | None = Path(state_path) if state_path is not None else None
    if sp is not None:
        try:
            state = _load_or_init_state(
                sp,
                lean_file=lp_abs,
                max_attempts=eff_max_attempts,
                max_wall_seconds=eff_max_wall,
                now_ts=now_ts,
            )
        except (OSError, ValueError) as exc:
            return {
                "schema": LEAN_PROOF_RECEIPT_SCHEMA,
                "ok": False,
                "verdict": "INVALID_STATE",
                "lean_file": str(lp_abs),
                "state_file": str(sp),
                "error": f"Failed to load state file {sp}: {exc}",
                "exit_code": 1,
            }
        if max_attempts is None:
            eff_max_attempts = int(state.get("max_attempts", DEFAULT_MAX_ATTEMPTS))
        if max_wall_seconds is None:
            eff_max_wall = float(state.get("max_wall_seconds", DEFAULT_MAX_WALL_SECONDS))

    started_at = float(state["started_at"]) if state is not None else now_ts
    elapsed_wall_s = max(0.0, now_ts - started_at)
    prev_attempts = int(state["attempts"]) if state is not None else 0

    # Circuit breaker: enforce hard attempt cap and wall-clock limit BEFORE touching Lean.
    next_attempt = prev_attempts + 1
    if state is not None and (next_attempt > eff_max_attempts or elapsed_wall_s > eff_max_wall):
        reason = (
            f"Attempt budget exhausted ({prev_attempts}/{eff_max_attempts} attempts already used)"
            if next_attempt > eff_max_attempts
            else f"Wall-clock budget exceeded ({elapsed_wall_s:.1f}s > {eff_max_wall:.1f}s)"
        )
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "LEAN_BUDGET_EXCEEDED",
            "lean_file": str(lp_abs),
            "state_file": str(sp),
            "sorry_count": 0,
            "escape_hatches": [],
            "attempts_used": prev_attempts,
            "max_attempts": eff_max_attempts,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "elapsed_wall_s": round(elapsed_wall_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": [f"{reason}; stopping Lean 4 proof loop and falling back to {FALLBACK_RECOMMENDATION}."],
            "fallback_recommendation": FALLBACK_RECOMMENDATION,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 2,
        }

    lean_text = lp_abs.read_text(encoding="utf-8", errors="replace")
    static_scan = scan_lean_escape_hatches(lean_text)
    proof_linkage, proof_linkage_note = detect_proof_linkage(lean_text)

    def _record_attempt(verdict: str, elapsed_s: float) -> None:
        if state is not None and sp is not None:
            state["attempts"] = next_attempt
            state["max_attempts"] = eff_max_attempts
            state["max_wall_seconds"] = eff_max_wall
            state["last_verdict"] = verdict
            state["history"].append({
                "attempt": next_attempt,
                "verdict": verdict,
                "elapsed_s": round(elapsed_s, 3),
                "ts": round(float(clock()), 3),
            })
            _persist_state(sp, state)

    # Static rejection of forbidden escape hatches (`admit`, `axiom`, `unsafe`, `implemented_by`, `sorryAx`).
    if static_scan["has_forbidden_escape_hatch"]:
        elapsed_s = round(time.perf_counter() - t0, 3)
        _record_attempt("FORBIDDEN_ESCAPE_HATCH", elapsed_s)
        diags = [
            f"line {item['line']}: forbidden Lean escape hatch `{item['kind']}` -> {item['snippet']}"
            for item in static_scan["escape_hatches"]
        ]
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "FORBIDDEN_ESCAPE_HATCH",
            "proof_linkage": proof_linkage,
            "proof_linkage_note": proof_linkage_note,
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "sorry_count": static_scan["sorry_count"],
            "escape_hatches": static_scan["escape_hatches"],
            "attempts_used": next_attempt,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s + elapsed_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": diags,
            "fallback_recommendation": FALLBACK_RECOMMENDATION if next_attempt >= eff_max_attempts else None,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 2,
        }

    # Static rejection of unfinished `sorry` placeholders before burning Lean CPU time.
    if static_scan["has_sorry"]:
        elapsed_s = round(time.perf_counter() - t0, 3)
        _record_attempt("SORRY_REMAINING", elapsed_s)
        diags = [
            f"line {item['line']}: unresolved `sorry` -> {item['snippet']}"
            for item in static_scan["sorry_locations"]
        ]
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "SORRY_REMAINING",
            "proof_linkage": proof_linkage,
            "proof_linkage_note": proof_linkage_note,
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "sorry_count": static_scan["sorry_count"],
            "escape_hatches": [],
            "attempts_used": next_attempt,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s + elapsed_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": diags,
            "fallback_recommendation": FALLBACK_RECOMMENDATION if next_attempt >= eff_max_attempts else None,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 2,
        }

    # Discover Lachesis root + Lean/Lake toolchain (read-only `.olean` reuse; do NOT burn budget if missing).
    toolchain = discover_lachesis_toolchain(lachesis_root=lachesis_root, env=env)
    if not toolchain["ok"]:
        elapsed_s = round(time.perf_counter() - t0, 3)
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "LEAN_TOOLCHAIN_NOT_FOUND",
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "lachesis_root": toolchain["lachesis_root"],
            "sorry_count": 0,
            "escape_hatches": [],
            "attempts_used": prev_attempts,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": [toolchain["error"] or "Lachesis .olean cache or Lean 4 toolchain not found."],
            "fallback_recommendation": FALLBACK_RECOMMENDATION,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 1,
        }

    remaining_wall_s = max(1.0, eff_max_wall - elapsed_wall_s) if state is not None else float(timeout_s)
    eff_timeout_s = min(float(timeout_s), remaining_wall_s)

    cmd = [str(toolchain["lake_bin"]), "env", "lean", str(lp_abs)]
    sub_env = _lean_cpu_env(toolchain, env=env)
    runner = subprocess.run if run_fn is None else run_fn

    try:
        proc = runner(
            cmd,
            cwd=str(toolchain["lachesis_root"]),
            capture_output=True,
            text=True,
            timeout=eff_timeout_s,
            check=False,
            env=sub_env,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        _record_attempt("TIMEOUT", elapsed_s)
        out_s = exc.stdout if isinstance(exc.stdout, str) else ""
        err_s = exc.stderr if isinstance(exc.stderr, str) else ""
        diags = _extract_concise_diagnostics(out_s, err_s)
        diags.insert(0, f"`lake env lean` timed out after {eff_timeout_s:.1f}s.")
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "TIMEOUT",
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "lachesis_root": toolchain["lachesis_root"],
            "sorry_count": 0,
            "escape_hatches": [],
            "attempts_used": next_attempt,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s + elapsed_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": diags,
            "fallback_recommendation": FALLBACK_RECOMMENDATION if next_attempt >= eff_max_attempts else None,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 2,
        }
    except OSError as exc:
        elapsed_s = round(time.perf_counter() - t0, 3)
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "LEAN_TOOLCHAIN_NOT_FOUND",
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "lachesis_root": toolchain["lachesis_root"],
            "sorry_count": 0,
            "escape_hatches": [],
            "attempts_used": prev_attempts,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": [f"Failed to invoke Lean 4 toolchain: {exc}"],
            "fallback_recommendation": FALLBACK_RECOMMENDATION,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 1,
        }

    elapsed_s = round(time.perf_counter() - t0, 3)
    stdout_s = proc.stdout or ""
    stderr_s = proc.stderr or ""
    combined_out = f"{stdout_s}\n{stderr_s}"
    diags = _extract_concise_diagnostics(stdout_s, stderr_s)

    if proc.returncode != 0:
        _record_attempt("COMPILE_ERROR", elapsed_s)
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "COMPILE_ERROR",
            "proof_linkage": proof_linkage,
            "proof_linkage_note": proof_linkage_note,
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "lachesis_root": toolchain["lachesis_root"],
            "sorry_count": 0,
            "escape_hatches": [],
            "attempts_used": next_attempt,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s + elapsed_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": diags or [f"`lake env lean` exited with code {proc.returncode}."],
            "fallback_recommendation": FALLBACK_RECOMMENDATION if next_attempt >= eff_max_attempts else None,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 2,
        }

    # Defense-in-depth post-check: reject macro-generated `sorry` warnings from Lean output.
    output_sorry_matches = _RE_LEAN_OUTPUT_SORRY.findall(combined_out)
    if output_sorry_matches:
        _record_attempt("SORRY_REMAINING", elapsed_s)
        return {
            "schema": LEAN_PROOF_RECEIPT_SCHEMA,
            "ok": False,
            "verdict": "SORRY_REMAINING",
            "proof_linkage": proof_linkage,
            "proof_linkage_note": proof_linkage_note,
            "lean_file": str(lp_abs),
            "state_file": str(sp) if sp is not None else None,
            "lachesis_root": toolchain["lachesis_root"],
            "sorry_count": len(output_sorry_matches),
            "escape_hatches": [],
            "attempts_used": next_attempt,
            "max_attempts": eff_max_attempts,
            "elapsed_s": elapsed_s,
            "elapsed_wall_s": round(elapsed_wall_s + elapsed_s, 3),
            "max_wall_seconds": eff_max_wall,
            "diagnostics": diags or ["Lean reported declaration uses 'sorry'."],
            "fallback_recommendation": FALLBACK_RECOMMENDATION if next_attempt >= eff_max_attempts else None,
            "runtime_verified": False,
            "verification_scope": "lean4_proof_checked",
            "exit_code": 2,
        }

    _record_attempt("PROVED", elapsed_s)
    return {
        "schema": LEAN_PROOF_RECEIPT_SCHEMA,
        "ok": True,
        "verdict": "PROVED",
        "proof_linkage": proof_linkage,
        "proof_linkage_note": proof_linkage_note,
        "lean_file": str(lp_abs),
        "state_file": str(sp) if sp is not None else None,
        "lachesis_root": toolchain["lachesis_root"],
        "sorry_count": 0,
        "escape_hatches": [],
        "attempts_used": next_attempt,
        "max_attempts": eff_max_attempts,
        "elapsed_s": elapsed_s,
        "elapsed_wall_s": round(elapsed_wall_s + elapsed_s, 3),
        "max_wall_seconds": eff_max_wall,
        "diagnostics": diags,
        "fallback_recommendation": None,
        "runtime_verified": False,
        "verification_scope": "lean4_proof_checked",
        "exit_code": 0,
    }
