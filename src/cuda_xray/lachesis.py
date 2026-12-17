"""CPU-only formal PTX decode and synchronization verification via Lachesis + evtchk.

Zero hand-written Lean required:
- Mode A (PTX static sync & decode audit): compiles .cu -> .ptx on CPU (optional),
  mechanically slices a single `.entry` (+ transitively called `.func` helpers) from
  multi-entry PTX modules without mutating user files, optionally applies transparent
  dependency-preserving Blackwell/INT8 shims for unpatched evtchk binaries, and parses
  `DECODED` / `REFUSED` / `NOTCOV`, `D-UNI` (`bra.uni`), and `D-UNF` diagnostics.
- Mode B (Parameterized sync-litmus templates): generates and checks formal `.litmus`
  models for common GPU synchronization primitives (`cta-barsync`, `cpasync-ring`,
  `tma-mbarrier-ring`, `splitkv-cross-cta`) or runs user-supplied `.litmus` files,
  returning `clean` vs `bad [race|hang|leftover|...]` verdicts with exact witnesses.

100% CPU-only: always forces `CUDA_VISIBLE_DEVICES=""` in subprocesses.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from .chip_profiles import normalize_arch
from .toolchain import discover_cuda_tool

VERIFY_SYNC_SCHEMA = "cuda-xray-verify-sync/1"
EVTCHK_NOT_FOUND_CODE = "EVTCHK_NOT_FOUND"
NVCC_NOT_FOUND_CODE = "NVCC_NOT_FOUND"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_CHECK_S = 5

DEFAULT_EVTCHK_CANDIDATES: tuple[Path, ...] = (
    Path("/scratch/lachesis-sm120-patch/Lachesis/.lake/build/bin/evtchk"),
    Path("/scratch/lachesis-eval/Lachesis/Lachesis/.lake/build/bin/evtchk"),
    Path("/scratch/lachesis-eval/.lake/build/bin/evtchk"),
)

# Regex patterns for Blackwell / SM120 / INT8 PTX instructions relevant to sync & decode audits.
_RE_CACHE_HINT = re.compile(
    r"\.(?:L1::no_allocate|L1::evict_(?:normal|first|last|unchanged)|L2::evict_(?:normal|first|last|unchanged))"
)
_RE_BLOCK_SCALED_MMA = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"mma\.sync\.aligned\.kind::(?:mxf8f6f4|mxf4nvf4|mxf4)[^\n;]*;"
    r"(?P<tail>[^\n]*)$",
    re.MULTILINE,
)
_RE_INT8_MMA = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"mma\.sync\.aligned\.m16n8k(?:32|16)\.row\.col(?:\.satfinite)?\.s32\.(?:u8|s8|u4|s4)\.(?:u8|s8|u4|s4)\.s32[^\n;]*;"
    r"(?P<tail>[^\n]*)$",
    re.MULTILINE,
)
_RE_BAR_RED = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"(?:bar|barrier)(?:\.cta)?\.red\.(?P<redop>and|or|popc)\.(?P<ty>pred|u32)(?:\.aligned)?\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+|_)\s*,\s*"
    r"(?P<rest>[^;\n]+);(?P<tail>[^\n]*)$",
    re.MULTILINE,
)

_RE_TOP_DECL_START = re.compile(
    r"^(?:(?:\.visible|\.weak|\.extern)\s+)*\.(?P<kind>entry|func)\b"
)
_RE_ENTRY_NAME = re.compile(
    r"\.entry\s+(?P<name>[A-Za-z0-9_$.]+)\s*(?:\(|$)"
)
_RE_FUNC_NAME = re.compile(
    r"\.func\s+(?:\([^)]*\)\s+)?(?P<name>[A-Za-z0-9_$.]+)\s*(?:\(|$)"
)
_RE_CALL_TARGET = re.compile(
    r"\bcall(?:\.uni)?\s+(?:\([^)]*\)\s*,\s*)?(?P<callee>[A-Za-z0-9_$.]+)\s*(?:,|;|\()"
)
_RE_BRA_UNI_WARN = re.compile(
    r"warning:\s+(\d+)\s+(unguarded|guarded)\s+bra\.uni\b"
)
_RE_DUNF_WARN = re.compile(
    r"warning:\s+(\d+)\s+floating-point\s+add,\s+sub\s+or\s+mul\s+without\s+a\s+rounding\s+modifier"
)
_RE_BAD_FAULTS = re.compile(r"\bbad\s+\[([^\]]+)\]")
_RE_EXECS = re.compile(r"^execs\s+(\d+)$")
_RE_PROGS = re.compile(r"^programs\s+(\d+)$")
_RE_MS = re.compile(r"^(\d+)\s+ms$")


def _is_executable(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _cpu_only_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    merged = dict(os.environ if env is None else env)
    merged["CUDA_VISIBLE_DEVICES"] = ""
    return merged


def discover_evtchk(
    *,
    explicit: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    extra_candidates: Sequence[str | Path] = (),
) -> tuple[str | None, str | None]:
    """Locate the Lachesis `evtchk` binary.

    Discovery order:
      1. explicit `--evtchk-bin`
      2. `CUDA_XRAY_EVTCHK` environment variable
      3. `evtchk` on `PATH`
      4. `extra_candidates` and standard local build paths
    Returns `(binary_path, source_label)` or `(None, None)`.
    """
    if explicit:
        p = Path(explicit)
        return (str(p), "cli_flag") if _is_executable(p) else (None, None)

    e = os.environ if env is None else env
    env_bin = e.get("CUDA_XRAY_EVTCHK")
    if env_bin:
        p = Path(env_bin)
        if _is_executable(p):
            return str(p), "env_CUDA_XRAY_EVTCHK"
        return None, None

    on_path = shutil.which("evtchk", path=e.get("PATH"))
    if on_path and _is_executable(Path(on_path)):
        return on_path, "PATH"

    for cand in list(extra_candidates) + list(DEFAULT_EVTCHK_CANDIDATES):
        p = Path(cand)
        if _is_executable(p):
            return str(p), "default_search"

    return None, None


def _resolve_evtchk_cwd(evtchk_bin: str) -> str | None:
    """Return the Lachesis project root if `SURFACE.md` is adjacent to `.lake/build/bin/evtchk`."""
    p = Path(evtchk_bin).resolve()
    for parent in p.parents:
        if (parent / "SURFACE.md").is_file():
            return str(parent)
        if (parent / "Lachesis" / "SURFACE.md").is_file():
            return str(parent / "Lachesis")
    return None


def _strip_comments_for_scan(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Strip `//` and `/* ... */` comments on a single line while tracking multi-line state."""
    out: list[str] = []
    i = 0
    n = len(line)
    in_str = False
    while i < n:
        if in_block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            in_block_comment = False
            i = end + 2
            continue
        ch = line[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        elif ch == "/" and i + 1 < n and line[i + 1] == "*":
            in_block_comment = True
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out), in_block_comment


def _parse_ptx_top_level(ptx_text: str) -> dict[str, Any]:
    """Parse PTX module into header lines, module declarations, `.entry` blocks, and `.func` blocks."""
    lines = ptx_text.splitlines(keepends=True)
    header: list[str] = []
    entries: list[dict[str, Any]] = []
    funcs: dict[str, list[str]] = {}
    func_order: list[str] = []
    func_protos: dict[str, list[str]] = {}

    i = 0
    n = len(lines)
    in_block_comment = False
    seen_code_block = False

    while i < n:
        line = lines[i]
        code, in_block_comment = _strip_comments_for_scan(line, in_block_comment)
        stripped = code.lstrip()

        m = _RE_TOP_DECL_START.match(stripped)
        if m:
            seen_code_block = True
            kind = m.group("kind")
            block_lines = [line]
            sig_chunks = [code]
            depth = code.count("{") - code.count("}")
            seen_brace = "{" in code
            is_proto = (not seen_brace) and stripped.rstrip().endswith(";")
            i += 1
            while i < n and not is_proto:
                if seen_brace and depth <= 0:
                    break
                l2 = lines[i]
                c2, in_block_comment = _strip_comments_for_scan(l2, in_block_comment)
                block_lines.append(l2)
                if not seen_brace:
                    sig_chunks.append(c2)
                if "{" in c2:
                    seen_brace = True
                depth += c2.count("{") - c2.count("}")
                if not seen_brace and c2.rstrip().endswith(";"):
                    is_proto = True
                i += 1
                if seen_brace and depth <= 0:
                    break

            sig_text = " ".join(s.strip() for s in sig_chunks)
            if kind == "entry":
                nm_m = _RE_ENTRY_NAME.search(sig_text)
                name = nm_m.group("name") if nm_m else f"<anonymous_entry_{len(entries)}>"
                entries.append({
                    "name": name,
                    "lines": block_lines,
                    "is_prototype": is_proto,
                })
            else:
                nm_m = _RE_FUNC_NAME.search(sig_text)
                if nm_m:
                    fname = nm_m.group("name")
                    if is_proto:
                        func_protos.setdefault(fname, block_lines)
                    else:
                        if fname not in funcs:
                            func_order.append(fname)
                        funcs[fname] = block_lines
        else:
            if not seen_code_block:
                header.append(line)
            else:
                # Preserve module-level variable declarations (including multi-line initializers)
                # while omitting unrelated debug .file/.loc noise.
                if stripped and not stripped.startswith((".file", ".loc", ".section")):
                    if stripped.startswith("."):
                        decl_lines = [line]
                        d_depth = code.count("{") - code.count("}")
                        d_done = stripped.rstrip().endswith(";") and d_depth <= 0
                        i += 1
                        while i < n and not d_done:
                            l2 = lines[i]
                            c2, in_block_comment = _strip_comments_for_scan(l2, in_block_comment)
                            decl_lines.append(l2)
                            d_depth += c2.count("{") - c2.count("}")
                            if c2.rstrip().endswith(";") and d_depth <= 0:
                                d_done = True
                            i += 1
                        header.extend(decl_lines)
                        continue
            i += 1

    return {
        "header": header,
        "entries": entries,
        "funcs": funcs,
        "func_order": func_order,
        "func_protos": func_protos,
    }


def list_ptx_entries(ptx_text: str) -> list[str]:
    """Return ordered list of `.entry` kernel names in a PTX module."""
    parsed = _parse_ptx_top_level(ptx_text)
    return [e["name"] for e in parsed["entries"] if not e["is_prototype"]]


def slice_ptx_entry(ptx_text: str, entry: str | None = None) -> dict[str, Any]:
    """Mechanically extract a single `.entry` (+ transitively referenced `.func` helpers).

    Never mutates any external file. Returns dict with keys:
      - `ok` (bool)
      - `entry` (resolved exact symbol name)
      - `available_entries` (list[str])
      - `included_funcs` (list[str])
      - `ptx` (sliced PTX text when ok=True)
      - `code` / `error` (when ok=False)
    """
    parsed = _parse_ptx_top_level(ptx_text)
    defs = [e for e in parsed["entries"] if not e["is_prototype"]]
    names = [e["name"] for e in defs]

    if not defs:
        return {
            "ok": False,
            "code": "ENTRY_NOT_FOUND",
            "error": "No .entry kernel definitions found in PTX module.",
            "available_entries": [],
        }

    selected: dict[str, Any] | None = None
    if entry is None:
        if len(defs) == 1:
            selected = defs[0]
        else:
            return {
                "ok": False,
                "code": "MULTIPLE_ENTRIES",
                "error": (
                    f"PTX module contains {len(defs)} .entry kernels; pass --entry <name> "
                    "to select one."
                ),
                "available_entries": names[:50],
                "total_entries": len(names),
            }
    else:
        query = entry.strip()
        if not query:
            return {
                "ok": False,
                "code": "ENTRY_NOT_FOUND",
                "error": "Empty --entry name supplied.",
                "available_entries": names[:50],
            }
        # 1. Exact symbol match
        exact = [e for e in defs if e["name"] == query]
        if len(exact) == 1:
            selected = exact[0]
        elif len(exact) > 1:
            return {
                "ok": False,
                "code": "AMBIGUOUS_ENTRY",
                "error": f"Duplicate .entry definitions named {query!r}.",
                "matches": [e["name"] for e in exact],
            }
        else:
            # 2. Unambiguous substring match (helpful for C++-mangled names)
            q_clean = query.rstrip("(")
            sub = [e for e in defs if q_clean in e["name"]]
            if len(sub) == 1:
                selected = sub[0]
            elif len(sub) > 1:
                # Try exact boundary match (e.g. `tf_fitq_dec_t3_1` vs `tf_fitq_dec_t3_10`)
                exact_tok = [
                    e for e in sub
                    if e["name"] == q_clean
                    or re.search(rf"(?:^|[0-9_]){re.escape(q_clean)}(?:$|E)", e["name"])
                ]
                if len(exact_tok) == 1:
                    selected = exact_tok[0]
                else:
                    return {
                        "ok": False,
                        "code": "AMBIGUOUS_ENTRY",
                        "error": (
                            f"--entry {entry!r} matched {len(sub)} kernels; specify an exact symbol."
                        ),
                        "matches": [e["name"] for e in sub[:30]],
                        "total_matches": len(sub),
                    }
            else:
                return {
                    "ok": False,
                    "code": "ENTRY_NOT_FOUND",
                    "error": f"Entry {entry!r} not found in PTX module ({len(names)} entries present).",
                    "available_entries": names[:50],
                    "total_entries": len(names),
                }

    # Transitively collect any `.func` helpers called by the selected `.entry`.
    funcs = parsed["funcs"]
    func_protos = parsed["func_protos"]
    needed_funcs: set[str] = set()
    queue: list[str] = ["".join(selected["lines"])]
    while queue:
        body_text = queue.pop()
        for m in _RE_CALL_TARGET.finditer(body_text):
            callee = m.group("callee")
            if callee in needed_funcs:
                continue
            if callee in funcs or callee in func_protos:
                needed_funcs.add(callee)
                if callee in funcs:
                    queue.append("".join(funcs[callee]))

    ordered_funcs = [fn for fn in parsed["func_order"] if fn in needed_funcs]
    extra_protos = [fn for fn in sorted(needed_funcs) if fn not in funcs and fn in func_protos]

    out_parts: list[str] = []
    out_parts.extend(parsed["header"])
    if out_parts and not out_parts[-1].endswith("\n"):
        out_parts.append("\n")
    for fn in extra_protos:
        out_parts.extend(func_protos[fn])
        out_parts.append("\n")
    for fn in ordered_funcs:
        out_parts.extend(funcs[fn])
        out_parts.append("\n")
    out_parts.extend(selected["lines"])
    if out_parts and not out_parts[-1].endswith("\n"):
        out_parts.append("\n")

    return {
        "ok": True,
        "entry": selected["name"],
        "available_entries": names,
        "total_entries": len(names),
        "included_funcs": ordered_funcs + extra_protos,
        "ptx": "".join(out_parts),
    }


def _extract_brace_vectors(stmt: str) -> list[list[str]]:
    """Extract `{r0, r1, ...}` register/operand vectors from an MMA PTX statement."""
    vecs: list[list[str]] = []
    for m in re.finditer(r"\{([^}]*)\}", stmt):
        items = [tok.strip() for tok in m.group(1).split(",") if tok.strip()]
        vecs.append(items)
    return vecs


def _mma_dep_shim_lines(stmt: str, indent: str, guard: str, label: str) -> str:
    """Build dependency-preserving PTX instructions replacing an unsupported `mma.sync`.

    Preserves register read/write dataflow dependencies (every destination register
    depends on accumulator C, operand A, operand B, and optional scale factors)
    using only standard `.b32` register ops without allocating new registers.
    """
    vecs = _extract_brace_vectors(stmt)
    if len(vecs) < 4:
        return f"{indent}// cuda-xray opaque {label} shim (unparsed operands)"

    ds, as_, bs, cs = vecs[0], vecs[1], vecs[2], vecs[3]
    sfs: list[str] = []
    # Optional block-scale vectors: vecs[4] = {sfa}, vecs[6] = {sfb}
    if len(vecs) >= 5 and vecs[4]:
        sfs.append(vecs[4][0])
    if len(vecs) >= 7 and vecs[6]:
        sfs.append(vecs[6][0])

    d_set = set(ds)
    lines: list[str] = [f"{indent}// cuda-xray dependency-preserving opaque {label} shim"]
    for idx, d in enumerate(ds):
        c_src = cs[idx] if idx < len(cs) else d
        a_src = as_[idx % len(as_)] if as_ else c_src
        # Avoid reading a destination register that was already overwritten earlier in this loop
        if a_src in d_set and a_src != d:
            a_src = c_src
        lines.append(f"{indent}{guard}xor.b32 {d}, {c_src}, {a_src};")
        if bs:
            b_src = bs[idx % len(bs)]
            if b_src not in d_set or b_src == d:
                lines.append(f"{indent}{guard}xor.b32 {d}, {d}, {b_src};")
        if idx < len(sfs):
            sf_src = sfs[idx]
            if sf_src not in d_set or sf_src == d:
                lines.append(f"{indent}{guard}xor.b32 {d}, {d}, {sf_src};")
    return "\n".join(lines)


def inspect_blackwell_ops(ptx_text: str) -> dict[str, Any]:
    """Count Blackwell/INT8 MMA ops, `bar.red` ops, and cache policy hints in PTX."""
    cache_hints: dict[str, int] = {}
    for m in _RE_CACHE_HINT.finditer(ptx_text):
        key = m.group(0).lstrip(".")
        cache_hints[key] = cache_hints.get(key, 0) + 1

    block_scaled_mma = len(_RE_BLOCK_SCALED_MMA.findall(ptx_text))
    int8_mma = len(_RE_INT8_MMA.findall(ptx_text))
    bar_red = len(_RE_BAR_RED.findall(ptx_text))
    return {
        "cache_hints": cache_hints,
        "block_scaled_mma_count": block_scaled_mma,
        "int8_mma_count": int8_mma,
        "opaque_mma_count": block_scaled_mma + int8_mma,
        "bar_red_count": bar_red,
    }


def normalize_blackwell_ptx(ptx_text: str) -> tuple[str, dict[str, Any]]:
    """Apply explicit, dependency-preserving Blackwell/SM120 PTX shims for unpatched evtchk.

    Transforms:
      1. Strips memory-consistency no-op cache policy hints (`.L1::no_allocate`, `.L1/L2::evict_*`).
      2. Rewrites `bar.red` / `barrier.red` into `bar.sync` + predicate/u32 dependency op.
      3. Rewrites Blackwell block-scaled MMA (`mxf8f6f4`, `mxf4nvf4`, `mxf4`) and INT8 MMA
         (`m16n8k32...s32.{u8|s8}.{u8|s8}.s32`) into dependency-preserving `.b32` register ops.
    """
    stripped_hints: dict[str, int] = {}

    def _strip_hint(m: re.Match[str]) -> str:
        key = m.group(0).lstrip(".")
        stripped_hints[key] = stripped_hints.get(key, 0) + 1
        return ""

    text = _RE_CACHE_HINT.sub(_strip_hint, ptx_text)

    bar_red_count = 0

    def _rewrite_bar_red(m: re.Match[str]) -> str:
        nonlocal bar_red_count
        bar_red_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        redop = m.group("redop")
        dst = m.group("dst")
        parts = [p.strip() for p in m.group("rest").split(",")]
        if len(parts) >= 3:
            bar_args = f"{parts[0]}, {parts[1]}"
            pred_raw = parts[2]
        elif len(parts) == 2:
            bar_args = parts[0]
            pred_raw = parts[1]
        else:
            bar_args = "0"
            pred_raw = parts[0] if parts else "%p0"
        negated = pred_raw.startswith("!")
        pred_reg = pred_raw[1:].strip() if negated else pred_raw

        out_lines = [
            f"{indent}// cuda-xray bar.red.{redop} dependency-preserving shim",
            f"{indent}{guard}bar.sync {bar_args};",
        ]
        if dst != "_":
            if redop == "popc":
                if negated:
                    out_lines.append(f"{indent}{guard}selp.u32 {dst}, 0, 1, {pred_reg};")
                else:
                    out_lines.append(f"{indent}{guard}selp.u32 {dst}, 1, 0, {pred_reg};")
            else:
                if negated:
                    out_lines.append(f"{indent}{guard}not.pred {dst}, {pred_reg};")
                else:
                    out_lines.append(f"{indent}{guard}or.pred {dst}, {pred_reg}, {pred_reg};")
        return "\n".join(out_lines)

    text = _RE_BAR_RED.sub(_rewrite_bar_red, text)

    block_scaled_count = 0

    def _rewrite_block_scaled(m: re.Match[str]) -> str:
        nonlocal block_scaled_count
        block_scaled_count += 1
        return _mma_dep_shim_lines(
            m.group(0), m.group("indent"), m.group("guard") or "", "block_scale_mma"
        )

    text = _RE_BLOCK_SCALED_MMA.sub(_rewrite_block_scaled, text)

    int8_count = 0

    def _rewrite_int8(m: re.Match[str]) -> str:
        nonlocal int8_count
        int8_count += 1
        return _mma_dep_shim_lines(
            m.group(0), m.group("indent"), m.group("guard") or "", "int8_mma"
        )

    text = _RE_INT8_MMA.sub(_rewrite_int8, text)

    normalized_ops: list[dict[str, Any]] = []
    if stripped_hints:
        normalized_ops.append({
            "kind": "cache_policy_hint",
            "count": sum(stripped_hints.values()),
            "hints": dict(stripped_hints),
            "strategy": "strip_noop_cache_hint",
        })
    if bar_red_count:
        normalized_ops.append({
            "kind": "bar_red",
            "count": bar_red_count,
            "strategy": "bar_sync_plus_pred_dep",
        })
    if block_scaled_count:
        normalized_ops.append({
            "kind": "mma_block_scale",
            "count": block_scaled_count,
            "strategy": "dependency_preserving_opaque_b32",
        })
    if int8_count:
        normalized_ops.append({
            "kind": "mma_int8",
            "count": int8_count,
            "strategy": "dependency_preserving_opaque_b32",
        })

    meta = {
        "shims_applied": bool(normalized_ops),
        "normalized_ops": normalized_ops,
        "opaque_mma_count": block_scaled_count + int8_count,
        "block_scaled_mma_count": block_scaled_count,
        "int8_mma_count": int8_count,
        "stripped_cache_hints": stripped_hints,
        "bar_red_count": bar_red_count,
        "bar_red_mode": "shim_bar_sync_dep" if bar_red_count else "none",
    }
    return text, meta


def _parse_warnings(text: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    warnings: list[dict[str, Any]] = []
    counts = {
        "guarded_bra_uni": 0,
        "unguarded_bra_uni": 0,
        "unfused_float": 0,
    }
    for m in _RE_BRA_UNI_WARN.finditer(text):
        cnt = int(m.group(1))
        kind = m.group(2)
        if kind == "guarded":
            counts["guarded_bra_uni"] += cnt
            warnings.append({
                "code": "D-UNI",
                "severity": "WARNING",
                "kind": "guarded_bra_uni",
                "count": cnt,
                "message": (
                    f"{cnt} guarded bra.uni instruction(s) read as bra under D-UNI "
                    "(verify warp-uniform guard predicate on sm_90a+/sm_120a+)."
                ),
            })
        else:
            counts["unguarded_bra_uni"] += cnt
            warnings.append({
                "code": "D-UNI",
                "severity": "INFO",
                "kind": "unguarded_bra_uni",
                "count": cnt,
                "message": (
                    f"{cnt} unguarded bra.uni instruction(s) read as bra (exact for unguarded branch)."
                ),
            })
    for m in _RE_DUNF_WARN.finditer(text):
        cnt = int(m.group(1))
        counts["unfused_float"] += cnt
        warnings.append({
            "code": "D-UNF",
            "severity": "INFO",
            "kind": "unfused_float_ops",
            "count": cnt,
            "message": (
                f"{cnt} floating-point add/sub/mul without rounding modifier read as unfused .rn (D-UNF)."
            ),
        })
    return warnings, counts


def parse_evtchk_ptx_output(stdout: str) -> dict[str, Any]:
    """Parse one-line tab-separated `evtchk` output for a `.ptx` file."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return {
            "status": "ERROR",
            "verdict_raw": "",
            "refusal_reason": "evtchk produced empty output",
            "warnings": [],
            "warning_counts": {"guarded_bra_uni": 0, "unguarded_bra_uni": 0, "unfused_float": 0},
        }
    line = lines[0]
    parts = line.split("\t")
    status = parts[0].strip().upper()
    tail = "\t".join(parts[3:]) if len(parts) > 3 else ("\t".join(parts[1:]) if len(parts) > 1 else "")
    warnings, counts = _parse_warnings(line)
    refusal_reason: str | None = None
    if status in ("REFUSED", "NOTCOV"):
        refusal_reason = tail.strip() or line.strip()
    elif status != "DECODED":
        status = "ERROR"
        refusal_reason = line.strip()
    return {
        "status": status,
        "verdict_raw": line.strip(),
        "refusal_reason": refusal_reason,
        "warnings": warnings,
        "warning_counts": counts,
    }


def parse_evtchk_litmus_output(stdout: str, *, audit: bool = False) -> dict[str, Any]:
    """Parse tab-separated `evtchk` output for a `.litmus` file (normal or `--audit`)."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return {
            "mark": "ERROR",
            "verdict": "error",
            "verdict_raw": "",
            "faults": [],
            "checked_status": "-",
            "check_detail": "",
            "race_witness": None,
            "execs": None,
            "programs": None,
            "evtchk_ms": None,
            "warnings": [],
            "warning_counts": {"guarded_bra_uni": 0, "unguarded_bra_uni": 0, "unfused_float": 0},
            "audit": None,
        }

    if audit:
        audit_line = next((ln for ln in lines if ln.startswith("AUDIT\t")), lines[0])
        parts = audit_line.split("\t")
        dis_lines = [ln for ln in lines if ln.startswith("DIS\t")]
        kv: dict[str, Any] = {}
        evtchk_ms: int | None = None
        for tok in parts[2:]:
            ms_m = _RE_MS.match(tok.strip())
            if ms_m:
                evtchk_ms = int(ms_m.group(1))
                continue
            sp = tok.strip().split(" ", 1)
            if len(sp) == 2:
                k, v = sp[0], sp[1]
                kv[k] = int(v) if v.isdigit() else v
        disagreements = int(kv.get("disagreements", len(dis_lines)))
        warnings, counts = _parse_warnings(audit_line)
        return {
            "mark": "AUDIT",
            "verdict": "clean" if disagreements == 0 else "bad",
            "verdict_raw": audit_line.strip(),
            "faults": ["audit_disagreement"] if disagreements > 0 else [],
            "checked_status": "audited",
            "check_detail": f"disagreements={disagreements}, gap={kv.get('gap', 'none')}",
            "race_witness": None,
            "execs": kv.get("candidates"),
            "programs": kv.get("programs"),
            "evtchk_ms": evtchk_ms,
            "warnings": warnings,
            "warning_counts": counts,
            "audit": {
                "metrics": kv,
                "disagreements": disagreements,
                "disagreement_lines": dis_lines,
            },
        }

    line = lines[0]
    parts = line.split("\t")
    mark = parts[0].strip().upper()
    expect_str = parts[2].strip() if len(parts) > 2 else "-"
    verdict_raw = parts[3].strip() if len(parts) > 3 else ""

    execs: int | None = None
    programs: int | None = None
    evtchk_ms: int | None = None
    checked_status = "-"
    check_detail = ""
    race_witness: str | None = None

    for idx, tok in enumerate(parts[4:], start=4):
        s = tok.strip()
        if m := _RE_EXECS.match(s):
            execs = int(m.group(1))
        elif m := _RE_PROGS.match(s):
            programs = int(m.group(1))
        elif m := _RE_MS.match(s):
            evtchk_ms = int(m.group(1))
        elif s in ("checked", "unchecked", "refused", "-"):
            checked_status = s
            if idx + 1 < len(parts):
                nxt = parts[idx + 1].strip()
                if not nxt.startswith(("race ", "warning:")):
                    check_detail = nxt
        elif s.startswith("race "):
            race_witness = s[len("race "):].strip()

    faults: list[str] = []
    if fm := _RE_BAD_FAULTS.search(verdict_raw):
        faults = [f.strip() for f in fm.group(1).split(",") if f.strip()]

    v_low = verdict_raw.lower()
    if mark == "NOTCOV":
        verdict = "notcov"
    elif "refused" in v_low and not faults:
        verdict = "refused"
    elif faults or "bad [" in v_low or v_low.startswith("bad"):
        verdict = "bad"
    elif v_low.startswith("clean"):
        verdict = "clean"
    elif v_low.startswith("no fault found"):
        verdict = "clean"
    elif "undecided" in v_low:
        verdict = "undecided"
    else:
        verdict = "error"

    warnings, counts = _parse_warnings(line)
    return {
        "mark": mark,
        "expect": expect_str,
        "verdict": verdict,
        "verdict_raw": verdict_raw,
        "faults": faults,
        "checked_status": checked_status,
        "check_detail": check_detail,
        "race_witness": race_witness,
        "execs": execs,
        "programs": programs,
        "evtchk_ms": evtchk_ms,
        "warnings": warnings,
        "warning_counts": counts,
        "audit": None,
    }


def _compile_cu_to_ptx(
    cu_path: Path,
    arch: str,
    out_ptx: Path,
    *,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    timeout_s: float = 60.0,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    nvcc_bin = discover_cuda_tool("nvcc", env=dict(env) if env is not None else None)
    if not nvcc_bin:
        return {
            "ok": False,
            "code": NVCC_NOT_FOUND_CODE,
            "exit_code": 1,
            "error": "nvcc not found on PATH or standard CUDA toolkit directories.",
        }
    norm_arch = normalize_arch(arch)
    cmd = [nvcc_bin, "-O3", "-ptx", f"-arch={norm_arch}"]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    for dfn in defines:
        cmd.extend(["-D", str(dfn)])
    cmd.extend(list(nvcc_flags))
    cmd.extend(["-o", str(out_ptx), str(cu_path)])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=_cpu_only_env(env),
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "code": "NVCC_TIMEOUT",
            "exit_code": 2,
            "error": f"nvcc compilation timed out after {timeout_s:.1f}s.",
        }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0 or not out_ptx.is_file():
        return {
            "ok": False,
            "code": "NVCC_COMPILE_FAILED",
            "exit_code": 2,
            "compile_ms": elapsed_ms,
            "error": (proc.stderr or proc.stdout or "nvcc failed to produce PTX").strip()[:2000],
        }
    return {
        "ok": True,
        "nvcc": nvcc_bin,
        "arch": norm_arch,
        "compile_ms": elapsed_ms,
    }


def _not_found_response(mode: str, explicit: str | Path | None) -> dict[str, Any]:
    msg = (
        f"Explicit --evtchk-bin not found or not executable: {explicit}"
        if explicit
        else (
            "Lachesis evtchk binary not found. Pass --evtchk-bin <path>, set "
            "CUDA_XRAY_EVTCHK, add evtchk to PATH, or build with patches/build-lachesis-evtchk.sh."
        )
    )
    return {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": False,
        "mode": mode,
        "code": EVTCHK_NOT_FOUND_CODE,
        "error": msg,
        "runtime_verified": False,
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "exit_code": 1,
    }


def verify_ptx_sync(
    *,
    ptx_path: str | Path | None = None,
    cu_path: str | Path | None = None,
    arch: str | None = None,
    entry: str | None = None,
    allow_blackwell_shims: bool = False,
    strict_bra_uni: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    evtchk_bin: str | Path | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Mode A: CPU-only PTX static sync & decode audit via Lachesis `evtchk`."""
    if bool(ptx_path) == bool(cu_path):
        return {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "ptx_decode",
            "code": "INVALID_INPUT",
            "error": "Provide exactly one of --ptx <file.ptx> or --cu <file.cu>.",
            "runtime_verified": False,
            "verification_scope": "sync_and_decode_only",
            "numerical_equivalence_verified": False,
            "exit_code": 1,
        }

    resolved_bin, bin_source = discover_evtchk(explicit=evtchk_bin, env=env)
    if not resolved_bin:
        return _not_found_response("ptx_decode", evtchk_bin)

    compile_meta: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="cuda_xray_lachesis_") as tmpdir:
        tmp_root = Path(tmpdir)
        if cu_path is not None:
            src_cu = Path(cu_path)
            if not src_cu.is_file():
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "ptx_decode",
                    "code": "FILE_NOT_FOUND",
                    "error": f"CUDA source file not found: {src_cu}",
                    "runtime_verified": False,
                    "verification_scope": "sync_and_decode_only",
                    "numerical_equivalence_verified": False,
                    "exit_code": 1,
                }
            target_arch = arch or "sm_120a"
            compiled_ptx = tmp_root / f"{src_cu.stem}.{target_arch}.ptx"
            comp = _compile_cu_to_ptx(
                src_cu,
                target_arch,
                compiled_ptx,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                timeout_s=max(timeout_s, 60.0),
                env=env,
            )
            if not comp["ok"]:
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "ptx_decode",
                    "code": comp["code"],
                    "error": comp["error"],
                    "input": str(src_cu),
                    "arch": target_arch,
                    "evtchk_bin": resolved_bin,
                    "runtime_verified": False,
                    "verification_scope": "sync_and_decode_only",
                    "numerical_equivalence_verified": False,
                    "exit_code": int(comp["exit_code"]),
                }
            compile_meta = comp
            raw_ptx_text = compiled_ptx.read_text(encoding="utf-8", errors="replace")
            input_label = str(src_cu)
        else:
            src_ptx = Path(ptx_path)  # type: ignore[arg-type]
            if not src_ptx.is_file():
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "ptx_decode",
                    "code": "FILE_NOT_FOUND",
                    "error": f"PTX file not found: {src_ptx}",
                    "runtime_verified": False,
                    "verification_scope": "sync_and_decode_only",
                    "numerical_equivalence_verified": False,
                    "exit_code": 1,
                }
            raw_ptx_text = src_ptx.read_text(encoding="utf-8", errors="replace")
            input_label = str(src_ptx)

        sliced = slice_ptx_entry(raw_ptx_text, entry=entry)
        if not sliced["ok"]:
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "ptx_decode",
                "code": sliced["code"],
                "error": sliced["error"],
                "input": input_label,
                "requested_entry": entry,
                "available_entries": sliced.get("available_entries") or sliced.get("matches") or [],
                "evtchk_bin": resolved_bin,
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 1,
            }

        sliced_ptx = sliced["ptx"]
        inspected = inspect_blackwell_ops(sliced_ptx)
        if allow_blackwell_shims:
            final_ptx, norm_meta = normalize_blackwell_ptx(sliced_ptx)
        else:
            final_ptx = sliced_ptx
            norm_meta = {
                "shims_applied": False,
                "normalized_ops": [],
                "opaque_mma_count": inspected["opaque_mma_count"],
                "block_scaled_mma_count": inspected["block_scaled_mma_count"],
                "int8_mma_count": inspected["int8_mma_count"],
                "stripped_cache_hints": {},
                "bar_red_count": inspected["bar_red_count"],
                "bar_red_mode": "native" if inspected["bar_red_count"] else "none",
            }

        # Preserve .ptx extension (evtchk dispatches on `.endsWith ".ptx"`)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", sliced["entry"])[:80] or "kernel"
        work_ptx = tmp_root / f"{safe_name}.ptx"
        work_ptx.write_text(final_ptx, encoding="utf-8")

        runner = run_fn or subprocess.run
        cwd = _resolve_evtchk_cwd(resolved_bin)
        t0 = time.perf_counter()
        try:
            proc = runner(
                [resolved_bin, str(work_ptx)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
                check=False,
                cwd=cwd,
                env=_cpu_only_env(env),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "ptx_decode",
                "status": "TIMEOUT",
                "code": "EVTCHK_TIMEOUT",
                "error": f"evtchk timed out after {timeout_s:.1f}s.",
                "input": input_label,
                "entry": sliced["entry"],
                "evtchk_bin": resolved_bin,
                "elapsed_ms": elapsed_ms,
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 2,
            }

        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        parsed = parse_evtchk_ptx_output(combined)

    status = parsed["status"]
    warning_counts = parsed["warning_counts"]
    ok = status == "DECODED"
    code = "OK" if ok else f"PTX_{status}"
    hint: str | None = None

    if ok and strict_bra_uni and warning_counts.get("guarded_bra_uni", 0) > 0:
        ok = False
        code = "STRICT_BRA_UNI_VIOLATION"
        hint = (
            "Guarded bra.uni detected under --strict-bra-uni (D-UNI). "
            "Verify warp-uniform guard predicate or lower to plain bra."
        )
    elif not ok and not allow_blackwell_shims:
        reason = (parsed.get("refusal_reason") or "").lower()
        if any(k in reason for k in ("mma.sync", "bar.red", "barrier.red", "l1::no_allocate", "evict_")):
            hint = (
                "Re-run with --allow-blackwell-shims for dependency-preserving sync/decode "
                "normalization, or build patched evtchk via patches/build-lachesis-evtchk.sh."
            )

    bar_red_mode = norm_meta["bar_red_mode"]
    if ok and not allow_blackwell_shims and inspected["bar_red_count"] > 0:
        bar_red_mode = "native_havoc"

    decode_mode = "blackwell_shims" if norm_meta["shims_applied"] else "native_evtchk"
    result: dict[str, Any] = {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": ok,
        "mode": "ptx_decode",
        "decode_mode": decode_mode,
        "status": status,
        "code": code,
        "input": input_label,
        "entry": sliced["entry"],
        "total_entries_in_module": sliced["total_entries"],
        "sliced_single_entry": sliced["total_entries"] > 1,
        "included_funcs": sliced["included_funcs"],
        "elapsed_ms": elapsed_ms,
        "evtchk_bin": resolved_bin,
        "evtchk_source": bin_source,
        "warnings": parsed["warnings"],
        "warning_counts": warning_counts,
        "refusal_reason": parsed["refusal_reason"],
        "shims_applied": norm_meta["shims_applied"],
        "normalized_ops": norm_meta["normalized_ops"],
        "opaque_mma_count": norm_meta["opaque_mma_count"],
        "stripped_cache_hints": norm_meta["stripped_cache_hints"],
        "bar_red_mode": bar_red_mode,
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0 if ok else 2,
    }
    if compile_meta is not None:
        result["compile"] = compile_meta
    if hint:
        result["hint"] = hint
    return result


# ---------------------------------------------------------------------------
# Mode B: Curated Parameterized Sync-Litmus Templates
# ---------------------------------------------------------------------------

def _parse_bool_param(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Parameter {name!r} expects a boolean (true/false), got {val!r}.")


def _parse_int_param(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    try:
        v = int(str(val).strip(), 0)
    except ValueError as exc:
        raise ValueError(f"Parameter {name!r} expects an integer, got {val!r}.") from exc
    if lo is not None and v < lo:
        raise ValueError(f"Parameter {name!r} must be >= {lo}, got {v}.")
    if hi is not None and v > hi:
        raise ValueError(f"Parameter {name!r} must be <= {hi}, got {v}.")
    return v


def _gen_cta_barsync(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    barrier = _parse_bool_param(params.get("barrier", True), "barrier")
    placement = str(params.get("placement", "between")).strip().lower()
    if placement not in ("between", "before", "after", "none"):
        raise ValueError("Parameter 'placement' must be one of: between, before, after, none.")
    barrier_id = _parse_int_param(params.get("barrier_id", 0), "barrier_id", lo=0, hi=15)
    threads = _parse_int_param(params.get("threads", 64), "threads", lo=64, hi=1024)
    if threads % 32 != 0:
        raise ValueError("Parameter 'threads' must be a multiple of 32 (>= 64 for 2 warps).")

    eff_placement = "none" if not barrier else placement
    bar_stmt = f"  bar.sync {barrier_id};\n"
    t0_pre = bar_stmt if eff_placement == "before" else ""
    t0_mid = bar_stmt if eff_placement == "between" else ""
    t0_post = bar_stmt if eff_placement == "after" else ""

    text = (
        f"name cta-barsync (barrier={barrier}, placement={eff_placement}, id={barrier_id}, threads={threads})\n"
        "status PTX\n"
        "note Cross-warp CTA shared-memory reduction handoff (modeled after basalt-lab/row_norm.cu).\n"
        "expect forbidden\n"
        "program clean\n"
        f"block {threads}\n"
        "local .shared .align 4 .u32 red[2];\n"
        "values 0 1 2\n"
        "thread 0 0\n"
        f"{t0_pre}"
        "  st.shared.u32 [red], 1;\n"
        f"{t0_mid}"
        "  ld.shared.u32 %r0, [red+4];\n"
        f"{t0_post}"
        "thread 0 32\n"
        f"{t0_pre}"
        "  st.shared.u32 [red+4], 2;\n"
        f"{t0_mid}"
        "  ld.shared.u32 %r0, [red];\n"
        f"{t0_post}"
        "reads 0 0\n"
    )
    resolved = {
        "barrier": barrier,
        "placement": eff_placement,
        "barrier_id": barrier_id,
        "threads": threads,
    }
    return text, resolved


def _gen_cpasync_ring(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    stages = _parse_int_param(params.get("stages", 2), "stages", lo=2, hi=3)
    default_wg = stages - 1
    wait_group = _parse_int_param(params.get("wait_group", default_wg), "wait_group", lo=0, hi=stages + 1)
    warp_sync = _parse_bool_param(params.get("warp_sync", True), "warp_sync")
    commit_stage0 = _parse_bool_param(params.get("commit_stage0", True), "commit_stage0")

    decl_lines = [f"decl .global .u32 w{k}[1] = {{{k + 1}}};" for k in range(stages)]
    local_lines = [f"local .shared .align 4 .u32 s{k};" for k in range(stages)]
    vals = " ".join(str(k) for k in range(stages + 1))

    prime_lines = [f"  st.shared.u32 [s{k}], %r0;" for k in range(stages)]
    copy_lines: list[str] = []
    for k in range(stages):
        copy_lines.append(f"  cp.async.ca.shared.global [s{k}], [w{k}], 4;")
        if k > 0 or commit_stage0:
            copy_lines.append("  cp.async.commit_group;")

    sync_line = "  bar.warp.sync 0xffffffff;\n" if warp_sync else ""
    text = (
        f"name cpasync-ring (stages={stages}, wait_group={wait_group}, warp_sync={warp_sync}, commit_stage0={commit_stage0})\n"
        "status PTX\n"
        "note Multi-stage cp.async producer/consumer ring (modeled after tensorfold-lab/drama3_staged_gemv.cu).\n"
        "expect forbidden\n"
        "program clean\n"
        "block 2\n"
        + "\n".join(decl_lines) + "\n"
        + "\n".join(local_lines) + "\n"
        + f"values {vals}\n"
        "thread 0 0\n"
        "  ENTRY:\n"
        "  mov.u32 %r2, %tid.x;\n"
        "  setp.ne.u32 %p0, %r2, 0;\n"
        "  @%p0 bra SYNC;\n"
        "  mov.u32 %r0, 0;\n"
        + "\n".join(prime_lines) + "\n"
        + "\n".join(copy_lines) + "\n"
        f"  cp.async.wait_group {wait_group};\n"
        "  SYNC:\n"
        f"{sync_line}"
        "  @%p0 bra READ;\n"
        "  cp.async.wait_group 0;\n"
        "  exit;\n"
        "  READ:\n"
        "  ld.shared.u32 %r1, [s0];\n"
        "  exit;\n"
        "thread 0 1\n"
        "  bra ENTRY;\n"
        "reads 1 0\n"
    )
    resolved = {
        "stages": stages,
        "wait_group": wait_group,
        "warp_sync": warp_sync,
        "commit_stage0": commit_stage0,
    }
    return text, resolved


def _gen_tma_mbarrier_ring(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    init_barrier = _parse_bool_param(params.get("init_barrier", True), "init_barrier")
    copy_bytes = _parse_int_param(params.get("copy_bytes", 16), "copy_bytes", lo=16, hi=64)
    if copy_bytes % 16 != 0:
        raise ValueError("Parameter 'copy_bytes' must be a multiple of 16.")
    expect_tx_bytes = _parse_int_param(
        params.get("expect_tx_bytes", copy_bytes), "expect_tx_bytes", lo=0, hi=256
    )
    consumer_parity = _parse_int_param(params.get("consumer_parity", 0), "consumer_parity", lo=0, hi=1)
    arrive_order = str(params.get("arrive_order", "release")).strip().lower()
    if arrive_order not in ("release", "relaxed"):
        raise ValueError("Parameter 'arrive_order' must be 'release' or 'relaxed'.")
    wait_order = str(params.get("wait_order", "acquire")).strip().lower()
    if wait_order not in ("acquire", "relaxed"):
        raise ValueError("Parameter 'wait_order' must be 'acquire' or 'relaxed'.")

    words = copy_bytes // 4
    init_vals = ", ".join(["1"] * words)
    bar_line = "  bar.sync 0;\n" if init_barrier else ""
    if expect_tx_bytes > 0:
        arrive_line = (
            f"  mbarrier.arrive.expect_tx.{arrive_order}.cta.shared::cta.b64 _, [mbar], {expect_tx_bytes};\n"
        )
    else:
        arrive_line = f"  mbarrier.arrive.{arrive_order}.cta.shared::cta.b64 _, [mbar];\n"

    text = (
        f"name tma-mbarrier-ring (init_barrier={init_barrier}, copy_bytes={copy_bytes}, "
        f"expect_tx_bytes={expect_tx_bytes}, consumer_parity={consumer_parity}, "
        f"arrive_order={arrive_order}, wait_order={wait_order})\n"
        "status PTX\n"
        "note Blackwell SM120/SM121 TMA (cp.async.bulk) + mbarrier producer/consumer handoff.\n"
        "expect forbidden\n"
        "program clean\n"
        "block 64\n"
        f"decl .global .align 16 .u32 src[{words}] = {{{init_vals}}};\n"
        "local .shared .align 8 .b64 mbar;\n"
        f"local .shared .align 16 .b8 tile[{copy_bytes}];\n"
        "values 0 1\n"
        "thread 0 0\n"
        "  mbarrier.init.shared::cta.b64 [mbar], 1;\n"
        f"{bar_line}"
        f"{arrive_line}"
        f"  cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [src], {copy_bytes}, [mbar];\n"
        "thread 0 32\n"
        f"{bar_line}"
        "  LW:\n"
        f"  mbarrier.try_wait.parity.{wait_order}.cta.shared::cta.b64 %p0, [mbar], {consumer_parity};\n"
        "  @!%p0 bra LW;\n"
        "  ld.shared.u32 %r0, [tile];\n"
        "reads 1 0\n"
    )
    resolved = {
        "init_barrier": init_barrier,
        "copy_bytes": copy_bytes,
        "expect_tx_bytes": expect_tx_bytes,
        "consumer_parity": consumer_parity,
        "arrive_order": arrive_order,
        "wait_order": wait_order,
    }
    return text, resolved


def _fence_stmt(scope: str) -> str:
    s = scope.strip().lower()
    if s in ("gl", "gpu"):
        return "  membar.gl;\n"
    if s == "sys":
        return "  membar.sys;\n"
    if s == "cta":
        return "  membar.cta;\n"
    if s == "none":
        return ""
    raise ValueError(f"Unsupported fence scope {scope!r}; expected gl, gpu, sys, cta, or none.")


def _gen_splitkv_cross_cta(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    fence_scope = str(params.get("fence_scope", "gl")).strip().lower()
    consumer_fence_scope = str(params.get("consumer_fence_scope", fence_scope)).strip().lower()
    reset_order = str(params.get("reset_order", "after_fence")).strip().lower()
    if reset_order not in ("after_fence", "before_fence", "none", "racy_early"):
        raise ValueError(
            "Parameter 'reset_order' must be one of: after_fence, before_fence, none, racy_early."
        )

    prod_fence = _fence_stmt(fence_scope)
    cons_fence = _fence_stmt(consumer_fence_scope)

    racy_pre = "  st.global.u32 [cnt], 0;\n" if reset_order == "racy_early" else ""
    reset_before = "  st.global.u32 [cnt], 0;\n" if reset_order == "before_fence" else ""
    reset_after = "  st.global.u32 [cnt], 0;\n" if reset_order == "after_fence" else ""

    text = (
        f"name splitkv-cross-cta (fence_scope={fence_scope}, consumer_fence_scope={consumer_fence_scope}, "
        f"reset_order={reset_order})\n"
        "status PTX\n"
        "note Cross-CTA split-KV publish/arrival counter handoff (modeled after basalt-lab/mla.cu).\n"
        "expect forbidden\n"
        "program clean\n"
        "grid 2\n"
        "decl .global .align 128 .u32 op[32];\n"
        "decl .global .align 128 .u32 cnt[32];\n"
        "values 0 1 2\n"
        "thread 0 0\n"
        "  st.global.u32 [op], 1;\n"
        f"{prod_fence}"
        "  atom.global.add.u32 %r0, [cnt], 1;\n"
        "thread 1 0\n"
        f"{racy_pre}"
        "  atom.global.add.u32 %r1, [cnt], 1;\n"
        "  setp.ne.u32 %p0, %r1, 1;\n"
        "  @%p0 bra DONE;\n"
        f"{reset_before}"
        f"{cons_fence}"
        f"{reset_after}"
        "  ld.global.u32 %r2, [op];\n"
        "  DONE:\n"
        "reads 1 1 0\n"
    )
    resolved = {
        "fence_scope": fence_scope,
        "consumer_fence_scope": consumer_fence_scope,
        "reset_order": reset_order,
    }
    return text, resolved


LITMUS_TEMPLATES: dict[str, dict[str, Any]] = {
    "cta-barsync": {
        "description": "CTA shared-memory warp reduction with configurable bar.sync presence and placement.",
        "source_pattern": "basalt-lab/row_norm.cu (__syncthreads between cross-warp shared store/load)",
        "generator": _gen_cta_barsync,
        "parameters": {
            "barrier": {"type": "bool", "default": True, "bug_example": False},
            "placement": {
                "type": "enum",
                "choices": ["between", "before", "after", "none"],
                "default": "between",
                "bug_example": "before",
            },
            "barrier_id": {"type": "int", "default": 0, "range": [0, 15]},
            "threads": {"type": "int", "default": 64, "range": [64, 1024]},
        },
    },
    "cpasync-ring": {
        "description": "Multi-stage cp.async producer/consumer ring with configurable stages and wait_group depth.",
        "source_pattern": "tensorfold-lab/drama3_staged_gemv.cu (kStages ring + cp.async.wait_group + bar.warp.sync)",
        "generator": _gen_cpasync_ring,
        "parameters": {
            "stages": {"type": "int", "default": 2, "range": [2, 3]},
            "wait_group": {"type": "int", "default": "stages - 1", "bug_example": 2},
            "warp_sync": {"type": "bool", "default": True, "bug_example": False},
            "commit_stage0": {"type": "bool", "default": True, "bug_example": False},
        },
    },
    "tma-mbarrier-ring": {
        "description": "Blackwell SM120/SM121 TMA (cp.async.bulk) + mbarrier producer/consumer ring with phase/parity/expect_tx checks.",
        "source_pattern": "Blackwell SM120/SM121 TMA bulk load + mbarrier.arrive.expect_tx + try_wait.parity",
        "generator": _gen_tma_mbarrier_ring,
        "parameters": {
            "init_barrier": {"type": "bool", "default": True, "bug_example": False},
            "copy_bytes": {"type": "int", "default": 16, "range": [16, 64]},
            "expect_tx_bytes": {"type": "int", "default": 16, "bug_example": 0},
            "consumer_parity": {"type": "int", "default": 0, "choices": [0, 1], "bug_example": 1},
            "arrive_order": {"type": "enum", "choices": ["release", "relaxed"], "default": "release"},
            "wait_order": {"type": "enum", "choices": ["acquire", "relaxed"], "default": "acquire", "bug_example": "relaxed"},
        },
    },
    "splitkv-cross-cta": {
        "description": "Cross-CTA split-KV publish/arrival handoff with configurable fence scope (gl/gpu/sys/cta/none) and counter reset order.",
        "source_pattern": "basalt-lab/mla.cu (membar.gl + atom.global.add + counter reset ordering)",
        "generator": _gen_splitkv_cross_cta,
        "parameters": {
            "fence_scope": {
                "type": "enum",
                "choices": ["gl", "gpu", "sys", "cta", "none"],
                "default": "gl",
                "bug_example": "cta",
            },
            "consumer_fence_scope": {
                "type": "enum",
                "choices": ["gl", "gpu", "sys", "cta", "none"],
                "default": "same as fence_scope",
                "bug_example": "cta",
            },
            "reset_order": {
                "type": "enum",
                "choices": ["after_fence", "before_fence", "none", "racy_early"],
                "default": "after_fence",
                "bug_example": "racy_early",
            },
        },
    },
}


def list_litmus_templates() -> dict[str, Any]:
    """Return metadata for all built-in parameterized sync-litmus templates."""
    items = []
    for name, spec in LITMUS_TEMPLATES.items():
        items.append({
            "name": name,
            "description": spec["description"],
            "source_pattern": spec["source_pattern"],
            "parameters": spec["parameters"],
        })
    return {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": True,
        "mode": "list_templates",
        "template_count": len(items),
        "templates": items,
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0,
    }


def render_litmus_template(template_name: str, params: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Render a parameterized sync-litmus template into `.litmus` text + resolved params."""
    key = template_name.strip().lower()
    if key not in LITMUS_TEMPLATES:
        available = ", ".join(sorted(LITMUS_TEMPLATES.keys()))
        raise ValueError(f"Unknown template {template_name!r}. Available templates: {available}")
    spec = LITMUS_TEMPLATES[key]
    allowed = set(spec["parameters"].keys())
    raw_params = dict(params or {})
    unknown = sorted(set(raw_params.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {unknown} for template {key!r}. Allowed: {sorted(allowed)}"
        )
    return spec["generator"](raw_params)


def parse_param_pairs(pairs: Sequence[str]) -> dict[str, str]:
    """Parse repeatable CLI `--param k=v` arguments into a dict."""
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}: expected key=value.")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --param {item!r}: empty key.")
        out[k] = v.strip()
    return out


def verify_litmus_sync(
    *,
    template: str | None = None,
    params: Mapping[str, Any] | None = None,
    litmus_path: str | Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    check_s: int = DEFAULT_CHECK_S,
    audit: bool = False,
    match_expect: bool = False,
    emit_litmus_path: str | Path | None = None,
    evtchk_bin: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Mode B: Run a parameterized sync-litmus template or raw `.litmus` file through `evtchk`."""
    if bool(template) == bool(litmus_path):
        return {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "litmus",
            "code": "INVALID_INPUT",
            "error": "Provide exactly one of --template <name> or --litmus <file.litmus>.",
            "runtime_verified": False,
            "verification_scope": "sync_and_decode_only",
            "numerical_equivalence_verified": False,
            "exit_code": 1,
        }

    resolved_bin, bin_source = discover_evtchk(explicit=evtchk_bin, env=env)
    if not resolved_bin:
        return _not_found_response("litmus_template" if template else "litmus_file", evtchk_bin)

    resolved_params: dict[str, Any] | None = None
    litmus_text: str | None = None
    input_label: str

    if template:
        try:
            litmus_text, resolved_params = render_litmus_template(template, params=params)
        except ValueError as exc:
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "litmus_template",
                "template": template,
                "code": "INVALID_TEMPLATE_PARAM",
                "error": str(exc),
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 1,
            }
        input_label = f"template:{template}"
        if emit_litmus_path:
            Path(emit_litmus_path).write_text(litmus_text, encoding="utf-8")
    else:
        src = Path(litmus_path)  # type: ignore[arg-type]
        if not src.is_file():
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "litmus_file",
                "code": "FILE_NOT_FOUND",
                "error": f"Litmus file not found: {src}",
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 1,
            }
        input_label = str(src)

    with tempfile.TemporaryDirectory(prefix="cuda_xray_litmus_") as tmpdir:
        if litmus_text is not None:
            run_file = Path(tmpdir) / f"{template}.litmus"
            run_file.write_text(litmus_text, encoding="utf-8")
        else:
            run_file = Path(litmus_path)  # type: ignore[arg-type]

        cmd = [resolved_bin]
        if audit:
            cmd.append("--audit")
        else:
            cmd.extend(["--time", str(max(1, int(timeout_s))), "--check-s", str(max(1, int(check_s)))])
        cmd.append(str(run_file))

        runner = run_fn or subprocess.run
        cwd = _resolve_evtchk_cwd(resolved_bin)
        t0 = time.perf_counter()
        try:
            proc = runner(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s + max(5.0, float(check_s) + 5.0),
                check=False,
                cwd=cwd,
                env=_cpu_only_env(env),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "litmus_template" if template else "litmus_file",
                "template": template,
                "params": resolved_params,
                "verdict": "timeout",
                "code": "EVTCHK_TIMEOUT",
                "error": f"evtchk timed out after {timeout_s:.1f}s.",
                "elapsed_ms": elapsed_ms,
                "evtchk_bin": resolved_bin,
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 2,
            }

        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        parsed = parse_evtchk_litmus_output(combined, audit=audit)

    verdict = parsed["verdict"]
    if audit:
        ok = (parsed.get("audit") or {}).get("disagreements", 1) == 0
        code = "OK" if ok else "AUDIT_DISAGREEMENT"
    elif match_expect and litmus_path is not None:
        ok = parsed["mark"] == "PASS"
        code = "OK" if ok else f"LITMUS_{parsed['mark']}"
    else:
        ok = verdict == "clean"
        if ok:
            code = "OK"
        elif parsed["faults"]:
            code = "SYNC_BUG_" + "_".join(f.upper() for f in parsed["faults"])
        else:
            code = f"LITMUS_{verdict.upper()}"

    result: dict[str, Any] = {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": ok,
        "mode": "litmus_template" if template else "litmus_file",
        "code": code,
        "input": input_label,
        "verdict": verdict,
        "verdict_raw": parsed["verdict_raw"],
        "mark": parsed["mark"],
        "faults": parsed["faults"],
        "checked_status": parsed["checked_status"],
        "check_detail": parsed["check_detail"],
        "race_witness": parsed["race_witness"],
        "execs": parsed["execs"],
        "programs": parsed["programs"],
        "evtchk_ms": parsed["evtchk_ms"],
        "elapsed_ms": elapsed_ms,
        "evtchk_bin": resolved_bin,
        "evtchk_source": bin_source,
        "warnings": parsed["warnings"],
        "warning_counts": parsed["warning_counts"],
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0 if ok else 2,
    }
    if template:
        result["template"] = template
        result["params"] = resolved_params
    if parsed.get("audit") is not None:
        result["audit"] = parsed["audit"]
    return result
